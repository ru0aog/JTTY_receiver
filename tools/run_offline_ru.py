#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# tools/run_offline_ru.py — офлайн-прогон WAV через декодер с рендером JTTY TEXT5 → кириллица.
# Основан на tools/run_offline.py. Сам декодер и сырые результаты не изменяются.

import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import soundfile as sf
import config
from diagnostics import logger


# Обратная таблица расширения русского регистра JTTY.
# Необратимые пары разрешаются в наиболее частую букву:
# E→Е (не Ё), I→И (не Й), X→Ш (не Щ), "→Ь (не Ъ).
RU_REV_MAP = {
    'A': 'А', 'B': 'Б', 'W': 'В', 'G': 'Г', 'D': 'Д',
    'E': 'Е',
    'V': 'Ж', 'Z': 'З', 'I': 'И',
    'K': 'К', 'L': 'Л', 'M': 'М', 'N': 'Н', 'O': 'О',
    'P': 'П', 'R': 'Р', 'S': 'С', 'T': 'Т', 'U': 'У',
    'F': 'Ф', 'H': 'Х', 'C': 'Ц', '4': 'Ч',
    'X': 'Ш', '"': 'Ь', 'Y': 'Ы', '&': 'Э', 'J': 'Ю', 'Q': 'Я',
}
RUS_MARK = "'"


def render_ru(atoms):
    """Преобразовать список декодированных атомов в смешанный текст.

    Атом с ведущим апострофом — русский: апостроф удаляется, четыре
    следующих TEXT5-символа переводятся по RU_REV_MAP. Обычные атомы
    сохраняются как есть. Отдельный пробельный атом между русскими
    атомами отображается одним пробелом.
    """
    out = []
    prev_ru = False

    for raw in atoms:
        atom = str(raw)
        if atom.startswith(RUS_MARK):  
            # Пробелы внутри атома — значимые (границы слов), не rstrip.  
            # Хвостовые пробелы-паддинг уберёт финальный .strip() результата.  
            payload = atom[1:5]  
            out.append(''.join(RU_REV_MAP.get(ch, ch) for ch in payload))  
            prev_ru = True  
        elif atom.strip() == '' and prev_ru:
            if out and out[-1] != ' ':
                out.append(' ')
            # Сохраняем состояние: несколько пробельных атомов подряд
            # не должны потерять факт, что разделитель следует за русским.
            prev_ru = True
        else:  
            if prev_ru and out:  
                # Хвостовые пробелы русского атома — паддинг, а не  
                # граница слов: «'ET  » + «RU0AO» → «ЕТRU0AOG».  
                out[-1] = out[-1].rstrip()  
            out.append(atom.rstrip())  
            prev_ru = False  

    # Паддинг атомов неотличим от реальных пробелов — схлопываем  
    # подряд идущие пробелы в один (намеренные двойные пробелы  
    # в JTTY-тексте практически не встречаются).  
    return ' '.join(''.join(out).split())  


def read_wav(path):
    x, fr = sf.read(path, dtype='float32', always_2d=True)
    x = x[:, 0]
    if fr != config.FS:
        n_out = int(len(x) * config.FS / fr)
        x = np.interp(np.linspace(0, len(x) - 1, n_out),
                      np.arange(len(x)), x).astype(np.float32)
    return x


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def count_log_events(log_path=os.path.join(_REPO_ROOT, 'tools', 'jtty_rx.log')):
    """Считает JTTY-события из лога diagnostics.logger (JSON-строки)."""
    frames = crc_fail = sync_hits = 0
    try:
        with open(log_path, encoding='utf-8') as f:
            for line in f:
                if '"JTTY_DECODE"' in line:
                    frames += 1
                elif '"JTTY_CRC_FAIL"' in line:
                    crc_fail += 1
                elif '"JTTY_SYNC_HIT"' in line:
                    sync_hits += 1
    except OSError:
        pass
    return frames, crc_fail, sync_hits


def run(path, mode, **kw):
    x = read_wav(path)
    dur = len(x) / config.FS
    # Снимок счётчиков лога до прогона — считаем только события этого файла.
    f0_, c0_, s0_ = count_log_events() if mode == 'jtty' else (0, 0, 0)

    if mode == 'jtty':
        engine = kw.get('engine') or getattr(config, 'JTTY_ENGINE', 'goertzel')
        if engine == 'fft':
            from decoders.jtty_stream import JttyStreamDecoder
            dec = JttyStreamDecoder(kw.get('f0') or config.FIXED_JTTY_F0,  
                                    probe_only=kw.get('probe', False),  
                                    lossless=True)  
        else:
            from decoders.jtty_decoder import JttyDecoder
            dec = JttyDecoder(kw.get('f0') or config.FIXED_JTTY_F0,
                              probe_only=kw.get('probe', False))
    elif mode == 'rtty':
        from decoders.rtty_decoder import RttyDecoder
        dec = RttyDecoder(kw.get('mark') or config.FIXED_MARK,
                          kw.get('space') or config.FIXED_SPACE,
                          rus=kw.get('rus', getattr(config, 'RTTY_RUS', False)))
    elif mode == 'cw':
        from decoders.cw_decoder import CwDecoder
        dec = CwDecoder(kw.get('freq') or config.FIXED_FREQ)
    else:
        raise ValueError(mode)

    texts, first_decode_t = [], None
    probe_hits, probe_offsets, first_probe_t = 0, [], None
    t = 0.0
    for off in range(0, len(x) - config.BLOCK + 1, config.BLOCK):
        blk = x[off:off + config.BLOCK]
        t = off / config.FS
        if mode == 'jtty' and kw.get('probe'):
            r = dec.probe(blk)
            if r['sync']:
                probe_hits += 1
                if r.get('offset_ok'):
                    probe_offsets.append(r['offset'])
                if first_probe_t is None and 'frame_start' in r:
                    first_probe_t = (r['frame_start']
                                     * getattr(dec, 'hop', 1) / config.FS)
            continue
        out = dec.process(blk) if mode == 'jtty' else dec.feed(blk)
        if out:
            if first_decode_t is None:
                first_decode_t = t
            texts.append((round(t, 2), out))

    if mode == 'jtty' and kw.get('probe'):
        import time as _time
        # Добивка хвоста: probe() отдаёт один hit за вызов, остальные
        # ждут в _probe_q; у fft-движка hits приходят из worker-потока.
        for _ in range(400):
            r = dec.probe(np.zeros(config.BLOCK, dtype=np.float32))
            if r['sync']:
                probe_hits += 1
                if r.get('offset_ok'):
                    probe_offsets.append(r['offset'])
                if first_probe_t is None and 'frame_start' in r:
                    first_probe_t = (r['frame_start']
                                     * getattr(dec, 'hop', 1) / config.FS)
                continue
            q = getattr(dec, '_probe_q', None)
            if q is not None and len(q) == 0:
                _time.sleep(0.05)
                if len(q) == 0:
                    break
    elif mode == 'jtty':
        import time
        # Добиваем хвост нулевым блоком — _find_sync видит последний кадр.
        out = dec.process(np.zeros(config.BLOCK, dtype=np.float32))
        if out:
            if first_decode_t is None:
                first_decode_t = t
            texts.append((round(t, 2), out))
        # Дренаж: ждём пока worker разберёт _frame_q и закончит текущий кадр.
        deadline = time.time() + 30.0
        idle = 0
        flushed = False
        while time.time() < deadline:
            q = getattr(dec, '_frame_q', None)
            if q is not None and not q.empty():
                idle = 0
                time.sleep(0.2)
                continue
            out = dec.process(np.zeros(config.BLOCK, dtype=np.float32))
            if not out and not flushed and hasattr(dec, 'flush'):
                flushed_texts = list(dec.flush())
                for ft in flushed_texts:
                    if first_decode_t is None:
                        first_decode_t = t
                    texts.append((round(t, 2), ft))
                flushed = True
                if flushed_texts:
                    continue
            if out:
                idle = 0
                if first_decode_t is None:
                    first_decode_t = t
                texts.append((round(t, 2), out))
                continue
            idle += 1
            if idle >= 3:
                break
            time.sleep(0.2)

    if hasattr(dec, 'close'):
        dec.close()

    res = {
        'file': path, 'mode': mode, 'dur_s': round(dur, 1),
        'first_decode_s': first_decode_t,
        'n_outputs': len(texts),
        'text': ''.join(o for _, o in texts),
        'outputs': texts,
    }
    if mode == 'jtty' and kw.get('ru'):
        res['text_ru'] = render_ru([o for _, o in texts])
    if mode == 'jtty' and kw.get('probe'):
        res['probe_hits'] = probe_hits
        res['first_probe_s'] = (round(first_probe_t, 2)
                                if first_probe_t is not None else None)
        res['offsets'] = [round(o, 2) for o in probe_offsets]
    elif mode == 'jtty':
        f1_, c1_, s1_ = count_log_events()
        res['frames_decoded'] = f1_ - f0_
        res['crc_fail'] = c1_ - c0_
        res['sync_hits'] = s1_ - s0_
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('wav')
    ap.add_argument('--mode', required=True, choices=['jtty', 'rtty', 'cw'])
    ap.add_argument('--f0', type=float)
    ap.add_argument('--mark', type=float)
    ap.add_argument('--space', type=float)
    ap.add_argument('--freq', type=float)
    ap.add_argument('--rus', action='store_true',
                    help='rtty: включить русский режим RTTY-декодера')
    ap.add_argument('--ru', action='store_true',
                    help='jtty: отобразить русский TEXT5-регистр кириллицей')
    ap.add_argument('--probe', action='store_true',
                    help='jtty: только sync+offset, без WAVA/CRC')
    ap.add_argument('--engine', choices=['goertzel', 'fft'],
                    help='jtty: движок декодера (по умолчанию config.JTTY_ENGINE)')
    ap.add_argument('--json', action='store_true', help='полный JSON с outputs')
    a = ap.parse_args()

    r = run(a.wav, a.mode, f0=a.f0, mark=a.mark, space=a.space,
            freq=a.freq, rus=a.rus, ru=a.ru, probe=a.probe, engine=a.engine)
    if not a.json:
        r.pop('outputs')
    print(json.dumps(r, ensure_ascii=False, indent=1))
    logger.stop()
