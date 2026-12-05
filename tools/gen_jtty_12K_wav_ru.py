#!/usr/bin/env python3  
# -*- coding: utf-8 -*-  
# tools/gen_jtty_12K_wav_ru.py — генератор тестовых WAV-файлов JTTY  
# с поддержкой кириллицы (русский регистр TEXT5).  
#  
# Автор генератора: ru0aog (https://github.com/ru0aog)  
#  
# Протокол и кодек JTTY разработаны командой WSJT-X  
# (Joe Taylor, K1JT, и соавторы):  
#   - проект WSJT-X:    https://wsjt-x.sourceforge.io  
#   - исходники:        https://sourceforge.net/p/wsjt/wsjtx/ci/master/tree/  
#   - референс-кодек:   refs/jtty/ в репозитории JTTY_receiver  
#                       (jtty_source_codec.f90, tbcc.f90, jtty_fec_mod.f90,  
#                        gen_jttywave.f90, waveform_kernels.f90)  
#   - описание протокола: refs/jtty/jtty_design.md,  
#                         refs/jtty/jtty_source_encoding.txt  
#  
# Назначение  
# ----------  
# Создаёт WAV-файлы с сигналом JTTY для тестирования декодеров  
# (JTTY_receiver, WSJT-X) без реального эфира и передатчика.  
#  
# Кодек (бит-в-бит соответствует референсу WSJT-X):  
#   - TEXT5: 5 символов -> 30 бит (base-64, алфавит JTTY_ALPHABET);  
#   - кадр 46 бит: 32 бита payload + 2 бита типа + 12 бит CRC12 (0x80F);  
#   - FEC: tail-biting свёрточный код r=1/2, K=32, полиномы 0o1167/0o1545;  
#   - 59 символов кадра: 13 sync (IS13) + 46 данных, 4-FSK, Gray-маппинг;  
#   - символ 32 мс, шаг тонов 31.25 Гц, кадр 1.888 с;  
#   - сообщение: до 16 кадров (80 символов) по протоколу;  
#     генератор длинные посылки не режет, EOM=1 ставится  
#     на границах слов, не реже чем каждые EOM_PERIOD кадров  
#     (по умолчанию 8) — слова не делятся хвостом.  
#  
# Русский регистр (флаг --rus / чекбокс в GUI):  
#   - атом 'XXXX: апостроф в первой позиции — маркер регистра,  
#     следующие 4 символа — кириллица в транслите (таблица RU_MAP);  
#   - латинские сегменты идут обычными 5-символьными атомами;  
#   - пробел остаётся внутри русского сегмента (граница слов);  
#     пробел завершает латинский сегмент и прилипает к началу  
#     следующего — реальный пробел никогда не бывает хвостовым  
#     паддингом атома;  
#   - хвостовые пробелы русского сегмента перед латиницей  
#     переносятся в начало латинского сегмента.  
#  
# Форма сигнала (соответствует waveform_kernels.f90, BT=2.0):  
#   - GFSK: переходы между тонами — erfc-ступенька, окно ±0.4 символа  
#     на границе (k = 2*pi*sqrt(2/ln2), как gaussian_tail_coefficients);  
#   - ramp 4 мс (nsym/8) raised-cosine на старте и конце сообщения;  
#   - фаза непрерывна через всё сообщение и между сообщениями;  
#   - хвост 100 мс на f0 после каждого сообщения (как jtty_tx.cpp).  
#  
# Канал и помехи (тестовые надстройки, в референсе отсутствуют):  
#   - AWGN с заданным SNR (file SNR, относительно средней мощности);  
#   - частотный offset и линейный дрейф частоты, Гц/с;  
#   - уровень сигнала в дБ (dBFS, по умолчанию -10);    
#   - повторы сообщения с паузой, тишина в конце файла;  
#   - режим "только шум" для калибровки.  
#  
# Режимы работы:  
#   - без аргументов — GUI (tkinter): параметры, профили, лог;  
#   - любые CLI-флаги — пакетная генерация одного файла.  
#  
# Примеры:  
#   python tools/gen_jtty_12K_wav_ru.py                      # GUI  
#   python tools/gen_jtty_12K_wav_ru.py --text "RU0AOG/B" --out test.wav  
#   python tools/gen_jtty_12K_wav_ru.py --text "ПРИВЕТ МИР" --rus --out ru.wav  
#  
# Проверка результата:  
#   python tools/run_offline_ru.py ru.wav --mode jtty --f0 1500 --ru --json  
  
  
import argparse  
import json  
import math  
import wave  
from pathlib import Path  
  
import numpy as np  
  
DEFAULT_FS = 12000  
SUPPORTED_FS = (12000, 16000)  
TONE_STEP = 31.25  
SYMBOL_S = 0.032  
IS13 = [0, 2, 2, 3, 0, 0, 3, 2, 1, 3, 1, 2, 0]  
G0, G1 = 0o1167, 0o1545  
CRC_POLY = 0x80F  
GRAY4 = [0, 1, 3, 2]  
ALPHABET = ("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"  
            " +-./?!\"#$%,&*()_'=[]{}<>|:;")  
TAIL_S = 0.1  
DEFAULT_LEVEL_DB = -10.0   # dBFS, типичный уровень для WSJT-X    
MAX_FRAMES = 16          # лимит WSJT-X (JTTY_MAX_FRAMES в jtty_tx.cpp);    
                         # справочно — генератор длинные посылки не режет    
MAX_TEXT_LEN = 80        # 16 кадров * 5 символов (справочно)
EOM_PERIOD = 8           # максимальный промежуток между EOM-кадрами;  
                         # EOM ставится на ближайшей границе слова  
                         # внутри окна — слова не делятся хвостом  
  
# --- Русский регистр -------------------------------------------------------  
# Маркер: апостроф в первой позиции TEXT5-атома.  
RUS_MARK = "'"  
  
# Транслит кириллицы на алфавит TEXT5 (29 кодов на 33 буквы).  
# Необратимые пары: Е/Ё→E, И/Й→I, Ш/Щ→X, Ъ/Ь→"; Ч→4, Э→&.  
RU_MAP = {  
    'А': 'A', 'Б': 'B', 'В': 'W', 'Г': 'G', 'Д': 'D',  
    'Е': 'E', 'Ё': 'E',  
    'Ж': 'V', 'З': 'Z', 'И': 'I', 'Й': 'I',  
    'К': 'K', 'Л': 'L', 'М': 'M', 'Н': 'N', 'О': 'O',  
    'П': 'P', 'Р': 'R', 'С': 'S', 'Т': 'T', 'У': 'U',  
    'Ф': 'F', 'Х': 'H', 'Ц': 'C', 'Ч': '4',  
    'Ш': 'X', 'Щ': 'X', 'Ъ': '"', 'Ы': 'Y', 'Ь': '"',  
    'Э': '&', 'Ю': 'J', 'Я': 'Q',  
}  
  
  
def samples_per_symbol(fs):  
    n = round(fs * SYMBOL_S)  
    if not math.isclose(n / fs, SYMBOL_S, abs_tol=1e-12):  
        raise ValueError(f"{fs} Гц не даёт целое число отсчётов на символ")  
    return n  
  
  
def _parity(x):  
    return bin(x & 0x3FF).count("1") & 1  
  
  
def crc12(info34):  
    reg = 0  
    for b in info34:  
        fb = ((reg >> 11) ^ b) & 1  
        reg = ((reg << 1) & 0xFFF) ^ (CRC_POLY if fb else 0)  
    return reg  
  
  
def normalize_jtty(text):  
    """Аналог normalize_jtty() из jtty_tx.cpp:  
    uppercase, '~' -> пробел, схлопывание пробелов, недопустимые -> '#'.  
    Кириллица (символы RU_MAP) пропускается — для русского сегмента."""  
    text = text.upper().replace("~", " ")  
    out = []  
    prev_space = True  # схлопывает и ведущие пробелы  
    for c in text:  
        if c.isspace():  
            c = " "  
        if c == " ":  
            if prev_space:  
                continue  
            prev_space = True  
            out.append(c)  
        else:  
            if c not in ALPHABET and c not in RU_MAP:  
                c = "#"  
            prev_space = False  
            out.append(c)  
    # убрать хвостовой пробел  
    if out and out[-1] == " ":  
        out.pop()  
    return "".join(out)  
  
  
def text5_payload(text, eom):  
    """5 символов -> payload34 (совместимо с jtty_tx.cpp:351-365)."""  
    top30 = 0  
    for i in range(5):  
        c = text[i] if i < len(text) else " "  
        ix = ALPHABET.find(c)  
        if ix < 0:  
            raise ValueError(f"символ вне алфавита JTTY: {c!r}")  
        top30 = 64 * top30 + ix  
    n32 = 4 * top30 + 3  
    return (n32 << 2) | (1 if eom else 0)  
  
  
def build_frame(payload34):  
    """payload34 -> itone[59] (совместимо с jtty_tx.cpp:483-505)."""  
    info = [(payload34 >> (33 - i)) & 1 for i in range(34)]  
    crc = crc12(info)  
    info += [(crc >> (11 - i)) & 1 for i in range(12)]  
  
    reg10 = 0  
    for t in range(9):  
        reg10 = (reg10 << 1) | info[46 - 9 + t]  
  
    itone = list(IS13)  
    for i in range(46):  
        reg10 = ((reg10 << 1) | info[i]) & 0x3FF  
        b0 = _parity(reg10 & G0)  
        b1 = _parity(reg10 & G1)  
        itone.append(GRAY4[(b0 << 1) | b1])  
    return itone  
  
  
def split_text_segments(text):  
    """Текст -> список сегментов (is_ru, str) для русского регистра.  
  
    Правила:  
      - кириллица (RU_MAP) образует русские сегменты;  
      - латиница и цифры завершают русский сегмент;  
      - пробел остаётся внутри русского сегмента (граница слов);  
        пробел завершает латинский сегмент и прилипает к началу  
        следующего — реальный пробел никогда не бывает хвостовым  
        паддингом атома;  
      - хвостовые пробелы русского сегмента перед латиницей  
        переносятся в начало латинского сегмента;  
      - пунктуация TEXT5 (не пробел, не апостроф) — «нейтральная»:  
        внутри русского сегмента остаётся, сама сегмент не начинает;  
      - апостроф (RUS_MARK) зарезервирован как маркер регистра —  
        в исходном тексте не используется.  
    """  
    segs = []  
    cur = []  
    cur_ru = None  
    pending_space = False  
  
    def flush():  
        nonlocal cur, cur_ru  
        if cur:  
            segs.append((cur_ru, "".join(cur)))  
        cur = []  
        cur_ru = None  
  
    for c in text:  
        is_ru_char = c in RU_MAP  
        # пунктуация TEXT5 — «нейтральная»: внутри русского сегмента  
        # остаётся, сама сегмент не начинает  
        is_neutral = (c in ALPHABET and not c.isalnum()  
                      and c not in (" ", RUS_MARK))  
        if cur_ru is None:  
            # начало нового сегмента  
            cur_ru = is_ru_char  
            if pending_space:  
                cur.append(" ")  
            pending_space = False  
            cur.append(c)  
        elif cur_ru and (is_ru_char or is_neutral or c == " "):  
            # пробел остаётся внутри русского сегмента  
            cur.append(c)  
        elif not cur_ru and not is_ru_char:  
            if c == " ":  
                # пробел завершает латинский сегмент и прилипает  
                # к началу следующего  
                flush()  
                pending_space = True  
            else:  
                cur.append(c)  
        else:  
            # смена алфавита: кириллица -> латиница или наоборот  
            if cur_ru:  
                # хвостовые пробелы русского сегмента переносятся  
                # в начало латинского сегмента  
                while cur and cur[-1] == " ":  
                    cur.pop()  
                    pending_space = True  
            flush()  
            cur_ru = is_ru_char  
            if pending_space:  
                cur.append(" ")  
            pending_space = False  
            cur.append(c)  
    flush()  
    return segs  
  
  
def encode_russian_segment(seg):  
    """Русский сегмент -> список атомов 'XXXX (маркер + 4 символа)."""  
    if RUS_MARK in seg:  
        raise ValueError(  
            "апостроф зарезервирован как маркер русского регистра "  
            "и не может использоваться в тексте")  
    trans = "".join(RU_MAP.get(c, c) for c in seg)  
    return [RUS_MARK + trans[i:i + 4] for i in range(0, len(trans), 4)]  
  
  
def message_frames(text, rus=False):  
    """Текст -> TEXT5-атомы; EOM на каждом EOM_PERIOD-м кадре    
    и у последнего (устойчивость к потере хвостового кадра).    
    rus=True: кириллица кодируется атомами 'XXXX (русский регистр),  
    латиница — обычными 5-символьными атомами."""  
    text = normalize_jtty(text)    
    if not text:    
        raise ValueError("пустое сообщение после нормализации")    
    if rus:    
        atoms = []    
        for is_ru, seg in split_text_segments(text):    
            if is_ru:    
                atoms.extend(encode_russian_segment(seg))    
            else:    
                atoms.extend(seg[i:i + 5] for i in range(0, len(seg), 5))    
    else:    
        atoms = [text[i:i + 5] for i in range(0, len(text), 5)]    
    # Лимит MAX_FRAMES не проверяем: генератор тестовый, длинные  
    # посылки допустимы. WSJT-X декодирует только первые 16 кадров.  
    # EOM ставится на границах слов, не реже EOM_PERIOD кадров:  
    # граница слова — атом, после которого начинается новое слово  
    # (атом кончается пробелом, или следующий начинается с пробела,  
    # или это последний атом). Если в окне EOM_PERIOD границы нет  
    # (слово длиннее окна) — EOM на конце окна, гарантия периода.  
    def is_boundary(i):  
        return (i == len(atoms) - 1  
                or atoms[i].endswith(" ")  
                or atoms[i + 1].startswith(" "))  
  
    eom_idx = []  
    last_eom = -1  
    i = 0  
    while i < len(atoms):  
        window_end = min(last_eom + EOM_PERIOD, len(atoms) - 1)  
        # последняя граница слова в окне [i, window_end]  
        cut = -1  
        for j in range(i, window_end + 1):  
            if is_boundary(j):  
                cut = j  
        if cut < 0:  
            cut = window_end          # слово длиннее окна — режем по периоду  
        eom_idx.append(cut)  
        last_eom = cut  
        i = cut + 1  
  
    eom_set = set(eom_idx)  
    return [build_frame(text5_payload(a, eom=(i in eom_set)))  
            for i, a in enumerate(atoms)]  
  
  
def _gfsk_step(n):  
    """Нарастающая ступенька 0->1 длиной n отсчётов: 0.5*erfc(-k*s),  
    s в долях символа от центра перехода. Аналог H(s) из  
    waveform_kernels.f90 (commit ce94883): k = 2*pi*sqrt(2/ln2),  
    переход занимает ~40% символа в каждую сторону."""  
    from math import erfc, pi, sqrt, log  
    k = 2.0 * pi * sqrt(2.0 / log(2.0))  
    s = (np.arange(n) + 0.5 - n / 2.0) / n   # -0.5 .. +0.5 символа  
    return 0.5 * np.array([erfc(-k * x) for x in s], dtype=np.float32)  
  
  
def synth(messages, f0, *, fs=DEFAULT_FS, offset=0.0, drift=0.0,  
          gap_s=0.5, lead_s=0.5, trail_s=1.0, level=0.3,  
          random_phase=False, rng=None):  
    """Список сообщений (каждое — список itone-кадров) -> float32 GFSK.  
  
    Кадры внутри сообщения идут непрерывно, как в jtty_tx.cpp.  
    Переходы между тонами сглажены (BT=2.0, как render_gfsk в  
    waveform_kernels.f90); края сообщения — raised-cosine ramp nsym/8,  
    как apply_waveform_ramp в gen_ft8wave.f90.  
    После каждого сообщения — 100-мс хвост f0, затем пауза gap_s.  
    Дрейф считается по абсолютному времени файла.  
    В конце — trail_s тишины, чтобы декодер дочитал последний кадр."""  
    nsym = samples_per_symbol(fs)  
    lead = np.zeros(int(round(fs * lead_s)), dtype=np.float32)  
    gap = np.zeros(int(round(fs * gap_s)), dtype=np.float32)  
    trail = np.zeros(int(round(fs * trail_s)), dtype=np.float32)  
    tail = int(round(fs * TAIL_S))  
    nramp = max(1, nsym // 8)                    # как в референсе  
    step = _gfsk_step(nsym)                      # ступенька 0->1 за символ  
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(nramp) / nramp)  
    phase = (float(rng.uniform(0.0, 2.0 * np.pi))  
             if random_phase and rng is not None else 0.0)  
    t = 0.0  
    parts = [lead]  
    t += len(lead) / fs  
  
    for midx, msg in enumerate(messages):  
        # частотная посылка сообщения: тоны кадров + хвост f0,  
        # переходы сглажены GFSK-ступенькой  
        tones = [tone for fr in msg for tone in fr]  
        n_msg = len(tones) * nsym + tail  
        freq = np.empty(n_msg, dtype=np.float64)  
        half = nsym // 2                         # центр массива step  
        w = int(0.4 * nsym)                      # окно ±0.4 символа,  
                                                 # как region_samples=0.8*nsps  
                                                 # в waveform_kernels.f90  
        pos = 0  
        for tone in tones:  
            freq[pos:pos + nsym] = tone  
            pos += nsym  
        freq[pos:] = 0.0                         # хвост — тон f0  
        # сглаживание: окно ±0.4 символа, центрированное на каждой  
        # границе, где тон меняется (как H(s) в waveform_kernels.f90)  
        boundaries = [0] + [i for i in range(1, len(tones))  
                            if tones[i] != tones[i - 1]] + [len(tones)]  
        for b in boundaries:  
            new = tones[b] if b < len(tones) else 0.0  
            old = tones[b - 1] if b > 0 else 0.0  
            d = new - old  
            if not d:  
                continue  
            c = b * nsym                         # центр перехода — граница  
            lo = max(0, c - w)  
            hi = min(n_msg, c + w)  
            seg_step = step[half - (c - lo): half + (hi - c)]  
            freq[lo:hi] = old + d * seg_step  
  
        seg = np.empty(n_msg, dtype=np.float32)  
        for i in range(n_msg):  
            f = f0 + offset + drift * t + freq[i] * TONE_STEP  
            phase += 2.0 * np.pi * f / fs  
            seg[i] = level * np.sin(phase)  
            t += 1.0 / fs  
        # ramp на краях сообщения (raised cosine, nsym/8 отсчётов)  
        seg[:nramp] *= ramp  
        seg[-nramp:] *= ramp[::-1]  
        parts.append(seg)  
  
        if midx != len(messages) - 1:  
            parts.append(gap)  
            t += len(gap) / fs  
  
    parts.append(trail)  
    return np.concatenate(parts)  
  
  
def add_noise(sig, snr_db, rng):  
    """SNR относительно средней мощности всего файла (file SNR).  
    snr_db=None — чистый сигнал без шума."""  
    if snr_db is None:  
        return sig  
    noise = rng.standard_normal(len(sig)).astype(np.float32)  
    ps = float(np.mean(sig ** 2)) or 1.0  
    pn = float(np.mean(noise ** 2)) or 1.0  
    return sig + noise * np.sqrt(ps / pn * 10.0 ** (-snr_db / 10.0))  
  
  
def write_wav(path, x, fs=DEFAULT_FS):  
    x = np.asarray(x, dtype=np.float32)  
    peak = float(np.max(np.abs(x))) if x.size else 0.0  
    clipped = int(np.count_nonzero(np.abs(x) > 1.0))  
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)  
    path = Path(path)  
    path.parent.mkdir(parents=True, exist_ok=True)  
    with wave.open(str(path), "wb") as w:  
        w.setnchannels(1)  
        w.setsampwidth(2)  
        w.setframerate(fs)  
        w.writeframes(pcm.tobytes())  
    return {"peak": peak, "clipped_samples": clipped, "frames": len(pcm)}  
  
  
def generate(args, fs=None):  
    """Общая функция генерации для GUI и CLI."""  
    fs = int(fs or args.sample_rate)  
    if fs not in SUPPORTED_FS:  
        raise ValueError(f"Поддерживаются частоты: {SUPPORTED_FS}")  
    seed = None if args.random_seed else args.seed  
    rng_phase, rng_noise = (np.random.default_rng(s)  
                            for s in np.random.SeedSequence(seed).spawn(2))  
  
    if args.no_signal:  
        dur = args.dur if args.dur > 0 else 18.0  
        sig = (rng_noise.standard_normal(int(round(fs * dur))) * 0.1).astype(np.float32)  
        nframes = 0  
    else:  
        msg = message_frames(args.text, rus=getattr(args, "rus", False))  
        messages = [msg] * args.repeat  
        # проверка Найквиста: верхний тон + дрейф за весь файл  
        total_s = (args.lead if hasattr(args, "lead") else 0.5) + sum(  
            len(m) * 59 * SYMBOL_S + TAIL_S for m in messages) \
            + args.gap * (len(messages) - 1)  
        f_max = args.f0 + args.offset + 3 * TONE_STEP + abs(args.df) * total_s  
        if f_max >= fs / 2:  
            raise ValueError(  
                f"верхний тон {f_max:.1f} Гц выше Найквиста {fs / 2:.0f} Гц")  
        level = 10.0 ** (args.level_db / 20.0)   # dBFS -> амплитуда    
        sig = synth(messages, args.f0, fs=fs, offset=args.offset,    
                    drift=args.df, gap_s=args.gap, trail_s=args.trail,    
                    level=level,    
                    random_phase=args.random_phase, rng=rng_phase)    
        sig = add_noise(sig, args.snr, rng_noise)  
        peak = float(np.max(np.abs(sig)))  
        if peak > 0.98:                      # запас 0.02 до клиппинга  
            sig = sig * (0.98 / peak)  
        nframes = len(msg) * args.repeat  
  
    stats = write_wav(args.out, sig, fs)  
    return {  
        "path": str(args.out), "sample_rate": fs,  
        "duration": stats["frames"] / fs, "nframes": nframes,  
        "peak": stats["peak"], "clipped_samples": stats["clipped_samples"],  
    }  
  
  
def _parser():  
    ap = argparse.ArgumentParser(description="JTTY WAV generator (RU)")  
    ap.add_argument("--text", default="RU0AOG/B RU0AOG/B TESTING BEACON")  
    ap.add_argument("--rus", action="store_true",  
                    help="кириллица: атомы 'XXXX с транслитом "  
                         "(русский регистр TEXT5)")  
    ap.add_argument("--f0", type=float, default=1500.0)  
    ap.add_argument("--snr", type=float, default=None,  
                    help="file SNR, дБ; без флага — чистый сигнал без шума")  
    ap.add_argument("--offset", type=float, default=0.0)  
    ap.add_argument("--df", type=float, default=0.0, help="дрейф, Гц/с")  
    ap.add_argument("--repeat", type=int, default=1)  
    ap.add_argument("--gap", type=float, default=0.5,  
                    help="пауза между сообщениями, с")  
    ap.add_argument("--trail", type=float, default=1.0,  
                    help="тишина после хвоста, с (нужна декодеру)")  
    ap.add_argument("--level-db", type=float, default=DEFAULT_LEVEL_DB,    
                    dest="level_db",    
                    help="уровень сигнала, дБFS (<=0; по умолчанию %(default)s)")    
    ap.add_argument("--no-signal", action="store_true")  
    ap.add_argument("--dur", type=float, default=0.0)  
    ap.add_argument("--seed", type=int, default=0)  
    ap.add_argument("--random-seed", action="store_true")  
    ap.add_argument("--random-phase", action="store_true")  
    ap.add_argument("--sample-rate", type=int, choices=SUPPORTED_FS,  
                    default=DEFAULT_FS)  
    ap.add_argument("--out", default="jtty_test.wav")  
    return ap  
  
  
# ------------------------------- Tkinter GUI -------------------------------  
  
class JttyGeneratorGUI:  
    PROFILE_PRESETS = {  
        "Clean": dict(snr=20.0, use_noise=False, offset=0.0, df=0.0,  
                      repeat=1, gap=0.5, no_signal=False),  
        "Sensitivity": dict(snr=-15.0, use_noise=True, offset=0.0, df=0.0,  
                            repeat=3, gap=0.5, no_signal=False),  
        "AFC Offset +50": dict(snr=5.0, use_noise=True, offset=50.0, df=0.0,  
                               repeat=3, gap=0.5, no_signal=False),  
        "AFC Offset -50": dict(snr=5.0, use_noise=True, offset=-50.0, df=0.0,  
                               repeat=3, gap=0.5, no_signal=False),  
        "Frequency Drift": dict(snr=5.0, use_noise=True, offset=0.0, df=0.5,  
                                repeat=3, gap=0.5, no_signal=False),  
        "Noise Only": dict(snr=20.0, use_noise=False, offset=0.0, df=0.0,  
                           repeat=1, gap=0.5, no_signal=True),  
        "Long Beacon": dict(snr=10.0, use_noise=True, offset=0.0, df=0.0,  
                            repeat=10, gap=0.5, no_signal=False),  
        "Weak Signal": dict(snr=-18.0, use_noise=True, offset=0.0, df=0.0,  
                            repeat=5, gap=0.5, no_signal=False),  
    }  
  
    def __init__(self, root):  
        import tkinter as tk  
        from tkinter import ttk  
        self.tk, self.ttk = tk, ttk  
        self.root = root  
        root.title("JTTY WAV Generator (RU)")  
        root.minsize(720, 600)  
        self.vars = {}  
        self._build()  
        self._set_profile_values("Clean")  
  
    def var(self, name, value):  
        v = self.tk.BooleanVar(value=value) if isinstance(value, bool) else self.tk.StringVar(value=str(value))  
        self.vars[name] = v  
        return v  
  
    def _entry(self, parent, label, name, default, row, col=0, width=18):  
        ttk = self.ttk  
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=6, pady=5)  
        v = self.var(name, default)  
        e = ttk.Entry(parent, textvariable=v, width=width)    
        e.grid(row=row, column=col + 1, sticky="ew", padx=6, pady=5)    
        self._bind_cyr_hotkeys(e)    
        return e    
  
    def _check(self, parent, label, name, default, row, col=0):  
        v = self.var(name, default)  
        self.ttk.Checkbutton(parent, text=label, variable=v).grid(  
            row=row, column=col, columnspan=2, sticky="w", padx=6, pady=5)  
        return v  

    def _bind_cyr_hotkeys(self, widget):  
        """Ctrl+C/V/X/A в русской раскладке: Tkinter привязывает  
        сочетания к латинским keysym, поэтому кириллические  
        Control-клавиши маппируем на стандартные виртуальные события.  
        Кириллические буквы нельзя подставить в имя события  
        (<Control-KeyPress-с> -> TclError), поэтому ловим все  
        Control-KeyPress и смотрим event.keysym."""  
        pairs = {  
            'Cyrillic_ES': '<<Copy>>',       # С -> Ctrl+C  
            'Cyrillic_EM': '<<Paste>>',      # М -> Ctrl+V  
            'Cyrillic_CHE': '<<Cut>>',       # Ч -> Ctrl+X  
            'Cyrillic_EF': '<<SelectAll>>',  # Ф -> Ctrl+A  
            'Cyrillic_YA': '<<Undo>>',       # Я -> Ctrl+Z  
            'Cyrillic_EN': '<<Redo>>',       # Н -> Ctrl+Y  
        }  
  
        def _on_ctrl_key(event, _pairs=pairs):  
            virtual = _pairs.get(event.keysym)  
            if virtual:  
                event.widget.event_generate(virtual)  
                return "break"  
            return None  
  
        widget.bind("<Control-KeyPress>", _on_ctrl_key, add="+")  

    def _build(self):  
        tk, ttk = self.tk, self.ttk  
        outer = ttk.Frame(self.root, padding=10)  
        outer.pack(fill="both", expand=True)  
  
        header = ttk.Frame(outer)  
        header.pack(fill="x", pady=(0, 8))  
        ttk.Label(header, text="JTTY WAV Generator (RU)",  
                  font=("Segoe UI", 16, "bold")).pack(side="left")  
        ttk.Label(header, text="TEXT5 · CRC-12 · TBCC · CPFSK",  
                  foreground="#557").pack(side="right")  
  
        profile = ttk.LabelFrame(outer, text="Профили испытаний", padding=8)  
        profile.pack(fill="x", pady=(0, 8))  
        self.profile_var = tk.StringVar(value="Clean")  
        self.profile_combo = ttk.Combobox(  
            profile, textvariable=self.profile_var,  
            values=list(self.PROFILE_PRESETS), state="readonly", width=22)  
        self.profile_combo.pack(side="left", padx=(0, 8))  
        ttk.Button(profile, text="Применить", command=self._apply_profile).pack(side="left")  
        ttk.Button(profile, text="Сохранить текущий профиль…",  
                   command=self._save_profile).pack(side="left", padx=8)  
        ttk.Button(profile, text="Загрузить профиль…",  
                   command=self._load_profile).pack(side="left")  
  
        self.notebook = ttk.Notebook(outer)  
        self.notebook.pack(fill="both", expand=True)  
  
        signal = ttk.Frame(self.notebook, padding=12)  
        channel = ttk.Frame(self.notebook, padding=12)  
        output = ttk.Frame(self.notebook, padding=12)  
        self.notebook.add(signal, text="Сигнал")  
        self.notebook.add(channel, text="Канал и помехи")  
        self.notebook.add(output, text="Файл и генерация")  
  
        textbox = ttk.LabelFrame(signal, text="Текст передачи (TEXT5)", padding=8)  
        textbox.pack(fill="both", expand=True, pady=(0, 10))  
        self.text_widget = tk.Text(textbox, height=5, wrap="word", undo=True)    
        self.text_widget.pack(fill="both", expand=True)    
        self.text_widget.insert("1.0", "VVV RU0AOG/B RU0AOG/B TESTING BEACON ПРИВЕТ ВСЕМ!!! ПРОВЕРКА КИРИЛЛИЦЫ В JTTY")
        self._bind_cyr_hotkeys(self.text_widget)    
        rus_var = self.var("rus", True)    
        ttk.Checkbutton(textbox, variable=rus_var,  
                        text="Русский регистр: кириллица атомами 'XXXX"  
                        ).pack(anchor="w", pady=(6, 0))  
        ttk.Label(textbox,  
                  text=f"Допустимый алфавит: {ALPHABET}\n"    
                       f"Совместимость с WSJT-X: до {MAX_FRAMES} кадров "    
                       f"({MAX_TEXT_LEN} символов); длиннее — только "    
                       "для собственного декодера. "    
                       "Недопустимые символы заменяются на '#'.\n"    
                       "Русский регистр: кириллица транслитом по 4 символа "  
                       "в атоме, маркер ' в первой позиции.",  
                  wraplength=650, foreground="#666",  
                  justify="left").pack(anchor="w", pady=(6, 0))  
  
        params = ttk.LabelFrame(signal, text="Параметры модуляции", padding=8)  
        params.pack(fill="x")  
        self.rate_var = self.var("rate", "12 kHz")  
        ttk.Label(params, text="Частота дискретизации").grid(row=0, column=0, sticky="w", padx=6, pady=5)  
        ttk.Combobox(params, textvariable=self.rate_var,  
                     values=["12 kHz", "16 kHz", "Both (12 + 16 kHz)"],  
                     state="readonly", width=23).grid(row=0, column=1, sticky="w", padx=6, pady=5)  
        self._entry(params, "Нижний тон f0, Гц", "f0", 1500.0, 1)  
        self._entry(params, "Повторы", "repeat", 1, 2)  
        self._entry(params, "Пауза между сообщениями, с", "gap", 0.5, 3)  
        self._entry(params, "Уровень сигнала, дБFS", "level_db",    
                    DEFAULT_LEVEL_DB, 4)    
  
        chan_params = ttk.LabelFrame(channel, text="Частотные параметры", padding=8)  
        chan_params.pack(fill="x", pady=(0, 10))  
        self._check(chan_params, "Добавить шум (SNR)", "use_noise", False, 0)  
        self._entry(chan_params, "SNR по всему файлу, дБ", "snr", 20.0, 1)  
        self._entry(chan_params, "Частотное смещение, Гц", "offset", 0.0, 2)  
        self._entry(chan_params, "Линейный дрейф, Гц/с", "df", 0.0, 3)  
        checks = ttk.LabelFrame(channel, text="Дополнительные режимы", padding=8)  
        checks.pack(fill="x")  
        self._check(checks, "Случайная начальная фаза", "random_phase", True, 0)  
        self._check(checks, "Случайный seed при каждом запуске", "random_seed", False, 1)  
        self._check(checks, "Noise-only: генерировать только шум", "no_signal", False, 2)  
        self._entry(checks, "Длительность Noise-only, с", "dur", 18.0, 3)  
        self._entry(checks, "Seed", "seed", 0, 4)  
  
        filebox = ttk.LabelFrame(output, text="Выходной файл", padding=8)  
        filebox.pack(fill="x", pady=(0, 10))  
        self.out_var = self.var("out", "jtty_test_ru.wav")  
        out_entry = ttk.Entry(filebox, textvariable=self.out_var)    
        out_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))    
        self._bind_cyr_hotkeys(out_entry)  
        ttk.Button(filebox, text="Обзор…", command=self._browse).pack(side="right")  
  
        info = ttk.LabelFrame(output, text="Формат", padding=8)  
        info.pack(fill="x", pady=(0, 10))  
        ttk.Label(info, text="Mono · PCM signed 16-bit · 12/16 kHz · 32 ms/symbol · 59 symbols/frame").pack(anchor="w")  
  
        self.generate_button = ttk.Button(output, text="Сгенерировать WAV",  
                                          command=self._generate)  
        self.generate_button.pack(fill="x", pady=(8, 6), ipady=7)  
        self.status = tk.StringVar(value="Готов к генерации")  
        ttk.Label(output, textvariable=self.status, wraplength=650).pack(fill="x", pady=4)  
        self.log = tk.Text(output, height=7, wrap="word", state="disabled")  
        self.log.pack(fill="both", expand=True, pady=(6, 0))  
  
    def _get_args(self, out_path, fs):  
        from types import SimpleNamespace  
        repeat = int(self.vars["repeat"].get())  
        if repeat < 1:  
            raise ValueError("Повторы должны быть не меньше 1")  
        gap = float(self.vars["gap"].get())  
        f0 = float(self.vars["f0"].get())  
        snr = (float(self.vars["snr"].get())  
               if self.vars["use_noise"].get() else None)  
        offset = float(self.vars["offset"].get())  
        df = float(self.vars["df"].get())  
        dur = float(self.vars["dur"].get())  
        seed = int(self.vars["seed"].get())  
        level_db = float(self.vars["level_db"].get())    
        rus = self.vars["rus"].get()  
        if gap < 0 or dur < 0:  
            raise ValueError("Пауза и длительность не могут быть отрицательными")  
        if level_db > 0.0:    
            raise ValueError("Уровень не может быть выше 0 дБFS")    
        text = self.text_widget.get("1.0", "end-1c")  
        if not self.vars["no_signal"].get():  
            text = normalize_jtty(text)  
            if not text:  
                raise ValueError("Введите текст для передачи")  
            if not rus and any(c in RU_MAP for c in text):    
                self.vars["rus"].set(True)    
                rus = True    
        return SimpleNamespace(  
            text=text, f0=f0, snr=snr, offset=offset, df=df,  
            repeat=repeat, gap=gap, trail=1.0, level_db=level_db, rus=rus,    
            no_signal=self.vars["no_signal"].get(),  
            dur=dur, seed=seed, random_seed=self.vars["random_seed"].get(),  
            random_phase=self.vars["random_phase"].get(),  
            sample_rate=fs, out=out_path)  
  
    def _generate(self):  
        from tkinter import messagebox  
        try:  
            selected = self.rate_var.get()  
            rates = (12000, 16000) if selected.startswith("Both") else (  
                12000 if selected.startswith("12") else 16000,)  
            base = Path(self.out_var.get()).expanduser()  
            if not str(base).strip():  
                raise ValueError("Укажите имя выходного файла")  
            if not base.suffix:  
                base = base.with_suffix(".wav")  
            jobs = []  
            for fs in rates:  
                target = base if len(rates) == 1 else base.with_name(  
                    f"{base.stem}_{fs // 1000}k{base.suffix}")  
                jobs.append((self._get_args(str(target), fs), fs))  
        except Exception as exc:  
            messagebox.showerror("Ошибка", str(exc))  
            return  
  
        self.generate_button.configure(state="disabled")  
        self.status.set("Генерация…")  
        import threading  
        threading.Thread(target=self._worker, args=(jobs,),  
                         daemon=True).start()  
  
    def _worker(self, jobs):  
        try:  
            results = [generate(args, fs) for args, fs in jobs]  
            self.root.after(0, self._on_done, results, None)  
        except Exception as exc:  
            self.root.after(0, self._on_done, None, exc)  
  
    def _on_done(self, results, exc):  
        from tkinter import messagebox  
        self.generate_button.configure(state="normal")  
        if exc is not None:  
            self.status.set("Ошибка генерации")  
            messagebox.showerror("Ошибка", str(exc))  
            return  
        lines, warnings = [], []  
        for r in results:  
            lines.append(  
                f"{r['path']}: {r['sample_rate']} Hz, {r['duration']:.2f} s, "  
                f"кадров: {r['nframes']}, peak={r['peak']:.3f}, "  
                f"clipping samples={r['clipped_samples']}")  
            if r["clipped_samples"]:  
                warnings.append(  
                    f"{r['path']}: {r['clipped_samples']} отсчётов "  
                    "обрезано — фактический SNR файла искажён")  
        self._append_log("\n".join(lines + warnings))  
        self.status.set("Генерация завершена")  
        if warnings:  
            messagebox.showwarning("JTTY WAV Generator", "\n".join(warnings))  
  
    def _append_log(self, text):  
        self.log.configure(state="normal")  
        self.log.insert("end", text + "\n\n")  
        self.log.see("end")  
        self.log.configure(state="disabled")  
  
    def _browse(self):  
        from tkinter import filedialog  
        path = filedialog.asksaveasfilename(  
            title="Сохранить WAV", defaultextension=".wav",  
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")],  
            initialfile=Path(self.out_var.get()).name)  
        if path:  
            self.out_var.set(path)  
  
    def _set_profile_values(self, name):  
        values = self.PROFILE_PRESETS.get(name)  
        if not values:  
            return  
        for key, value in values.items():  
            self.vars[key].set(str(value) if not isinstance(value, bool) else value)  
  
    def _apply_profile(self):  
        name = self.profile_var.get()  
        if name in self.PROFILE_PRESETS:  
            self._set_profile_values(name)  
        else:  
            from tkinter import messagebox  
            messagebox.showwarning("Профиль", "Для пользовательского профиля используйте загрузку JSON.")  
  
    def _profile_data(self):  
        data = {k: v.get() for k, v in self.vars.items()}  
        data["text"] = self.text_widget.get("1.0", "end-1c")  
        data["rate"] = self.rate_var.get()  
        data["out"] = self.out_var.get()  
        return data  
  
    def _save_profile(self):  
        from tkinter import filedialog, messagebox  
        path = filedialog.asksaveasfilename(  
            title="Сохранить профиль", defaultextension=".json",  
            filetypes=[("JSON", "*.json")])  
        if not path:  
            return  
        try:  
            Path(path).write_text(json.dumps(self._profile_data(), ensure_ascii=False, indent=2),  
                                  encoding="utf-8")  
            messagebox.showinfo("Профиль", f"Профиль сохранён:\n{path}")  
        except Exception as exc:  
            messagebox.showerror("Профиль", str(exc))  
  
    def _load_profile(self):  
        from tkinter import filedialog, messagebox  
        path = filedialog.askopenfilename(  
            title="Загрузить профиль", filetypes=[("JSON", "*.json")])  
        if not path:  
            return  
        try:  
            data = json.loads(Path(path).read_text(encoding="utf-8"))  
            for key, value in data.items():  
                if key == "text":  
                    self.text_widget.delete("1.0", "end")  
                    self.text_widget.insert("1.0", str(value))  
                elif key == "rate":  
                    self.rate_var.set(str(value))  
                elif key == "out":  
                    self.out_var.set(str(value))  
                elif key in self.vars:  
                    self.vars[key].set(value)  
            messagebox.showinfo("Профиль", "Настройки загружены")  
        except Exception as exc:  
            messagebox.showerror("Профиль", str(exc))  
  
  
def run_gui():  
    import tkinter as tk  
    root = tk.Tk()  
    JttyGeneratorGUI(root)  
    root.mainloop()  
  
  
def main():  
    import sys  
    # Без аргументов — GUI; любые флаги — CLI-режим.  
    if len(sys.argv) == 1:  
        run_gui()  
        return  
    ap = _parser()  
    a = ap.parse_args()  
    if a.repeat < 1:  
        ap.error("--repeat должен быть не меньше 1")  
    if a.gap < 0 or a.dur < 0 or a.trail < 0:  
        ap.error("--gap, --trail и --dur не могут быть отрицательными")  
    if a.level_db > 0.0:    
        ap.error("--level-db должен быть <= 0 дБFS")    
    try:  
        result = generate(a, a.sample_rate)  
    except Exception as exc:  
        ap.error(str(exc))  
    print(f"{result['path']}: {result['duration']:.1f} с, "  
          f"{result['nframes']} кадров, FS={result['sample_rate']} Гц, "  
          f"f0={a.f0} Гц, offset={a.offset} Гц, drift={a.df} Гц/с, "  
          f"SNR={a.snr if a.snr is not None else 'off'} дБ, "    
          f"level={a.level_db:.1f} дБFS, "    
          f"peak={result['peak']:.3f}, "  
          f"clipping={result['clipped_samples']} samples")  
    if result["clipped_samples"]:  
        print(f"ВНИМАНИЕ: {result['clipped_samples']} отсчётов обрезано — "  
              "фактический SNR файла искажён")  
  
  
if __name__ == "__main__":  
    main()
