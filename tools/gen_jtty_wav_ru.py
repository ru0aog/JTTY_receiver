#!/usr/bin/env python3  
# -*- coding: utf-8 -*-  
# tools/gen_jtty_wav_ru.py — генератор тестовых WAV-файлов моды JTTY  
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
#   - FEC: tail-biting свёрточный код r=1/2, K=10, полиномы 0o1167/0o1545;  
#   - 59 символов кадра: 13 sync (IS13) + 46 данных, 4-FSK, Gray-маппинг;  
#   - символ 32 мс, шаг тонов 31.25 Гц, кадр 1.888 с;  
#   - сообщение: до 16 кадров (80 символов), последний кадр с EOM=1.  
#  
# Русский регистр (надстройка над TEXT5, кодек не меняется):  
#   - кириллический сегмент кодируется атомами вида 'XXXX:  
#     апостроф в первой позиции — индикатор русского регистра  
#     (по аналогии с регистром РУС в МТК-2), затем 4 символа транслита;  
#   - латинские сегменты идут обычными 5-символьными атомами;  
#   - латиница и цифры завершают русский сегмент;    
#     пробел остаётся внутри русского сегмента как обычный    
#     символ TEXT5 (сохраняет границы слов, не тратит атом);    
#   - пунктуация из алфавита TEXT5 остаётся внутри русского сегмента;  
#   - референсный декодер выдаёт транслит как есть — оператор читает  
#     апостроф как «русский регистр» и восстанавливает буквы по таблице.  
#  
# Таблица транслита (29 кодов на 33 буквы, упрощённая  
# радиотелеграфная орфография — Ч/4 и Ь/Ъ/" не различаются):  
#   АA БB ВW ГG ДD Е/ЁE ЖV ЗZ И/ЙI КK ЛL МM НN ОO ПP РR СS ТT  
#   УU ФF ХH ЦC Ч4 Ш/ЩX Ъ/Ь" ЫY Э& ЮJ ЯQ  
#  
# Форма сигнала (соответствует waveform_kernels.f90, BT=2.0):  
#   - GFSK: частотная посылка — сумма гауссовых импульсов P(t) =  
#     0.5*[erf(k(t+0.5)) - erf(k(t-0.5))], BT=2.0, длина 3 символа  
#     (как render_gfsk в waveform_kernels.f90);  
#   - ramp 4 мс (nsym/8) raised-cosine на старте и конце сообщения;  
#   - фаза непрерывна через всё сообщение и между сообщениями;  
#   - хвост 100 мс на f0 после каждого сообщения (как jtty_tx.cpp).  
#  
# Канал и помехи (тестовые надстройки, в референсе отсутствуют):  
#   - AWGN с заданным SNR (file SNR, относительно средней мощности);  
#   - частотный offset и линейный дрейф частоты, Гц/с;  
#   - частота дискретизации задаётся ключом --sample-rate  
#     (12000 или 16000 Гц, по умолчанию 16000);  
#   - уровень сигнала 0..1 (CLI использует 1.0; DEFAULT_LEVEL=0.3  
#     ~ -10 dBFS — дефолт synth() для вызовов из кода);  
#   - повторы сообщения с паузой, тишина в конце файла;  
#   - режим "только шум" для калибровки.  
#  
# Примеры:  
#   python tools/gen_jtty_wav_ru.py --text "ПРИВЕТ МИР" --rus --out ru.wav  
#   python tools/gen_jtty_wav_ru.py --text "RU0AOG/B" --out jtty_base.wav  
#   python tools/gen_jtty_wav_ru.py --sample-rate 12000 --rus \  
#       --text "МАЯК RU0AOG ПЕРЕДАЁТ" --out ru_12k.wav  
#  
# Проверка результата:  
#   python tools/run_offline.py ru.wav --mode jtty --f0 953 --json  
  
  
import argparse  
import math  
import wave  
from pathlib import Path  
from types import SimpleNamespace  
  
import numpy as np  
from scipy.special import erf  
  
FS = 16000                     # частота дискретизации файла, Гц  
DEFAULT_FS = FS  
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
DEFAULT_LEVEL = 0.3        # ~-10 dBFS, типичный уровень для WSJT-X  
MAX_FRAMES = 16          # как JTTY_MAX_FRAMES в jtty_tx.cpp  
MAX_TEXT_LEN = 80        # 16 кадров * 5 символов  
  
# Маркер русского регистра — первый символ русского TEXT5-атома.  
RUS_MARK = "'"  
  
# Таблица транслита кириллицы в алфавит TEXT5 (29 кодов на 33 буквы).  
# Объединённые пары (упрощённая радиотелеграфная орфография):  
#   Е/Ё -> E, И/Й -> I, Ш/Щ -> X, Ъ/Ь -> "  
# Ч -> 4 (в принятом тексте читается как Ч, а не цифра).  
RU_MAP = {  
    "А": "A", "Б": "B", "В": "W", "Г": "G", "Д": "D",  
    "Е": "E", "Ё": "E", "Ж": "V", "З": "Z",  
    "И": "I", "Й": "I", "К": "K", "Л": "L", "М": "M",  
    "Н": "N", "О": "O", "П": "P", "Р": "R", "С": "S",  
    "Т": "T", "У": "U", "Ф": "F", "Х": "H", "Ц": "C",  
    "Ч": "4", "Ш": "X", "Щ": "X", "Ъ": '"', "Ы": "Y",  
    "Ь": '"', "Э": "&", "Ю": "J", "Я": "Q",  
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
    Кириллица пропускается как есть — обрабатывается русским сегментом."""  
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
    """Делит нормализованный текст на сегменты:  
    ('ru', текст) — кириллица + пунктуация TEXT5 (кроме пробела);  
    ('lat', текст) — латиница, цифры, пробелы и прочие символы TEXT5.  
  
    Правила (зафиксированная спецификация):    
      - кириллическая буква продолжает/начинает русский сегмент;    
      - пробел остаётся внутри русского сегмента (граница слов) и      
        завершает латинский сегмент, прилипая к началу следующего —    
        в том числе хвостовой пробел русского сегмента перед            
        латиницей переносится в латинский сегмент;                      
      - латиница и цифры завершают русский сегмент;    
      - пунктуация из ALPHABET остаётся внутри русского сегмента;  
      - апостроф зарезервирован (маркер регистра) — внутри русского  
        сегмента завершает его, чтобы не создать ложный маркер.  
    """  
    segs = []  
    cur = []  
    cur_ru = None  
  
    def flush():  
        nonlocal cur, cur_ru  
        if cur:  
            segs.append(("ru" if cur_ru else "lat", "".join(cur)))  
            cur = []  
            cur_ru = None  
  
    # Пробел внутри русского сегмента остаётся в нём как обычный        
    # символ TEXT5 — сохраняет границы слов и не тратит атом.        
    # Пробел завершает латинский сегмент и «прилипает» к началу        
    # следующего — латинского или русского: в хвосте атома он        
    # неотличим от паддинга, в начале 'XXXX — значимый символ.        
    pending_space = False        
    
    for c in text:    
        is_ru_char = c in RU_MAP    
        # пунктуация TEXT5 — «нейтральная»: внутри русского    
        # сегмента остаётся, сама сегмент не начинает.    
        # isalnum() отсекает латиницу и цифры — они завершают    
        # русский сегмент и идут обычными атомами.    
        is_neutral = (c in ALPHABET and not c.isalnum()    
                      and c not in (" ", RUS_MARK))    
    
        if c == " ":      
            if cur_ru:      
                # пробел остаётся внутри русского сегмента      
                cur.append(c)      
            elif cur_ru is None:      
                # пробел между сегментами — запомнить      
                pending_space = True      
            else:      
                # Пробел завершает латинский сегмент: в хвосте      
                # атома он неотличим от паддинга и срезается      
                # рендером. Переносим в начало следующего      
                # сегмента — там он значим (' PRIW, ' 4AST).      
                flush()      
                pending_space = True      
            continue      
  
        if cur_ru is None:    
            # начало нового сегмента    
            cur_ru = is_ru_char    
            if pending_space:    
                # пробел сохраняется в начале сегмента —    
                # и латинского, и русского (внутри атома 'XXXX    
                # он обычный символ TEXT5, граница слов)    
                cur.append(" ")    
            pending_space = False    
            cur.append(c)
        elif cur_ru:    
            # внутри русского сегмента    
            if is_ru_char or is_neutral:    
                cur.append(c)    
            else:    
                # Хвостовые пробелы русского сегмента — не паддинг,    
                # а граница слов: переносим их в начало латинского    
                # сегмента ('EZD' + ' 4 RU' вместо 'EZD ' + '4 RU'),    
                # иначе рендер срежет их как паддинг атома.    
                while cur and cur[-1] == " ":    
                    cur.pop()    
                    pending_space = True    
                flush()    
                cur_ru = False    
                if pending_space:    
                    cur.append(" ")    
                    pending_space = False    
                cur.append(c)    
        else:  
            # внутри латинского сегмента  
            if is_ru_char:  
                flush()  
                cur_ru = True  
                cur.append(c)  
            else:  
                cur.append(c)  
    flush()  
    return segs  
  
  
def encode_russian_segment(seg):  
    """Кириллический сегмент -> список атомов 'XXXX.  
    Каждый атом: апостроф + 4 символа транслита."""  
    translit = "".join(RU_MAP.get(c, c) for c in seg)  
    if RUS_MARK in translit:  
        raise ValueError(  
            "апостроф зарезервирован как маркер русского регистра "  
            "и не может передаваться внутри русского сегмента")  
    return [RUS_MARK + translit[i:i + 4]  
            for i in range(0, len(translit), 4)]  
  
  
def message_frames(text, rus=False):  
    """Текст -> TEXT5-атомы; EOM только у последнего.  
  
    rus=False: обычные атомы по 5 символов (как jtty_tx.cpp).  
    rus=True:  кириллические сегменты -> атомы 'XXXX (апостроф +  
               4 символа транслита), латинские — обычные атомы  
               по 5 символов.  
  
    Текст нормализуется как в jtty_tx.cpp; число атомов ограничено  
    MAX_FRAMES (16 кадров), как в эталонном передатчике."""  
    text = normalize_jtty(text)  
    if not text:  
        raise ValueError("пустое сообщение после нормализации")  
  
    if rus:  
        atoms = []  
        for kind, seg in split_text_segments(text):  
            if kind == "ru":  
                atoms.extend(encode_russian_segment(seg))  
            else:  
                atoms.extend(seg[i:i + 5]  
                             for i in range(0, len(seg), 5))  
    else:  
        if len(text) > MAX_TEXT_LEN:  
            raise ValueError(  
                f"сообщение длиннее {MAX_TEXT_LEN} символов "  
                f"({len(text)}): не помещается в {MAX_FRAMES} кадров JTTY")  
        atoms = [text[i:i + 5] for i in range(0, len(text), 5)]  
  
    if len(atoms) > MAX_FRAMES:  
        raise ValueError(  
            f"сообщение занимает {len(atoms)} атомов: "  
            f"не помещается в {MAX_FRAMES} кадров JTTY")  
  
    return [build_frame(text5_payload(a, eom=(i == len(atoms) - 1)))  
            for i, a in enumerate(atoms)]  
  
  
def synth(messages, f0, *, fs=DEFAULT_FS, offset=0.0, drift=0.0,  
          gap_s=0.5, lead_s=0.5, trail_s=1.0, level=DEFAULT_LEVEL,  
          random_phase=False, rng=None):  
    """  
    Синтез JTTY с Gaussian frequency-pulse train, BT=2.  
  
    Интерфейс совместим с прежней synth().  
  
    messages:  
        Список сообщений. Каждое сообщение — список кадров,  
        каждый кадр содержит 59 тоновых символов.  
  
    offset:  
        Постоянный частотный сдвиг, Гц.  
  
    drift:  
        Линейный дрейф, Гц/с.  
  
    Примечание:  
        GFSK формируется суммированием Gaussian frequency pulses.  
        Offset и drift добавляются отдельно к мгновенной частоте.  
    """  
    if fs not in SUPPORTED_FS:  
        raise ValueError(f"Поддерживаются частоты: {SUPPORTED_FS}")  
    nsps = samples_per_symbol(fs)  
  
    if not messages:  
        raise ValueError("нет сообщений для синтеза")  
  
    if not math.isfinite(f0) or f0 <= 0:  
        raise ValueError("f0 должен быть положительным")  
  
    if not math.isfinite(offset) or not math.isfinite(drift):  
        raise ValueError("offset и drift должны быть конечными")  
  
    if not math.isfinite(level) or not 0.0 <= level <= 1.0:  
        raise ValueError("level должен находиться в диапазоне 0..1")  
  
    if not all(math.isfinite(v) for v in (gap_s, lead_s, trail_s)):  
        raise ValueError("временные интервалы должны быть конечными")  
    if gap_s < 0 or lead_s < 0 or trail_s < 0:  
        raise ValueError("временные интервалы не могут быть отрицательными")  
  
    # Gaussian frequency pulse, BT=2, длительность 3 символа.  
    # Центр импульса расположен на 1.5 символа.  
    pulse_len = 3 * nsps  
  
    # t = (i - 1.5*nsps)/nsps, i = 1..3*nsps (1-based, как в референсе)  
    pulse_t = (  
        np.arange(pulse_len, dtype=np.float64) + 1.0  
        - 1.5 * nsps  
    ) / nsps  
  
    k = math.pi * math.sqrt(2.0 / math.log(2.0)) * 2.0  
  
    # P(t) = 0.5 * [erf(k*(t+0.5)) - erf(k*(t-0.5))]  
    pulse = 0.5 * (  
        erf(k * (pulse_t + 0.5)) -  
        erf(k * (pulse_t - 0.5))  
    )  
  
    lead_n = int(round(fs * lead_s))  
    gap_n = int(round(fs * gap_s))  
    trail_n = int(round(fs * trail_s))  
    tail_n = int(round(fs * TAIL_S))  
  
    # Начальная фаза.  
    if random_phase and rng is None:  
        raise ValueError("random_phase=True требует rng")  
    phase = (  
        float(rng.uniform(0.0, 2.0 * math.pi))  
        if random_phase  
        else 0.0  
    )  
  
    # Абсолютное время файла.  
    t_abs = 0.0  
  
    parts = []  
  
    if lead_n:  
        parts.append(np.zeros(lead_n, dtype=np.float32))  
        t_abs += lead_n / fs  
  
    # Raised cosine ramp: nsps/8 отсчётов.  
    nramp = max(1, nsps // 8)  
    ramp = 0.5 - 0.5 * np.cos(  
        np.pi * np.arange(nramp) / nramp  
    )  
  
    for midx, msg in enumerate(messages):  
  
        # Проверка каждого кадра до разворачивания: кадры 58+60  
        # символов дали бы сумму 118, кратную 59 — проверка по  
        # развёрнутому массиву этого не поймала бы.  
        if len(msg) > MAX_FRAMES:  
            raise ValueError(  
                f"сообщение {midx}: {len(msg)} кадров, "  
                f"максимум {MAX_FRAMES}")  
        for fi, frame in enumerate(msg):  
            if len(frame) != 59:  
                raise ValueError(  
                    f"сообщение {midx}, кадр {fi}: "  
                    f"{len(frame)} символов вместо 59")  
  
        # Разворачиваем кадры в последовательность тонов.  
        tones = np.asarray(  
            [tone for frame in msg for tone in frame],  
            dtype=np.float64  
        )  
  
        if tones.size == 0:  
            raise ValueError("пустое сообщение")  
  
        if not np.all(np.isfinite(tones)):  
            raise ValueError("номера тонов должны быть конечными")  
  
        if np.any((tones < 0) | (tones > 3)):  
            raise ValueError("номер JTTY-тона должен быть 0..3")  
  
        if np.any(tones != np.floor(tones)):  
            raise ValueError("номера тонов должны быть целыми 0..3")  
  
        n_symbols = len(tones)  
        n_samples = n_symbols * nsps + tail_n   # хвост — часть посылки  
  
        # Фиктивные символы на концах для продолжения  
        # частотного импульса за границами полезной последовательности.  
        # Хвост — тон 0 (f0): переход последнего тона в f0 сглажен.  
        n_tail_sym = -(-tail_n // nsps) if tail_n else 0   # ceil  
        extended = np.concatenate((  
            tones[:1],  
            tones,  
            np.zeros(n_tail_sym + 1)  
        ))  
  
        # Суммирование частотных импульсов.  
        # Импульс символа j центрирован на границе j*nsps  
        # (начало символа): вклад занимает [j-1.5, j+1.5] символа.  
        dphi = np.zeros(  
            len(extended) * nsps + 2 * nsps,  
            dtype=np.float64  
        )  
  
        scale = 2.0 * math.pi / nsps  
  
        for j, tone in enumerate(extended):  
            start = j * nsps - nsps // 2  
            if start < 0:  
                # левый край импульса за пределами буфера — берём хвост  
                dphi[0:start + pulse_len] += scale * tone * pulse[-start:]  
            else:  
                dphi[start:start + pulse_len] += scale * tone * pulse  
  
        # Извлекаем участок полезных символов.  
        # Импульс extended[j] центрирован в dphi на (j+1)*nsps;  
        # tones[k] = extended[k+1] -> центр (k+2)*nsps.  
        # Чтобы центр символа k (k*nsps + nsps/2 в extracted)  
        # совпал с его импульсом: start = 1.5*nsps.  
        start = nsps + nsps // 2  
        dphi = dphi[start:start + n_samples]  
  
        # Внешний частотный сдвиг и линейный дрейф.  
        sample_index = np.arange(n_samples, dtype=np.float64)  
        local_time = t_abs + sample_index / fs  
  
        # dphi — приращение фазы модуляции.  
        # Дополнительно интегрируем несущую, offset и drift.  
        # Частота берётся в середине отсчётного интервала (midpoint):  
        # точный интеграл линейного дрейфа на каждом шаге, согласовано  
        # с аналитическим интегрированием дрейфа в паузе ниже.  
        carrier_freq = f0 + offset + drift * (local_time + 0.5 / fs)  
  
        # Фаза отсчёта i — сумма приращений ДО i (как integrate_phase:  
        # phases(i)=phi, затем phi+=increment). cumsum сдвигаем на  
        # один отсчёт: вычитаем текущее приращение.  
        increments = dphi + 2.0 * math.pi * carrier_freq / fs  
        phase_samples = phase + np.cumsum(increments) - increments  
  
        seg = (level * np.sin(phase_samples)).astype(np.float32)  
  
        # Ramp на самых краях посылки (хвост входит в посылку).  
        seg[:nramp] *= ramp  
        seg[-nramp:] *= ramp[::-1]  
  
        parts.append(seg)  
  
        # Фаза после посылки (символы + хвост).  
        phase = float(phase_samples[-1] + increments[-1])  
  
        t_abs += n_samples / fs  
  
        # Пауза между сообщениями.  
        if midx != len(messages) - 1 and gap_n:  
            parts.append(np.zeros(gap_n, dtype=np.float32))  
  
            # Фаза продолжает вращаться на несущей в паузе.  
            # Дрейф интегрируется по абсолютному времени.  
            t1 = t_abs  
            t2 = t_abs + gap_n / fs  
  
            phase += 2.0 * math.pi * (  
                (f0 + offset) * (t2 - t1) +  
                0.5 * drift * (t2 * t2 - t1 * t1)  
            )  
  
            t_abs = t2  
  
    if trail_n:  
        parts.append(np.zeros(trail_n, dtype=np.float32))  
  
    return np.concatenate(parts)  
  
  
def add_noise(sig, snr_db, rng):  
    """SNR относительно средней мощности всего файла (file SNR).  
    snr_db=None — чистый сигнал без шума."""  
    if snr_db is None or sig.size == 0:  
        return sig  
    if not math.isfinite(snr_db):  
        raise ValueError("snr_db должен быть конечным числом")  
    noise = rng.standard_normal(len(sig))   # float64 до сложения  
    ps = float(np.mean(sig.astype(np.float64) ** 2))  
    if ps == 0.0:  
        # нулевой сигнал (level=0): SNR не определён,  
        # возвращаем тишину вместо шума произвольной мощности  
        return sig  
    pn = float(np.mean(noise ** 2)) or 1.0  
    return sig + (noise * np.sqrt(ps / pn * 10.0 ** (-snr_db / 10.0))  
                  ).astype(np.float32)  
  
  
def write_wav(path, x, fs=DEFAULT_FS):  
    x = np.asarray(x, dtype=np.float32)  
    if x.size and not np.all(np.isfinite(x)):  
        raise ValueError("сигнал содержит NaN или Inf — файл не записан")  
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
        if not math.isfinite(args.dur):  
            raise ValueError("dur должен быть конечным числом")  
        if args.dur < 0:  
            raise ValueError("dur не может быть отрицательным")  
        dur = args.dur if args.dur > 0 else 18.0  
        n = max(1, int(round(fs * dur)))   # dur>0, но < 1/fs — минимум отсчёт  
        sig = (rng_noise.standard_normal(n) * 0.1).astype(np.float32)  
        nframes = 0  
    else:  
        if args.repeat < 1:  
            raise ValueError("repeat должен быть >= 1")  
        msg = message_frames(args.text, rus=args.rus)  
        messages = [msg] * args.repeat  
        # проверка Найквиста: верхний тон + дрейф за весь файл  
        total_s = 0.5 + sum(   # lead_s=0.5 — литерал, как в synth()  
            len(m) * 59 * SYMBOL_S + TAIL_S for m in messages) \
            + args.gap * (len(messages) - 1)  
        # +0.5 шага тона — инженерный запас на overshoot GFSK-импульсов,  
        # не строгая граница мгновенной частоты  
        f_max = (args.f0 + args.offset + 3.5 * TONE_STEP  
                 + abs(args.df) * total_s)  
        f_min = (args.f0 + args.offset - 0.5 * TONE_STEP  
                 - abs(args.df) * total_s)  
        if f_max >= fs / 2:  
            raise ValueError(  
                f"верхний тон {f_max:.1f} Гц выше Найквиста {fs / 2:.0f} Гц")  
        if f_min <= 0:  
            raise ValueError(  
                f"нижний тон {f_min:.1f} Гц уходит ниже 0 Гц")  
        sig = synth(messages, args.f0, fs=fs, offset=args.offset,  
                    drift=args.df, gap_s=args.gap, trail_s=args.trail,  
                    level=args.level,  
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
  
  
def main():  
    ap = argparse.ArgumentParser(  
        description="Генератор JTTY WAV для офлайн-стенда "  
                    "(с поддержкой кириллицы)")  
    ap.add_argument("--text", default="RU0AOG/B RU0AOG/B TESTING BEACON")  
    ap.add_argument("--rus", action="store_true",  
                    help="кириллица: атомы 'XXXX с транслитом "  
                         "(русский регистр TEXT5)")  
    ap.add_argument("--f0", type=float, default=953.125,  
                    help="нижний тон, Гц")  
    ap.add_argument("--snr", type=float, default=20.0,  
                    help="SNR, дБ (file SNR)")  
    ap.add_argument("--offset", type=float, default=0.0,  
                    help="сдвиг частоты, Гц")  
    ap.add_argument("--df", type=float, default=0.0,  
                    help="линейный дрейф, Гц/с")  
    ap.add_argument("--repeat", type=int, default=1)  
    ap.add_argument("--gap", type=float, default=0.5,  
                    help="пауза между повторами, с")  
    ap.add_argument("--trail", type=float, default=1.0,  
                    help="тишина после хвоста, с")  
    ap.add_argument("--dur", type=float, default=0.0,  
                    help="длительность noise-only, с (0 = 18 с)")  
    ap.add_argument("--seed", type=int, default=0)  
    ap.add_argument("--sample-rate", type=int, default=FS,  
                    choices=SUPPORTED_FS,  
                    help="частота дискретизации WAV, Гц "  
                         "(по умолчанию %(default)s)")  
    ap.add_argument("--no-signal", action="store_true")  
    ap.add_argument("--out", default="jtty_test.wav")  
    a = ap.parse_args()  
  
    if a.repeat < 1:  
        ap.error("--repeat должен быть >= 1")  
    if a.gap < 0 or a.trail < 0 or a.dur < 0:  
        ap.error("--gap, --trail и --dur не могут быть отрицательными")  
    if a.f0 <= 0:  
        ap.error("--f0 должен быть положительным")  
    for name in ("f0", "snr", "offset", "df", "gap", "trail", "dur"):  
        if not math.isfinite(getattr(a, name)):  
            ap.error(f"--{name} должен быть конечным числом")  
  
    args = SimpleNamespace(  
        text=a.text, f0=a.f0, snr=a.snr, offset=a.offset, df=a.df,  
        repeat=a.repeat, gap=a.gap, trail=a.trail, level=1.0,  
        no_signal=a.no_signal, dur=a.dur, seed=a.seed, rus=a.rus,  
        random_phase=False, random_seed=False, out=a.out,  
        sample_rate=a.sample_rate)  
    try:  
        result = generate(args, a.sample_rate)  
    except Exception as exc:  
        ap.error(str(exc))  
    if a.no_signal:  
        print(f"{result['path']}: {result['duration']:.1f} с, "  
              f"только шум, FS={a.sample_rate} Гц, "  
              f"peak={result['peak']:.3f}, "  
              f"clipping={result['clipped_samples']} samples")  
    else:  
        print(f"{result['path']}: {result['duration']:.1f} с, "  
              f"{result['nframes']} кадров, FS={a.sample_rate} Гц, "  
              f"f0={a.f0} Гц, offset={a.offset} Гц, drift={a.df} Гц/с, "  
              f"SNR={a.snr} дБ, peak={result['peak']:.3f}, "  
              f"clipping={result['clipped_samples']} samples")  
    if result["clipped_samples"]:  
        print(f"ВНИМАНИЕ: {result['clipped_samples']} отсчётов обрезано — "  
              "фактический SNR файла искажён")  
  
  
if __name__ == "__main__":  
    main() 
