#!/usr/bin/env python3  
# tools/gen_rtty_wav.py — генератор RTTY WAV (45.45/170, ITA-2 + МТК-2).  
# Кодирование: start(space) + 5 бит LSB-first + stop 1.5 бита (mark).  
# МТК-2 (--rus): blank(0x00) перед русским текстом, LTRS перед латиницей.  
import argparse, wave  
import numpy as np  
  
FS = 16000  
LTRS, FIGS, BLANK = 0x1F, 0x1B, 0x00  
  
# обратные таблицы к decoders/baudot.py  
_LTRS = {'A':3,'B':25,'C':14,'D':9,'E':1,'F':13,'G':26,'H':20,'I':6,'J':11,  
         'K':15,'L':18,'M':28,'N':12,'O':24,'P':22,'Q':23,'R':10,'S':5,  
         'T':16,'U':7,'V':30,'W':19,'X':29,'Y':21,'Z':17,' ':4,'\n':2,'\r':8}  
_FIGS = {'0':22,'1':23,'2':19,'3':1,'4':10,'5':16,'6':21,'7':7,'8':6,'9':24,  
         '-':3,"'":5,'(':15,')':18,',':12,'!':13,':':14,'.':28,'/':29,'?':25,  
         '+':17,'=':30,' ':4,'\n':2,'\r':8}  
_RUS  = {'А':3,'Б':25,'В':19,'Г':26,'Д':9,'Е':1,'Ж':11,'З':17,'И':6,'Й':10,  
         'К':15,'Л':18,'М':28,'Н':12,'О':24,'П':22,'Р':10,'С':5,'Т':16,  
         'У':7,'Ф':13,'Х':20,'Ц':14,'Ш':30,'Ы':21,'Ь':29,'Я':23,' ':4,  
         '\n':2,'\r':8}  
  
  
def encode(text, rus=False):  
    """Текст -> список 5-битных кодов с shift-кодами."""  
    codes, shift = [], 'LTRS'  
    for ch in text.upper():  
        if rus and ch in _RUS and ch not in _LTRS:  
            if shift != 'RUS':  
                codes.append(BLANK); shift = 'RUS'  
            codes.append(_RUS[ch]); continue  
        if ch in _LTRS:  
            if shift != 'LTRS':  
                codes.append(LTRS); shift = 'LTRS'  
            codes.append(_LTRS[ch]); continue  
        if ch in _FIGS:  
            if shift != 'FIGS':  
                codes.append(FIGS); shift = 'FIGS'  
            codes.append(_FIGS[ch]); continue  
        codes.append(_LTRS[' '])  
    return codes  
  
  
def synth(codes, mark, space, baud=45.45, lead_s=0.5, tail_s=0.5):  
    """Коды -> float32 FSK с непрерывной фазой. mark=1, space=0."""  
    bit_samp = FS / baud  
    bits = []  
    for c in codes:  
        bits.append(0)                              # start = space  
        bits += [(c >> i) & 1 for i in range(5)]    # LSB first  
        bits += [1, 1]                              # stop ~1.5 бита (2 для простоты)  
    n = int(FS * lead_s) + int(len(bits) * bit_samp) + int(FS * tail_s)  
    sig = np.zeros(n, dtype=np.float32)  
    phase, pos = 0.0, int(FS * lead_s)  
    for b in bits:  
        f = mark if b else space  
        ns = int(round(bit_samp))  
        for i in range(ns):  
            phase += 2 * np.pi * f / FS  
            sig[pos + i] = np.sin(phase)  
        pos += ns  
    return sig  
  
  
def add_noise(sig, snr_db, seed=0):  
    rng = np.random.default_rng(seed)  
    noise = rng.standard_normal(len(sig)).astype(np.float32)  
    ps = np.mean(sig ** 2) or 1.0  
    return sig + noise * np.sqrt(ps / np.mean(noise ** 2) * 10 ** (-snr_db / 10))  
  
  
def write_wav(path, x):  
    with wave.open(path, 'wb') as w:  
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS)  
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())  
  
  
def main():  
    ap = argparse.ArgumentParser()  
    ap.add_argument('--text', default='RU0AOG/B RU0AOG/B TESTING BEACON')  
    ap.add_argument('--mark', type=float, default=1090.0)  
    ap.add_argument('--space', type=float, default=906.0)  
    ap.add_argument('--baud', type=float, default=45.45)  
    ap.add_argument('--snr', type=float, default=20.0)  
    ap.add_argument('--rus', action='store_true', help='МТК-2: blank->RUS')  
    ap.add_argument('--reverse', action='store_true',  
                    help='переставить mark/space (LSB)')  
    ap.add_argument('--seed', type=int, default=0)  
    ap.add_argument('--out', default='rtty_test.wav')  
    a = ap.parse_args()  
  
    mark, space = (a.space, a.mark) if a.reverse else (a.mark, a.space)  
    sig = synth(encode(a.text, a.rus), mark, space, a.baud)  
    write_wav(a.out, add_noise(sig, a.snr, a.seed))  
    print(f"{a.out}: {len(sig)/FS:.1f} с, mark={mark}, space={space}, "  
          f"SNR={a.snr} дБ, rus={a.rus}")  
  
  
if __name__ == '__main__':  
    main()  
