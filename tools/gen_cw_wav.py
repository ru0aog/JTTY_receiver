#!/usr/bin/env python3  
# tools/gen_cw_wav.py — генератор CW WAV.  
# Тайминги: dit=1.2/WPM с, dah=3 dit, межэлемент 1, межсимвол 3, межслово 7.  
# Фронты — raised-cosine 5 мс (без щелчков).  
import argparse, wave  
import numpy as np  
  
FS = 16000  
MORSE = {  
    'A':'.-','B':'-...','C':'-.-.','D':'-..','E':'.','F':'..-.','G':'--.',  
    'H':'....','I':'..','J':'.---','K':'-.-','L':'.-..','M':'--','N':'-.',  
    'O':'---','P':'.--.','Q':'--.-','R':'.-.','S':'...','T':'-','U':'..-',  
    'V':'...-','W':'.--','X':'-..-','Y':'-.--','Z':'--..',  
    '0':'-----','1':'.----','2':'..---','3':'...--','4':'....-','5':'.....',  
    '6':'-....','7':'--...','8':'---..','9':'----.',  
    '.':'.-.-.-',',':'--..--','?':'..--..','/':'-..-.','=':'-...-',  
}  
  
  
def key_envelope(text, wpm):  
    """Текст -> огибающая ключа 0/1 с raised-cosine фронтами 5 мс."""  
    dit = 1.2 / wpm  
    env, cur = [], 0.0  
    def put(level, dur):  
        n = int(FS * dur)  
        env.extend([level] * n)  
    for word in text.upper().split(' '):  
        for ch in word:  
            code = MORSE.get(ch)  
            if not code:  
                continue  
            for el in code:  
                put(1.0, dit * (3 if el == '-' else 1))  
                put(0.0, dit)                    # межэлементная пауза  
            put(0.0, dit * 2)                    # до 3 dit межсимвольной  
        put(0.0, dit * 4)                        # до 7 dit межсловной  
    e = np.array(env, dtype=np.float32)  
    # raised-cosine фронты 5 мс  
    r = int(FS * 0.005)  
    k = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 2 * r + 1))  
    return np.convolve(e, k / k.sum(), mode='same')  
  
  
def synth(text, freq, wpm, lead_s=0.5):  
    env = key_envelope(text, wpm)  
    n = int(FS * lead_s) + len(env) + int(FS * lead_s)  
    sig = np.zeros(n, dtype=np.float32)  
    t = np.arange(len(env)) / FS  
    sig[int(FS*lead_s):int(FS*lead_s)+len(env)] = env * np.sin(2*np.pi*freq*t)  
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
    ap.add_argument('--text', default='VVV = DE RU0AOG/B = TESTING BEACON K')  
    ap.add_argument('--freq', type=float, default=800.0)  
    ap.add_argument('--wpm', type=float, default=20.0)  
    ap.add_argument('--snr', type=float, default=20.0)  
    ap.add_argument('--seed', type=int, default=0)  
    ap.add_argument('--out', default='cw_test.wav')  
    a = ap.parse_args()  
    sig = add_noise(synth(a.text, a.freq, a.wpm), a.snr, a.seed)  
    write_wav(a.out, sig)  
    print(f"{a.out}: {len(sig)/FS:.1f} с, {a.freq} Гц, {a.wpm} WPM, "  
          f"SNR={a.snr} дБ")  
  
  
if __name__ == '__main__':  
    main()
