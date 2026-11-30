#!/usr/bin/env python3  
# tools/gen_jtty_wav.py — генератор JTTY WAV для офлайн-стенда.  
# Кодек — зеркало RP2040_audio_dsp src/modes/jtty_tx.cpp:  
#   TEXT5-атомы -> payload34 -> CRC-12(0x80F) -> TBCC K=10 (0o1167/0o1545)  
#   -> GRAY4 -> 13 sync + 46 data тонов -> CPFSK (непрерывная фаза).  
import argparse, wave  
import numpy as np  
  
FS        = 16000  
TONE_STEP = 31.25  
SYM_SAMP  = 512                    # 32 мс при 16 кГц  
N_SYNC    = 13  
IS13      = [0,2,2,3,0,0,3,2,1,3,1,2,0]  
G0, G1    = 0o1167, 0o1545  
CRC_POLY  = 0x80F  
GRAY4     = [0, 1, 3, 2]  
ALPHABET  = ("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"  
             " +-./?!\"#$%,&*()_'=[]{}<>|:;")  
TAIL_S    = 0.1                    # хвост f0 после кадра, с  
  
  
def _parity(x):  
    return bin(x & 0x3FF).count('1') & 1  
  
  
def crc12(info34):  
    reg = 0  
    for b in info34:  
        fb = ((reg >> 11) ^ b) & 1  
        reg = ((reg << 1) & 0xFFF) ^ (CRC_POLY if fb else 0)  
    return reg  
  
  
def text5_payload(text, eom):  
    """5 символов -> payload34 (jtty_tx.cpp:351-365)."""  
    top30 = 0  
    for i in range(5):  
        c = text[i] if i < len(text) else ' '  
        ix = ALPHABET.find(c)  
        if ix < 0:  
            raise ValueError(f"символ вне алфавита JTTY: {c!r}")  
        top30 = 64 * top30 + ix  
    n32 = 4 * top30 + 3  
    return (n32 << 2) | (1 if eom else 0)  
  
  
def build_frame(payload34):  
    """payload34 -> itone[59] (jtty_tx.cpp:483-505)."""  
    info = [(payload34 >> (33 - i)) & 1 for i in range(34)]  
    crc = crc12(info)  
    info += [(crc >> (11 - i)) & 1 for i in range(12)]  
  
    reg10 = 0  
    for t in range(9):                       # tail-biting: последние 9 бит  
        reg10 = (reg10 << 1) | info[46 - 9 + t]  
  
    itone = list(IS13)  
    for i in range(46):  
        reg10 = ((reg10 << 1) | info[i]) & 0x3FF  
        b0 = _parity(reg10 & G0)  
        b1 = _parity(reg10 & G1)  
        itone.append(GRAY4[(b0 << 1) | b1])  
    return itone  
  
  
def message_frames(text):  
    """Текст -> список кадров (TEXT5-атомы по 5 символов, eom на последнем)."""  
    text = text.upper()  
    atoms = [text[i:i+5] for i in range(0, len(text), 5)] or ['']  
    return [build_frame(text5_payload(a, eom=(i == len(atoms) - 1)))  
            for i, a in enumerate(atoms)]  
  
  
def synth(frames, f0, offset=0.0, drift=0.0, gap_s=0.5, lead_s=0.5):    
    """itone-кадры -> float32 CPFSK.    
    offset — постоянное смещение частоты, Гц;    
    drift  — линейный дрейф частоты, Гц/с."""    
    lead = np.zeros(int(FS * lead_s), dtype=np.float32)    
    gap  = np.zeros(int(FS * gap_s),  dtype=np.float32)    
    tail = int(FS * TAIL_S)    
    parts, phase, t = [lead], 0.0, 0.0    
    for fr in frames:    
        seg = np.empty(len(fr) * SYM_SAMP + tail, dtype=np.float32)    
        for i in range(len(seg)):    
            f = f0 + offset + drift * t    
            if i < len(fr) * SYM_SAMP:    
                f += fr[i // SYM_SAMP] * TONE_STEP    
            phase += 2 * np.pi * f / FS    
            seg[i] = np.sin(phase)    
            t += 1.0 / FS    
        parts += [seg, gap]    
    return np.concatenate(parts)    
  
  
def add_noise(sig, snr_db, seed=0):  
    rng = np.random.default_rng(seed)  
    noise = rng.standard_normal(len(sig)).astype(np.float32)  
    ps = np.mean(sig ** 2) or 1.0  
    pn = np.mean(noise ** 2)  
    return sig + noise * np.sqrt(ps / pn * 10 ** (-snr_db / 10))  
  
  
def write_wav(path, x):  
    x = np.clip(x, -1.0, 1.0)  
    pcm = (x * 32767).astype(np.int16)  
    with wave.open(path, 'wb') as w:  
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS)  
        w.writeframes(pcm.tobytes())  
  
  
def main():  
    ap = argparse.ArgumentParser()  
    ap.add_argument('--text', default='RU0AOG/B RU0AOG/B TESTING BEACON')  
    ap.add_argument('--f0', type=float, default=953.125)  
    ap.add_argument('--snr', type=float, default=20.0, help='SNR дБ (AWGN)')  
    ap.add_argument('--offset', type=float, default=0.0,    
                    help='постоянное смещение частоты, Гц')    
    ap.add_argument('--df', type=float, default=0.0,    
                    help='линейный дрейф частоты, Гц/с')    
    ap.add_argument('--repeat', type=int, default=1)    
    ap.add_argument('--gap', type=float, default=0.5, help='пауза между посылками, с')    
    ap.add_argument('--no-signal', action='store_true',    
                    help='только шум, без JTTY-сигнала (для теста ложных sync)')    
    ap.add_argument('--dur', type=float, default=0.0,    
                    help='длительность noise-only файла, с (0 = как у сигнала)')    
    ap.add_argument('--seed', type=int, default=0)    
    ap.add_argument('--out', default='jtty_test.wav')    
    a = ap.parse_args()    
    
    if a.no_signal:    
        # чистый AWGN без сигнала — для проверки ложных sync-детекций.    
        # Длительность: --dur или дефолт 18 с (как у стандартного файла).    
        dur = a.dur if a.dur > 0 else 18.0    
        rng = np.random.default_rng(a.seed)    
        sig = (rng.standard_normal(int(FS * dur)) * 0.1).astype(np.float32)    
        write_wav(a.out, sig)    
        print(f"{a.out}: {dur:.1f} с, noise-only (без сигнала), seed={a.seed}")    
        return    
    
    frames = message_frames(a.text) * a.repeat    
    sig = synth(frames, a.f0, offset=a.offset, drift=a.df, gap_s=a.gap)      
    sig = add_noise(sig, a.snr, a.seed)    
    write_wav(a.out, sig)    
    print(f"{a.out}: {len(sig)/FS:.1f} с, {len(frames)} кадров, "      
          f"f0={a.f0} Гц, offset={a.offset} Гц, drift={a.df} Гц/с, "      
          f"SNR={a.snr} дБ")      
  
  
if __name__ == '__main__':  
    main()  
