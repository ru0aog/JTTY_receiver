#!/usr/bin/env python3  
# tools/mix_wav.py — сложение двух mono WAV в один (для multi-signal тестов).  
# Использование:  
#   python tools/mix_wav.py a.wav b.wav out.wav [--delay-b 1.3] [--gain-b 0.5]  
import sys  
import numpy as np  
from scipy.io import wavfile  
  
def main():  
    argv = sys.argv[1:]  
    pos = [a for a in argv if not a.startswith('--')]  
    fa, fb, fout = pos[0], pos[1], pos[2]  
    def opt(name, d):  
        for a in argv:  
            if a.startswith(name + '='):  
                return float(a.split('=', 1)[1])  
        if name in argv:  
            return float(argv[argv.index(name) + 1])  
        return d  
    delay_b = opt('--delay-b', 0.0)   # сдвиг второго сигнала, с  
    gain_b  = opt('--gain-b', 1.0)    # ослабление второго сигнала  
  
    fs1, x = wavfile.read(fa)  
    fs2, y = wavfile.read(fb)  
    assert fs1 == fs2, f"разные fs: {fs1} vs {fs2}"  
    x = x.astype(np.float64); y = y.astype(np.float64)  
    if x.ndim > 1: x = x[:, 0]  
    if y.ndim > 1: y = y[:, 0]  
  
    off = int(delay_b * fs1)  
    n = max(len(x), off + len(y))  
    mix = np.zeros(n)  
    mix[:len(x)] += x  
    mix[off:off + len(y)] += gain_b * y  
  
    peak = np.abs(mix).max()  
    if peak > 32767:  
        mix *= 32767 / peak  
        print(f"warning: клиппинг, нормировка {peak:.0f} -> 32767")  
    wavfile.write(fout, fs1, mix.astype(np.int16))  
    print(f"{fout}: {n/fs1:.1f} с, delay_b={delay_b} с, gain_b={gain_b}")  
  
main()  
