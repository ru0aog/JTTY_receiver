#!/usr/bin/env python3  
# tools/gen_multisignal_wav.py — смешанный WAV: несколько сигналов + шум.  
# Сценарии (--scenario):  
#   all      — CW + RTTY + JTTY одновременно на разных частотах  
#   two_jtty — два JTTY-сигнала  
#   cw_jtty  — два CW (600/1200 Гц) + два JTTY (953/1800 Гц)  
#   noise    — только шум (false-positive тест)  
import argparse, wave, os, sys  
import numpy as np  
  
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  
import gen_jtty_wav as gj  
import gen_rtty_wav as gr  
import gen_cw_wav as gc  
  
FS = 16000  
  
  
def place(sig, total_n):  
    """Вписать сигнал в буфер длины total_n (обрезать/дополнить нулями)."""  
    out = np.zeros(total_n, dtype=np.float32)  
    out[:min(len(sig), total_n)] = sig[:total_n]  
    return out  
  
  
def main():  
    ap = argparse.ArgumentParser()  
    ap.add_argument('--scenario', default='all',  
                    choices=['all', 'two_jtty', 'cw_jtty', 'noise'])  
    ap.add_argument('--dur', type=float, default=30.0, help='длительность, с')  
    ap.add_argument('--snr', type=float, default=15.0,  
                    help='SNR каждого сигнала к общему шуму, дБ')  
    ap.add_argument('--seed', type=int, default=0)  
    ap.add_argument('--out', default='multi_test.wav')  
    a = ap.parse_args()  
  
    n = int(FS * a.dur)  
    rng = np.random.default_rng(a.seed)  
    noise = rng.standard_normal(n).astype(np.float32)  
    noise *= np.sqrt(10 ** (-a.snr / 10) / np.mean(noise ** 2))  # сигнал RMS=1  
  
    mix = noise.copy()  
    if a.scenario == 'all':  
        mix += place(gj.synth(gj.message_frames('RU0AOG/B TEST'), 953.125), n)  
        mix += place(gr.synth(gr.encode('RU0AOG/B TESTING'), 2100, 1930), n)  
        mix += place(gc.synth('VVV DE RU0AOG K', 600, 20), n)  
    elif a.scenario == 'two_jtty':  
        mix += place(gj.synth(gj.message_frames('RU0AOG/B TEST'), 953.125), n)  
        mix += place(gj.synth(gj.message_frames('CQ CQ DE TEST'), 1500.0), n)  
    elif a.scenario == 'cw_jtty':  
        # два CW (разные частоты и скорости) + два JTTY;  
        # tile — сигналы повторяются на всю длительность файла  
        reps = max(1, int(a.dur / 15) + 1)   # ~15 с на одну CW-фразу  
        mix += place(np.tile(gc.synth('CQ CQ DE RU0AOG K', 600, 20), reps), n)  
        mix += place(np.tile(gc.synth('CQ CQ DE UA1AAA K', 1200, 15), reps), n)  
        mix += place(np.tile(gj.synth(gj.message_frames('RU0AOG/B TEST'), 953.125), reps), n)  
        mix += place(np.tile(gj.synth(gj.message_frames('CQ CQ DE TEST'), 1800.0), reps), n)  
    # noise — только шум  
  
    peak = np.max(np.abs(mix)) or 1.0  
    mix *= 0.9 / peak  
    with wave.open(a.out, 'wb') as w:  
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS)  
        w.writeframes((mix * 32767).astype(np.int16).tobytes())  
    print(f"{a.out}: {a.dur} с, scenario={a.scenario}, SNR={a.snr} дБ")  
  
  
if __name__ == '__main__':  
    main()
