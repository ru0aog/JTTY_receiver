#!/usr/bin/env python3  
# tools/mix3_snr.py — микс 3 чистых JTTY wav + общий AWGN.  
# Уровни потоков задаются SNR относительно общего шума.  
import argparse, numpy as np, wave  
  
def read_wav(path):  
    with wave.open(path, 'rb') as w:  
        fs = w.getframerate()  
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)  
    return fs, x.astype(np.float64) / 32768.0  
  
def main():  
    ap = argparse.ArgumentParser()  
    ap.add_argument('inputs', nargs=3)  
    ap.add_argument('out')  
    ap.add_argument('--snr', nargs=3, type=float, required=True,  
                    help='SNR каждого потока, дБ (напр. -5 -10 -15)')  
    ap.add_argument('--delays', nargs=3, type=float, default=[0, 1.3, 2.7])  
    ap.add_argument('--seed', type=int, default=0)  
    a = ap.parse_args()  
  
    rng = np.random.default_rng(a.seed)  
    sigs, fs = [], None  
    n_max = 0  
    for path, dly in zip(a.inputs, a.delays):  
        f, x = read_wav(path)  
        fs = f  
        off = int(dly * fs)  
        sigs.append((off, x))  
        n_max = max(n_max, off + len(x))  
  
    # единый шумовой пол: sigma=1, амплитуды потоков по SNR  
    noise = rng.standard_normal(n_max)  
    mix = noise.copy()  
    for (off, x), snr in zip(sigs, a.snr):  
        sig_rms = np.sqrt(np.mean(x ** 2))  
        gain = (10 ** (snr / 20)) / sig_rms   # сигнал к уровню SNR над шумом=1  
        mix[off:off + len(x)] += x * gain  
  
    mix *= 32767 * 0.5 / np.max(np.abs(mix))  # нормировка с запасом  
    with wave.open(a.out, 'wb') as w:  
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs)  
        w.writeframes(mix.astype(np.int16).tobytes())  
    print(f'{a.out}: {n_max/fs:.1f} с, snr={a.snr}')  
  
if __name__ == '__main__':  
    main()  