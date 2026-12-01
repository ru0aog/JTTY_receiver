#!/usr/bin/env python3  
# tools/bench_ref.py — замер скорости jtty_reference.py  
#   python tools/bench_ref.py tools/jtty_ref_snr20.wav --f0 953.125 --strict  
import sys, os, time, argparse  
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
  
import numpy as np  
from scipy.io import wavfile  
from decoders.jtty_reference import JttyReference  
  
ap = argparse.ArgumentParser()  
ap.add_argument('wav')  
ap.add_argument('--f0', type=float, default=953.125)  
ap.add_argument('--ftol', type=float, default=100.0)  
ap.add_argument('--smin', type=float, default=3.0)  
ap.add_argument('--strict', action='store_true')  
ap.add_argument('--top_k', type=int, default=8)  
ap.add_argument('--runs', type=int, default=2, help='прогонов (первый — с JIT)')  
a = ap.parse_args()  
  
fs, data = wavfile.read(a.wav)  
x = np.asarray(data, dtype=np.float64)  
if x.ndim > 1:  
    x = x.mean(axis=1)  
if np.issubdtype(data.dtype, np.integer):  
    x /= np.iinfo(data.dtype).max  
  
for run in range(1, a.runs + 1):  
    ref = JttyReference(f0=a.f0, ftol=a.ftol, smin=a.smin,  
                        input_fs=fs, strict=a.strict, top_k=a.top_k)  
    t0 = time.perf_counter()  
    n = 0  
    for i in range(0, len(x), 8192):  
        for r in ref.feed(x[i:i + 8192]):  
            n += 1  
            print(f"  t={r['sample_index']/fs:7.2f}s '{r['text']}'")  
    for r in ref.flush():  
        n += 1  
        print(f"  t={r['sample_index']/fs:7.2f}s '{r['text']}'")  
    dt = time.perf_counter() - t0  
    print(f"run {run}: {dt:.2f} с, декодов={n}, "  
          f"ускорение vs realtime: {len(x)/fs/dt:.1f}x")  
