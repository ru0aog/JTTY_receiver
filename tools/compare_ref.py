#!/usr/bin/env python3  
# tools/compare_ref.py — сверка JttyDecoder и jtty_reference на одних WAV.  
# Использование:  
#   python tools/compare_ref.py tools/jtty_ref_snr*.wav --f0=953.125  
#   python tools/compare_ref.py tools/jtty_ref_snr-22.wav --strict --topk=3  
import sys, os, glob, time  
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  
sys.path.insert(0, ROOT)  
sys.path.insert(0, os.path.join(ROOT, 'decoders'))  
sys.path.insert(0, os.path.join(ROOT, 'tools'))  
  
import numpy as np  
from scipy.io import wavfile  
from jtty_reference import JttyReference  
from run_offline import run as run_port  
from diagnostics import logger  
  
EXPECTED_FRAMES = 3   # gen_jtty_wav: "RU0AOG/B TEST" -> 3 кадра  
  
  
def run_ref(path, f0, strict, top_k):  
    fs, d = wavfile.read(path)  
    if d.ndim > 1:  
        d = d[:, 0]  
    x = d.astype(np.float32)  
    if d.dtype == np.int16:  
        x /= 32767.0  
    ref = JttyReference(f0=f0, input_fs=fs, strict=strict, top_k=top_k)  
    res = []  
    for i in range(0, len(x), 8192):  
        res.extend(ref.feed(x[i:i + 8192]))  
    res.extend(ref.flush())  
    return [(round(r['sample_index'] / fs, 2), r['text'], r['nsync'],  
             round(float(r['snr']), 1)) for r in res]  
  
  
def snr_of(path):  
    b = os.path.basename(path)  
    try:  
        return float(b.split('snr')[1].rsplit('.', 1)[0])  
    except (IndexError, ValueError):  
        return float('nan')  
  
  
def main():  
    args = sys.argv[1:]  
    f0 = 953.125  
    strict = '--strict' in args  
    top_k = 3  
    files = []  
    for a in args:  
        if a.startswith('--f0='):  
            f0 = float(a.split('=', 1)[1])  
        elif a.startswith('--topk='):  
            top_k = int(a.split('=', 1)[1])  
        elif not a.startswith('--'):  
            files.extend(glob.glob(a))       # PowerShell не раскрывает *  
    files = sorted(set(files), key=snr_of, reverse=True)  
  
    rows = []  
    for p in files:  
        t0 = time.time()  
        port = run_port(p, 'jtty', f0=f0)  
        tp = time.time() - t0  
        t0 = time.time()  
        ref = run_ref(p, f0, strict, top_k)  
        tr = time.time() - t0  
        rows.append((p, port, tp, ref, tr))  
  
        print(f'=== {os.path.basename(p)}')  
        print(f'  port: frames={port.get("frames_decoded")} '  
              f'crc_fail={port.get("crc_fail")} sync={port.get("sync_hits")} '  
              f'text={port["text"]!r} [{tp:.1f}s]')  
        print(f'  ref : frames={len(ref)} '  
              f'text={"".join(t for _, t, _, _ in ref)!r} [{tr:.1f}s]')  
        for t, txt, ns, sn in ref:  
            print(f'        t={t:5.2f} nsync={ns:2d} snr={sn:5.1f} {txt!r}')  
  
    print('\n  SNR  | port | ref  | Δ')  
    print('-------+------+------+----')  
    for p, port, _, ref, _ in rows:  
        fp = port.get('frames_decoded') or 0  
        fr = len(ref)  
        print(f'{snr_of(p):6.1f} | {fp}/{EXPECTED_FRAMES}  | '  
              f'{fr}/{EXPECTED_FRAMES}  | {fr - fp:+d}')  
    logger.stop()  
  
  
if __name__ == '__main__':  
    main()
