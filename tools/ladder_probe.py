# tools/ladder_probe.py — до какого ранга доходит лестница list-WAVA  
import sys, time  
import numpy as np  
from scipy.io import wavfile  
sys.path.insert(0, 'decoders')  
import jtty_reference as jr  
from jtty_reference import JttyReference  
  
FRAME_STARTS = (0.5, 2.99, 5.48)    # старты кадров gen_jtty_wav (lead 0.5 с)  
RUNG_NAME = {1: 'L=1', 2: 'L=2', 3: 'L=4', 4: 'half/none'}  
  
def probe(path, f0=953.125):  
    fs, d = wavfile.read(path)  
    x = d.astype(np.float32) / 32767.0  
    ref = JttyReference(input_fs=fs, f0=f0, strict=True)  
    print(f'=== {path}')  
    for t0 in FRAME_STARTS:  
        a = max(0, int((t0 - 0.2) * fs))  
        seg = x[a:a + 4 * fs]  
        if len(seg) < 4 * fs:  
            seg = np.pad(seg, (0, 4 * fs - len(seg)))  
        r = ref.decode_chunk(ref._to_ref(seg), f0=f0)  
        zsym, zhalf = r.get('zsym'), r.get('zhalf')  
        if zsym is None:  
            print(f'  t={t0:5.2f}  zsym нет (sync не найден) '  
                  f'nsync={r["nsync"]} snr={r["snr"]:.1f}')  
            continue  
        t = time.time()  
        payload, ok, res = jr.jtty_tbcc_decode(zsym, zhalf)  
        dt = time.time() - t  
        rung = res['evaluated_rung_count']  
        print(f'  t={t0:5.2f} gate={"pass" if r["success"] else "FAIL"} '  
              f'nsync={r["nsync"]:2d} snr={r["snr"]:5.1f} | '  
              f'ladder ok={ok} rung={rung}({RUNG_NAME.get(rung)}) '  
              f'half={res["used_half_symbol_observation"]} '  
              f'hyp_rank={res["accepted_hypothesis_rank"]} '  
              f'cands={res["exported_candidate_count"]}/'  
              f'{res["circular_candidate_count"]} '  
              f'metric={res["accepted_metric"]:.3g} '  
              f'text={r["text"]!r} [{dt:.1f}s]')  
  
if __name__ == '__main__':  
    for p in sys.argv[1:]:  
        probe(p)
