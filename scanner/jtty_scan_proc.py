# scanner/jtty_scan_proc.py — worker-процесс полосового JTTY-сканера.  
# Запускается через multiprocessing (spawn на Windows): вся NumPy/Numba-  
# нагрузка в отдельном адресном пространстве, GIL с DSP/UI не делится.  
# IPC-контракт:  
#   in_q  <- (seg_float32, t0_abs)  снимок аудио + абс. время начала, сек  
#          None                     poison pill — завершение  
#   out_q -> ('scan_result', confirmed, visible, last_hit_abs)  
#          ('error', repr_str)  
# Один пакет scan_result на один скан — порядок событий детерминирован.  
import numpy as np  
from scipy.signal import resample_poly  
from fractions import Fraction  
  
from scanner.jtty_scan_lib import (FS_REF, FS6, DF2,  
                                  ana64a, gen_syncwave,  
                                  scan_chunk, confirm_periodic,  
                                  _HAVE_NUMBA)  
  
  
def _warmup(csync, ja, jb, i0_step, thr_db, max_peaks):  
    """Прогрев Numba в дочернем процессе: JIT-компиляция не должна  
    попадать в первый реальный скан. cache=True отработает с диска."""  
    if not _HAVE_NUMBA:  
        return  
    try:  
        c0 = np.zeros(8192, dtype=np.complex64)  
        scan_chunk(c0, 4096, csync, ja, jb, i0_step, thr_db,  
                   max_peaks=max_peaks)  
    except Exception:  
        pass  
  
  
def scan_proc_main(in_q, out_q, cfg):  
    """Точка входа дочернего процесса. cfg — plain dict (spawn-safe)."""  
    csync = gen_syncwave()  
    ja = max(3, int(cfg['SCAN_FMIN'] / DF2))  
    jb = min(4096 - 6, int(cfg['SCAN_FMAX'] / DF2))  
    i0_step = 12                              # 2 мс @6k, как в offline  
    thr_db = cfg['SCAN_THR_DB']  
    max_peaks = cfg['SCAN_MAX_PEAKS']  
    min_hits = cfg['SCAN_MIN_HITS']  
    lost_s = cfg['SCAN_LOST_S']  
    keep_s = cfg['SCAN_HITS_KEEP_S']  
    fs = cfg['FS']  
    frac = Fraction(FS_REF / fs).limit_denominator(1000)  
  
    _warmup(csync, ja, jb, i0_step, thr_db, max_peaks)  
  
    hits = []                                 # (t_abs, f, pk_db)  
    while True:  
        item = in_q.get()                     # блокирующе — CPU не жрём  
        if item is None:                      # poison pill  
            return  
        seg, t0_abs = item  
        try:  
            # float32 @fs -> int16 @12k — тот же путь, что в offline main()  
            x = resample_poly(seg.astype(np.float64),  
                              frac.numerator, frac.denominator)  
            iwave = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)  
            c0 = ana64a(iwave)  
            n6 = len(iwave) // 2  
            c0[n6:] = 0.0  
            seg_end = t0_abs + len(iwave) / FS_REF  
  
            for _spk, i0, j, pk_db in scan_chunk(  
                    c0, n6, csync, ja, jb, i0_step, thr_db,  
                    max_peaks=max_peaks):  
                t = t0_abs + i0 / FS6         # абс. шкала — монотонная  
                f = j * DF2  
                # дедуп перекрывающихся окон: (f, t_abs) с допусками  
                if any(abs(t - h[0]) < 1.0 and abs(f - h[1]) < 3.0  
                       for h in hits):  
                    continue  
                hits.append((t, f, pk_db))  
  
            cut = seg_end - keep_s  
            hits = [h for h in hits if h[0] > cut]  
  
            confirmed = confirm_periodic(hits, min_hits=min_hits)  
            # heartbeat: частоты с hits за последние SCAN_LOST_S  
            vis = sorted({round(h[1], 1) for h in hits  
                          if h[0] > seg_end - lost_s})  
            last_hit_abs = max((h[0] for h in hits), default=0.0)  
            out_q.put(('scan_result',  
                       [(f, n, t0, pk) for f, n, t0, pk in confirmed],  
                       vis, last_hit_abs))  
        except Exception as e:  
            out_q.put(('error', repr(e)))  

