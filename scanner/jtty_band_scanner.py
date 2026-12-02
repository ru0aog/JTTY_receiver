# scanner/jtty_band_scanner.py — фоновый поток полосового JTTY-сканера.  
# Раз в SCAN_INTERVAL_S снимает SCAN_HISTORY_S из RingBuffer, прогоняет  
# scan_chunk + confirm_periodic из tools/jtty_sync_scan.py и кладёт  
# события в out_q: ('confirmed', f_med, t_abs) и ('visible', [f...]).  
# DSP-поток не блокируется: вся тяжёлая работа — здесь.  
import threading  
import time  
import numpy as np  
from scipy.signal import resample_poly  
from fractions import Fraction  
  
import config  
from diagnostics import logger  
from tools.jtty_sync_scan import (FS_REF, FS6, DF2, N13,  
                                  ana64a, gen_syncwave,  
                                  scan_chunk, confirm_periodic)  
  
  
class JttyBandScanner(threading.Thread):  
    """ring — RingBuffer DspWorker (read-only). out_q — queue.Queue  
    событий для DSP-потока."""  
  
    def __init__(self, ring, out_q):  
        super().__init__(daemon=True, name='jtty-band-scan')  
        self._ring = ring  
        self._out_q = out_q  
        self._stop = threading.Event()  
        self._csync = gen_syncwave()  
        self._ja = max(3, int(config.SCAN_FMIN / DF2))  
        self._jb = min(4096 - 6, int(config.SCAN_FMAX / DF2))  
        self._i0_step = 12                       # 2 мс @6k, как в offline  
        self._hits = []                          # (t_abs, f, pk_db)  
  
    def stop(self):  
        self._stop.set()  
  
    def run(self):  
        hist_n = int(config.SCAN_HISTORY_S * config.FS)  
        frac = Fraction(FS_REF / config.FS).limit_denominator(1000)  
        while not self._stop.wait(config.SCAN_INTERVAL_S):  
            try:  
                end = self._ring.write_pos  
                start = max(0, end - hist_n)  
                seg = self._ring.read(start, end - start)  
                if seg is None or len(seg) < config.FS * 4:  
                    continue                    # буфер ещё не набран  
                t0_abs = start / config.FS      # шкала времени снимка  
                # float32 @16k -> int16 @12k — тот же путь, что в main()  
                x = resample_poly(seg.astype(np.float64),  
                                  frac.numerator, frac.denominator)  
                iwave = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)  
                c0 = ana64a(iwave)  
                n6 = len(iwave) // 2  
                c0[n6:] = 0.0  
                for _spk, i0, j, pk_db in scan_chunk(  
                        c0, n6, self._csync, self._ja, self._jb,  
                        self._i0_step, config.SCAN_THR_DB,  
                        max_peaks=config.SCAN_MAX_PEAKS):  
                    t = t0_abs + i0 / FS6  
                    f = j * DF2  
                    if any(abs(t - h[0]) < 1.0 and abs(f - h[1]) < 3.0  
                           for h in self._hits):  
                        continue  
                    self._hits.append((t, f, pk_db))  
                # история ограничена — старые hits не нужны confirm'у  
                cut = t0_abs + len(iwave) / FS_REF - config.SCAN_HITS_KEEP_S  
                self._hits = [h for h in self._hits if h[0] > cut]  
                confirmed = confirm_periodic(  
                    self._hits, min_hits=config.SCAN_MIN_HITS)  
                # heartbeat: все частоты с hits за последние SCAN_LOST_S  
                vis = sorted({round(h[1], 1) for h in self._hits  
                              if h[0] > t0_abs + len(iwave) / FS_REF  
                              - config.SCAN_LOST_S})  
                self._out_q.put(('visible', vis))  
                for f_med, n, t_first, pk in confirmed:  
                    self._out_q.put(('confirmed', f_med, n, pk))  
                    logger.emit("JTTY_SCAN_CONFIRMED",  
                                f=round(f_med, 2), hits=n,  
                                pk=round(pk, 1))  
            except Exception as e:  
                logger.emit("JTTY_SCAN_ERR", level="ERROR", err=repr(e))  
