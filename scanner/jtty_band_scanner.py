# scanner/jtty_band_scanner.py — фасад над scanner/jtty_scan_proc.py.  
# Spawn-процесс: вся NumPy/Numba-нагрузка вне GIL DSP/UI.  
# Потоков внутри нет: DSP-поток сам кладёт снимки в in_q и дренит res_q.  
#   in_q  <- {'type':'scan', 't_abs': int64, 'iwave': int16}  (DSP, раз в  
#            SCAN_INTERVAL_S по монотонному счётчику сэмплов)  
#   res_q -> ('scan_result', confirmed, visible, last_hit_abs)  
#            ('error', repr_str)  
import multiprocessing as mp  
import queue  
  
import config  
from scanner.jtty_scan_proc import scan_proc_main  
  
_SCAN_CFG_KEYS = ('FS', 'SCAN_HISTORY_S', 'SCAN_INTERVAL_S',  
                  'SCAN_FMIN', 'SCAN_FMAX', 'SCAN_THR_DB',  
                  'SCAN_MAX_PEAKS', 'SCAN_MIN_HITS',  
                  'SCAN_LOST_S', 'SCAN_HITS_KEEP_S',  
                  'SCAN_DEDUP_DT', 'SCAN_DEDUP_DF')  
  
  
class JttyBandScanner:  
    """Управляет жизненным циклом процесса-сканера.  
    in_q — сюда DSP кладёт пакеты сканирования (put_nowait, Full -> дроп).  
    res_q — отсюда DSP забирает результаты (get_nowait)."""  
  
    def __init__(self):  
        ctx = mp.get_context('spawn')  
        self.in_q = ctx.Queue(  
            maxsize=getattr(config, 'SCAN_IN_Q_SIZE', 2))  
        self.res_q = ctx.Queue()  
        cfg = {k: getattr(config, k) for k in _SCAN_CFG_KEYS}  
        self._proc = ctx.Process(target=scan_proc_main,  
                                 args=(self.in_q, self.res_q, cfg),  
                                 daemon=True, name='jtty-scan-proc')  
  
    def start(self):  
        self._proc.start()  
  
    def is_alive(self):    
        return self._proc.is_alive()    
  
    def set_suppressed(self, freqs):    
        """Передать worker список занятых CW-частот (Гц).    
        Hits в ±100 Гц от них не трекаются и не подтверждаются."""    
        try:    
            self.in_q.put_nowait({'type': 'suppress',    
                                  'freqs': [float(f) for f in freqs]})    
        except Exception:    
            pass    
  
    def stop(self):    
        """Полный shutdown: poison pill -> join -> terminate -> закрытие    
        mp-очередей. Идемпотентен."""    
        try:    
            self.in_q.put_nowait(None)          # poison pill    
        except queue.Full:    
            # очередь полна — освобождаем слот, иначе процесс    
            # никогда не получит None и уйдёт в terminate    
            try:    
                self.in_q.get_nowait()    
                self.in_q.put_nowait(None)    
            except Exception:    
                pass    
        except Exception:    
            pass    
        self._proc.join(timeout=3.0)    
        if self._proc.is_alive():  
            self._proc.terminate()  
            self._proc.join(timeout=2.0)  
        for q in (self.in_q, self.res_q):  
            try:  
                q.cancel_join_thread()  
                q.close()  
            except Exception:  
                pass
            
    def join(self, timeout=None):    
        """Совместимость со старым контрактом: join уже внутри stop()."""    
        self._proc.join(timeout=timeout)