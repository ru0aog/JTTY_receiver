# scanner/cw_band_scanner.py — фасад над scanner/cw_scan_proc.py.  
# Spawn-процесс: вся NumPy-нагрузка вне GIL DSP/UI.  
# Потоков внутри нет: DSP-поток сам кладёт блоки в in_q и дренит res_q.  
#   in_q  <- {'type':'block', 't_abs': int64, 'iwave': int16}  
#   res_q -> ('scan_result', confirmed, visible, last_hit_abs)  
#            ('metric', {...})  
#            ('error', repr_str)  
import multiprocessing as mp  
import queue  
  
import config  
from scanner.cw_scan_proc import scan_proc_main  
  
_SCAN_CFG_KEYS = ('FS', 'CW_SCAN_HISTORY_S', 'CW_SCAN_INTERVAL_S',  
                  'CW_SCAN_WIN_S', 'CW_SCAN_FMIN', 'CW_SCAN_FMAX',  
                  'CW_SCAN_THR_DB', 'CW_SCAN_MIN_HITS',  
                  'CW_SCAN_LOST_S', 'CW_SCAN_HITS_KEEP_S',  
                  'CW_SCAN_DEDUP_DF', 'CW_SCAN_HIT_GAP_S')  
  
  
class CwBandScanner:  
    """Управляет жизненным циклом процесса CW-сканера.  
    in_q — сюда DSP кладёт аудиоблоки (put_nowait, Full -> дроп).  
    res_q — отсюда DSP забирает результаты (get_nowait)."""  
  
    def __init__(self):  
        ctx = mp.get_context('spawn')  
        self.in_q = ctx.Queue(  
            maxsize=getattr(config, 'CW_SCAN_IN_Q_SIZE', 4))  
        self.res_q = ctx.Queue()  
        cfg = {k: getattr(config, k) for k in _SCAN_CFG_KEYS  
               if hasattr(config, k)}  
        cfg['CW_SCAN_NFFT'] = getattr(config, 'CW_SCAN_NFFT', 4096)  
        cfg['CW_SCAN_DIAG_FSK'] = getattr(  
            config, 'CW_SCAN_DIAG_FSK', False)  
        self._proc = ctx.Process(target=scan_proc_main,  
                                 args=(self.in_q, self.res_q, cfg),  
                                 daemon=True, name='cw-scan-proc')  
  
    def start(self):  
        self._proc.start()  
  
    def is_alive(self):  
        return self._proc.is_alive()  
  
    def stop(self):  
        """Полный shutdown: poison pill -> join -> terminate -> закрытие  
        mp-очередей. Идемпотентен."""  
        try:  
            self.in_q.put_nowait(None)          # poison pill  
        except queue.Full:  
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
        self._proc.join(timeout=timeout) 
