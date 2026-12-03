# scanner/cw_band_scanner.py — фасад над scanner/cw_scan_proc.py.  
# Spawn-процесс: вся NumPy-нагрузка вне GIL DSP/UI.  
# Потоков внутри нет: DSP-поток сам кладёт блоки в in_q и дренит res_q.  
#  
# Контракт жизненного цикла:  
#   start() — однократно; повторный вызов без stop() -> RuntimeError.  
#   stop()  — идемпотентен; безопасен до start() и при повторном вызове.  
#   После stop() объект не переиспользуется — создавайте новый.  
#  
#   in_q  <- {'type':'block', 't_abs': int64, 'iwave': int16}  
#   res_q -> ('scan_result', confirmed, visible, last_hit_abs)  
#            ('metric', {...})  
#            ('error', repr_str)  
import multiprocessing as mp    
import queue    
    
import config    
from scanner.cw_scan_proc import cw_scan_proc_main    
    
_CTX = mp.get_context('spawn')    
  
_SCAN_CFG_KEYS = ('FS', 'CW_SCAN_HISTORY_S', 'CW_SCAN_INTERVAL_S',    
                  'CW_SCAN_WIN_S', 'CW_SCAN_FMIN', 'CW_SCAN_FMAX',    
                  'CW_SCAN_THR_DB', 'CW_SCAN_MIN_HITS',    
                  'CW_SCAN_DEDUP_DF', 'CW_SCAN_DEDUP_DT',    
                  'CW_SCAN_MAX_CANDIDATES', 'CW_SCAN_MAX_BW_HZ',    
                  'CW_SCAN_MIN_ON_OFF_DB', 'CW_SCAN_DIAG_FSK',    
                  'CW_SCAN_LOST_S', 'CW_SCAN_HITS_KEEP_S',    
                  'CW_SCAN_RING_S', 'CW_SCAN_GAP_S',    
                  'CW_SCAN_LIB_CFG', 'CW_SCAN_STFT_NFFT',        
                  'CW_SCAN_STFT_HOP', 'CW_SCAN_MAX_STATES',    
                  'CW_SCAN_NFFT', 'CW_SCAN_HOP')      

def _validate_cfg(cfg):    
    """Проверка параметров до spawn — понятная ошибка в DSP-процессе,    
    а не невнятный traceback внутри worker."""    
    fs = cfg.get('FS', 16000)    
    if fs <= 0:    
        raise ValueError(f'CW scan: FS must be > 0, got {fs}')    
    fmin = cfg.get('CW_SCAN_FMIN', 300)    
    fmax = cfg.get('CW_SCAN_FMAX', 3000)    
    if not (0 <= fmin < fmax <= fs / 2):    
        raise ValueError(    
            f'CW scan: need 0 <= FMIN({fmin}) < FMAX({fmax}) <= FS/2({fs/2})')    
    win_s = cfg.get('CW_SCAN_WIN_S', 8.0)    
    interval_s = cfg.get('CW_SCAN_INTERVAL_S', 2.0)    
    if win_s <= 0 or interval_s <= 0:    
        raise ValueError(    
            f'CW scan: WIN_S({win_s}) and INTERVAL_S({interval_s}) must be > 0')    
    if cfg.get('CW_SCAN_MIN_HITS', 2) < 1:      
        raise ValueError('CW scan: MIN_HITS must be >= 1')        
    if cfg.get('CW_SCAN_MAX_STATES', 64) < 1:    
        raise ValueError('CW scan: MAX_STATES must be >= 1')    
    if cfg.get('CW_SCAN_DEDUP_DF', 5.0) <= 0:    
        raise ValueError('CW scan: DEDUP_DF must be > 0')    

class CwBandScanner:  
    """Управление жизненным циклом CW scan-процесса."""  
  
    def __init__(self):    
        self.in_q = _CTX.Queue(maxsize=64)    
        self.res_q = _CTX.Queue(maxsize=16)    
        self._proc = None    
        self._started = False    
        self._stopped = False    
  
    def start(self):    
        """Запуск процесса. Однократно; повтор -> RuntimeError.    
        Вызов после stop() запрещён — объект не переиспользуется."""    
        if self._started or self._stopped:      
            raise RuntimeError('CwBandScanner already started/stopped')      
        cfg = {k: getattr(config, k) for k in _SCAN_CFG_KEYS    
               if hasattr(config, k)}    
        _validate_cfg(cfg)    
        self._proc = _CTX.Process(target=cw_scan_proc_main,    
                                  args=(self.in_q, self.res_q, cfg),    
                                  daemon=True, name='cw_scan')    
        self._proc.start()  
        self._started = True  
  
    def stop(self):  
        """Poison pill + join + terminate. Безопасен при заполненной  
        in_q (освобождает слот под pill) и при повторном вызове.  
        Идемпотентен."""  
        if self._stopped:  
            return  
        self._stopped = True  
        if self._proc is None:  
            return  
        try:  
            self.in_q.put_nowait(None)          # poison pill  
        except queue.Full:    
            for _ in range(4):                # несколько попыток    
                try:    
                    self.in_q.get_nowait()    # освободить слот    
                except Exception:    
                    pass    
                try:    
                    self.in_q.put_nowait(None)    
                    break    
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
        if self._proc is not None:    
            self._proc.join(timeout=timeout)    
  
    def is_alive(self):    
        """True, если worker-процесс запущен и жив.    
        False до start(), после завершения и после stop()."""    
        return self._proc is not None and self._proc.is_alive()  
