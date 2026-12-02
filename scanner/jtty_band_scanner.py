# scanner/jtty_band_scanner.py — обёртка над scanner/jtty_scan_proc.py.  
# Тот же контракт, что у потоковой версии: start/stop/join, out_q с  
# событиями ('confirmed', f_med, n, pk) и ('visible', [f...]).  
# Внутри: spawn-процесс (тяжёлая работа без GIL) + два лёгких потока:  
#   timer-поток  — снимок RingBuffer раз в SCAN_INTERVAL_S -> in_q  
#   forward-поток — пакеты scan_result -> события в out_q для DSP  
import threading  
import multiprocessing as mp  
import queue  
  
import config  
from diagnostics import logger  
from scanner.jtty_scan_proc import scan_proc_main  
  
_SCAN_CFG_KEYS = ('FS', 'SCAN_HISTORY_S', 'SCAN_INTERVAL_S',  
                  'SCAN_FMIN', 'SCAN_FMAX', 'SCAN_THR_DB',  
                  'SCAN_MAX_PEAKS', 'SCAN_MIN_HITS',  
                  'SCAN_LOST_S', 'SCAN_HITS_KEEP_S')  
  
  
class JttyBandScanner:  
    """ring — RingBuffer DspWorker (read-only). out_q — queue.Queue  
    событий для DSP-потока. Интерфейс идентичен потоковой версии."""  
  
    def __init__(self, ring, out_q):  
        self._ring = ring  
        self._out_q = out_q  
        self._stop = threading.Event()  
        ctx = mp.get_context('spawn')  
        self._in_q = ctx.Queue(maxsize=2)      # backpressure: <=2 снимка  
        self._res_q = ctx.Queue()  
        cfg = {k: getattr(config, k) for k in _SCAN_CFG_KEYS}  
        self._proc = ctx.Process(target=scan_proc_main,  
                                 args=(self._in_q, self._res_q, cfg),  
                                 daemon=True, name='jtty-scan-proc')  
        self._timer = threading.Thread(target=self._feed,  
                                       daemon=True, name='jtty-scan-feed')  
        self._fwd = threading.Thread(target=self._forward,  
                                     daemon=True, name='jtty-scan-fwd')  
  
    def start(self):  
        self._proc.start()  
        self._timer.start()  
        self._fwd.start()  
  
    def stop(self):  
        self._stop.set()  
        try:  
            self._in_q.put_nowait(None)        # poison pill  
        except queue.Full:  
            pass  
  
    def join(self, timeout=None):  
        self._timer.join(timeout=timeout)  
        self._proc.join(timeout=timeout)  
        if self._proc.is_alive():  
            self._proc.terminate()             # аварийное завершение  
            self._proc.join(timeout=2.0)  
        self._fwd.join(timeout=timeout)  
  
    def is_alive(self):  
        return self._proc.is_alive()  
  
    # --- timer-поток: только снимок буфера (копия ~0.6 МБ, мс) ---  
    def _feed(self):  
        hist_n = int(config.SCAN_HISTORY_S * config.FS)  
        while not self._stop.wait(config.SCAN_INTERVAL_S):  
            try:  
                end = self._ring.write_pos     # монотонный счётчик  
                start = max(0, end - hist_n)   # сэмплов, не позиция в кольце  
                seg = self._ring.read(start, end - start)  
                if seg is None or len(seg) < config.FS * 4:  
                    continue                   # буфер ещё не набран  
                try:  
                    self._in_q.put_nowait(  
                        (seg, start / config.FS))  
                except queue.Full:  
                    pass                       # скан занят — пропускаем  
            except Exception as e:  
                logger.emit("JTTY_SCAN_ERR", level="ERROR", err=repr(e))  
  
    # --- forward-поток: пакеты -> события для DSP ---  
    def _forward(self):  
        while not self._stop.is_set() or not self._res_q.empty():  
            try:  
                msg = self._res_q.get(timeout=0.5)  
            except queue.Empty:  
                if not self._proc.is_alive() and not self._stop.is_set():  
                    logger.emit("JTTY_SCAN_ERR", level="ERROR",  
                                err="scanner process died")  
                    return  
                continue  
            if msg[0] == 'error':  
                logger.emit("JTTY_SCAN_ERR", level="ERROR", err=msg[1])  
                continue  
            _, confirmed, vis, last_hit_abs = msg  
            try:  
                self._out_q.put_nowait(('visible', vis, last_hit_abs))  
                for f_med, n, t_first, pk in confirmed:  
                    self._out_q.put_nowait(('confirmed', f_med, n, pk))  
                    logger.emit("JTTY_SCAN_CONFIRMED",  
                                f=round(f_med, 2), hits=n,  
                                pk=round(pk, 1))  
            except queue.Full:  
                pass                           # DSP перегружен — дроп 
