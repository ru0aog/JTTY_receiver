# decoders/jtty_scan_decoder.py — потоковый JTTY-декодер на базе  
# scanner/jtty_scan_lib.py: тот же sync-поиск (scan_chunk), что у  
# band-сканера, но в узком окне f0±ftol, t0±tol -> декод кадра -> AFC.  
# Интерфейс как у JttyDecoder: process(block)->str, close(), .f0, .text.  
import queue, threading  
import numpy as np  
from scipy.signal import resample_poly  
from fractions import Fraction  
  
import config  
from diagnostics import logger  
from scanner.jtty_scan_lib import (FS_REF, FS6, NSS, N13, DF2,  
                                  ana64a, gen_syncwave, scan_chunk)  
# функции декода кадра — перенесены из jtty_reference.py в lib (правка 2)  
from scanner.jtty_scan_lib import decode_frame   # (c0, i0, j) -> dict|None  
  
  
class JttyScanDecoder:  
    """f0_hz — стартовая частота от сканера (f_med, ±0.5 Гц).  
    AFC: после каждого декода f0 подстраивается по измеренному df."""  
  
    def __init__(self, f0_hz, input_rate=config.FS):  
        self.f0 = float(f0_hz)  
        self.input_rate = input_rate  
        self.text = ''  
        self.closed = False  
        self._ftol = getattr(config, 'JTTY_FTOL', 100.0)  
        self._csync = gen_syncwave()  
        self._in_q = queue.Queue(maxsize=256)    
        self._out_q = queue.Queue()          # декодированные строки -> process()    
        self._stop = threading.Event()    
        self._worker = threading.Thread(target=self._work, daemon=True)    
        self._worker.start()    
  
    def process(self, block):    
        """Поставить блок в очередь worker'а, забрать свежий текст.    
        DSP делает rec[1] += dec.process(samples) — текст должен    
        возвращаться отсюда, иначе в lanes он не дойдёт."""    
        try:    
            self._in_q.put_nowait(block)    
        except queue.Full:    
            try:    
                self._in_q.get_nowait()      # drop-oldest    
                self._in_q.put_nowait(block)    
            except queue.Empty:    
                pass    
        out = ''    
        while True:                          # забираем все готовые строки    
            try:    
                out += self._out_q.get_nowait()    
            except queue.Empty:    
                break    
        return out    
  
    def _work(self):    
        """Накопление @6k -> scan_chunk в окне f0±ftol -> decode_frame ->    
        текст в _out_q -> AFC (self.f0 += df).    
        Окно по фазе узкое (t0±tol от сканера), по частоте — полное ftol:    
        сканер даёт стартовую f0 с точностью ~бин, дальше AFC."""    
        ftol = getattr(config, 'JTTY_FTOL', 100.0)    
        tol_s = getattr(config, 'JTTY_SCAN_T0_TOL', 0.3)   # окно по фазе, с    
        frame_s = (N13 + 46) * NSS / FS6                   # ~1.9 с кадр @6k    
        chunk_s = getattr(config, 'JTTY_DEC_CHUNK_S', 4.0)    
        n_chunk = int(chunk_s * FS6)    
        buf = np.zeros(0, dtype=np.complex64)    
        next_frame_t = None                # ожидаемое начало кадра, с @6k    
        t_base = 0.0                       # abs-время buf[0], с    
        while not self._stop.is_set():    
            try:    
                blk = self._in_q.get(timeout=0.5)    
            except queue.Empty:    
                continue    
            if blk is None:    
                break    
            # ресемпл блока 16k -> 6k (как в lib: ana64a ждёт FS_REF?    
            # если lib работает на 12k — resample_poly(blk, 3, 4) до FS_REF,    
            # затем ana64a внутри даст 6k; здесь — прямой путь до 6k)    
            x6 = resample_poly(blk.astype(np.float32), 3, 8)    
            buf = np.concatenate((buf, x6.astype(np.complex64)))    
            # ждём полного окна    
            while len(buf) >= n_chunk:    
                seg = buf[:n_chunk]    
                # sync-поиск в узком окне частоты, полном окне фазы    
                hits = scan_chunk(seg, f_lo=self.f0 - ftol,    
                                  f_hi=self.f0 + ftol)    
                # фильтр по ожидаемой фазе, если она известна    
                if next_frame_t is not None:    
                    hits = [h for h in hits    
                            if abs((t_base + h[0]) - next_frame_t) <= tol_s]    
                if hits:    
                    h = max(hits, key=lambda x: x[2])      # max pk    
                    res = decode_frame(seg, h, f0=self.f0)    
                    if res is not None and res.get('text'):    
                        self._out_q.put(res['text'])    
                        self.text = (self.text + res['text'])[-4096:]    
                        # AFC: подстройка f0 по измеренному сдвигу    
                        df = res.get('df', 0.0)    
                        if abs(df) <= 5.0:                 # анти-залипание    
                            self.f0 += df    
                        next_frame_t = t_base + h[0] + frame_s    
                    else:    
                        next_frame_t = None                # потеря — полный поиск    
                # сдвиг окна: hop = chunk/2, t_base двигаем вместе    
                hop = n_chunk // 2    
                buf = buf[hop:]    
                t_base += hop / FS6    
  
    def close(self):  
        self.closed = True  
        self._stop.set()  
        try:  
            self._in_q.put_nowait(None)  
        except queue.Full:  
            pass  
        self._worker.join(timeout=3.0)  