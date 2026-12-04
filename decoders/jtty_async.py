# decoders/jtty_async.py — асинхронная обёртка над JttyDecoder.  
# process() только кладёт блок в очередь и забирает готовый текст;  
# весь goertzel-декод идёт в worker-потоке — DSP не блокируется.  
# Интерфейс как у JttyDecoder: process(block)->str, close(), .f0, .text,  
# ._in_q (для JTTY_DEC_QSIZE), set_lossless().  
import queue, threading      
      
from diagnostics import logger      
from decoders.jtty_decoder import JttyDecoder      
    
_GAP = object()   # упорядоченный маркер разрыва потока в _in_q    
  
  
class JttyAsyncDecoder:  
    def __init__(self, f0_hz, input_rate=None):    
        if input_rate is None:    
            self._dec = JttyDecoder(f0_hz)    
        else:    
            self._dec = JttyDecoder(f0_hz, input_rate=input_rate)    
        self.f0 = self._dec.f0  
        self.text = ''  
        self.closed = False  
        self._in_q = queue.Queue(maxsize=64)   # ~4 с аудио запаса  
        self._out_q = queue.Queue()  
        self._stop = threading.Event()  
        self._worker = threading.Thread(target=self._work, daemon=True)  
        self._worker.start()  
  
    def set_lossless(self, on):  
        self._dec.set_lossless(on)  
  
    def process(self, block):  
        """Поставить блок worker'у, забрать свежий текст. Не блокирует DSP."""  
        try:      
            self._in_q.put_nowait(block)      
        except queue.Full:        
            try:        
                self._in_q.get_nowait()          # drop-oldest x2:      
                self._in_q.get_nowait()          # место под _GAP + block      
                self._in_q.put_nowait(_GAP)      # маркер разрыва —      
                self._in_q.put_nowait(block)     # worker сбросит состояние      
                logger.log('JTTY_DEC_DROP',        
                           {'f0': round(self.f0, 2)})        
            except queue.Empty:        
                pass        
        out = ''  
        while True:  
            try:  
                out += self._out_q.get_nowait()  
            except queue.Empty:  
                break  
        return out  
  
    def _work(self):  
        while not self._stop.is_set():  
            try:  
                blk = self._in_q.get(timeout=0.5)  
            except queue.Empty:  
                continue  
            if blk is None:    
                break    
            if blk is _GAP:      
                # разрыв потока: сброс в потоке-владельце состояния      
                try:      
                    self._dec.reset_after_discontinuity()      
                except AttributeError:      
                    pass   # метод ещё не добавлен в JttyDecoder      
                except Exception as e:      
                    logger.log('JTTY_DEC_ERR',      
                               {'f0': round(self.f0, 2), 'err': repr(e)})      
                logger.log('JTTY_DISCONTINUITY',      
                           {'f0': round(self.f0, 2), 'reason': 'queue_evict'})      
                continue      
            try:      
                txt = self._dec.process(blk)      
                if txt:    
                    self.text = (self.text + txt)[-4096:]    
                    self._out_q.put(txt)    
            except Exception as e:    
                logger.log('JTTY_DEC_ERR',    
                           {'f0': round(self.f0, 2), 'err': repr(e)})    
  
    def close(self):    
        self.closed = True    
        self._stop.set()    
        # sentinel должен дойти: при полной очереди вытесняем один элемент    
        for _ in range(2):    
            try:    
                self._in_q.put_nowait(None)    
                break    
            except queue.Full:    
                try:    
                    self._in_q.get_nowait()    
                except queue.Empty:    
                    break    
        self._worker.join(timeout=3.0)    
        self._dec.close()    