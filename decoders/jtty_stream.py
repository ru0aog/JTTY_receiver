# decoders/jtty_stream.py — потоковый JTTY-декодер на базе JttyReference.  
# Тот же интерфейс, что у JttyDecoder (process/probe/close), но внутри —  
# когерентный matched-filter acquisition + полная лестница list-WAVA  
# эталона. Выбор движка — config.JTTY_ENGINE: 'goertzel' | 'fft'.  
import numpy as np    
from collections import deque    
import queue, threading    
  
import config    
from diagnostics import logger    
from decoders.jtty_reference import JttyReference    
  
_GAP = object()   # упорядоченный маркер разрыва потока в _in_q    
  
  
class JttyStreamDecoder:  
    """process(block) -> str (может быть ''). Декоды приходят с задержкой  
    до chunk_s+hop_s относительно начала кадра — окно эталона 4 с."""  
  
    def __init__(self, f0_hz=953.125, input_rate=config.FS,    
                 probe_only=False, lossless=False):    
        self.fs = input_rate    
        self.f0 = f0_hz    
        self._probe_only = bool(probe_only)    
        self._lossless = bool(lossless)   # probe-режим: не терять блоки    
        self._closed = False    
  
        self._ref = JttyReference(  
            f0=f0_hz,  
            ftol=getattr(config, 'JTTY_FTOL', 100.0),  
            smin=getattr(config, 'JTTY_SMIN', 3.0),  
            input_fs=input_rate,  
            strict=getattr(config, 'JTTY_REF_STRICT', False),  
            top_k=getattr(config, 'JTTY_REF_TOPK', 3),  
            soft_min=getattr(config, 'JTTY_REF_SOFT_MIN', 0.45),  
            verbose=False)  
  
        # совместимость с JttyDecoder/run_offline:    
        # hop=1 -> frame_start в сэмплах input_fs, t = frame_start/fs    
        self.hop = 1    
        self._frame_q = queue.Queue(maxsize=1)   # всегда пустая: FEC внутри feed    
        self._out = deque(maxlen=8)              # готовые тексты -> process()      
        self._probe_last = None                  # антидубль probe по sample_index;    
                                                 # None — «ещё не было hits»:    
                                                 # -1 ловил key=0 как дубль    
        self._probe_q = deque()                  # отложенные probe-hits      
    
        # диагностика (те же поля, что у JttyDecoder)    
        self.sync_score = 0    
        self.sync_snr = -99.0    
        self.snr_db = 0.0    
    
        # worker-поток: feed() на слабом сигнале занимает ~2 с —    
        # синхронный вызов блокировал бы DSP-цикл (AUDIO_DROP).    
        # process()/probe() только ставят блок в очередь и забирают    
        # накопленные результаты.    
        self._in_q = queue.Queue(maxsize=256)    # ~10 с аудио @BLOCK=1024/16k    
        self._stop = threading.Event()    
        self._flushed = threading.Event()        # worker дошёл до конца потока    
        self._worker = threading.Thread(target=self._work, daemon=True)    
        self._worker.start()    
    
    # -- worker: единственное место, где вызывается _ref.feed() --    
    def _work(self):      
        while True:      
            item = self._in_q.get()      
            if item is None:                     # sentinel: конец потока        
                try:    
                    tail = self._ref.flush()        
                except Exception as e:    
                    # flush() упал — worker всё равно обязан взвести    
                    # _flushed и выйти, иначе flush() вызывающего    
                    # зависнет на wait(timeout=30)    
                    logger.emit("JTTY_WORKER_ERR", err=str(e))    
                    tail = []    
                if self._probe_only:             # hits хвоста — в probe-очередь        
                    for r in tail:        
                        key = r['sample_index']        
                        if (self._probe_last is None      
                                or abs(key - self._probe_last) > self.fs):      
                            self._probe_last = key        
                            self._probe_q.append(r)        
                else:      
                    self._collect(tail)      
                self._flushed.set()      
                return      
            if item is _GAP:                   # разрыв потока: сброс состояния    
                try:    
                    self._ref.reset_after_discontinuity()    
                except AttributeError:    
                    pass                       # у JttyReference нет reset — см. ниже    
                except Exception as e:    
                    logger.emit("JTTY_WORKER_ERR", err=str(e))    
                logger.emit("JTTY_DISCONTINUITY",    
                            f0=round(self.f0, 2), reason='queue_evict')    
                continue    
            blk, want_probe = item          
            try:        
                import time as _t        
                _t0 = _t.monotonic()      
                results = self._ref.feed(blk)        
                _ms = (_t.monotonic() - _t0) * 1000      
                if _ms > 50:                     # feed дольше 50 мс — лог      
                    logger.emit("JTTY_FEED_SLOW",      
                                ms=round(_ms, 1), f0=round(self.f0, 1),      
                                qsize=self._in_q.qsize())      
            except Exception as e:      
                logger.emit("JTTY_WORKER_ERR", err=str(e))      
                continue      
            if want_probe:        
                for r in results:        
                    key = r['sample_index']        
                    if (self._probe_last is not None      
                            and abs(key - self._probe_last) <= self.fs):      
                        continue                 # дубль        
                    self._probe_last = key        
                    self._probe_q.append(r)        
            else:      
                self._collect(results)      
    
    def _submit(self, block, want_probe):        
        """Поставить блок в очередь worker'у.        
        lossless=True (probe): блокирующий put — блоки не теряются,        
        иначе sample_index смещается и hits получают неверное время.        
        lossless=False (decode): при переполнении выбросить самый        
        старый — лучше дыра в аудио, чем растущий бэклог."""        
        if self._closed or self._flushed.is_set():    
            return                    # worker завершён — блокам некуда,    
                                      # не копим мусор в мёртвой очереди    
        blk = np.asarray(block, dtype=np.float32)        
        if self._lossless:      
            self._in_q.put((blk, want_probe))    # ждём место — без потерь    
            return    
        try:        
            self._in_q.put_nowait((blk, want_probe))        
        except queue.Full:        
            # выбросить ДВА элемента: слот под маркер разрыва + слот под блок    
            for _ in range(2):    
                try:        
                    self._in_q.get_nowait()        
                except queue.Empty:        
                    break    
            try:        
                self._in_q.put_nowait(_GAP)      # маркер — worker сбросит состояние    
                self._in_q.put_nowait((blk, want_probe))        
            except queue.Full:        
                pass        
  
    # -- внутреннее: разобрать результаты feed() --  
    def _collect(self, results):  
        for r in results:  
            self.sync_score = r['nsync']  
            self.sync_snr = r['snr']  
            self.snr_db = r['snr']  
            logger.emit("JTTY_DECODE", snr=round(r['snr'], 1),  
                        details={"text": r['text'], "sync": r['nsync'],  
                                 "decoder": "ref",  
                                 "f1": round(r['f1'], 2),  
                                 "df": round(r['f1'] - self.f0, 2)})  
            self._out.append(r['text'])  
  
    # -- основной интерфейс --    
    def process(self, block):    
        """Скормить блок float32 @input_rate; вернуть текст или ''.    
        Неблокирующий: feed() крутится в worker-потоке."""    
        self._submit(block, want_probe=False)    
        if not self._out:    
            return ''    
        return self._out.popleft()    
    
    def flush(self):      
        """Добить хвост (конец файла): дождаться, пока worker      
        обработает очередь и вызовет ref.flush(); вернуть тексты."""      
        if not self._flushed.is_set():           # повторный flush — no-op      
            if self._worker is not None and self._worker.is_alive():    
                self._in_q.put(None)             # sentinel после всех блоков      
                self._flushed.wait(timeout=30.0)      
            # worker мёртв (упал/закрыт) — sentinel ставить некуда,    
            # ждать нечего: забираем что накопилось    
        out = list(self._out)      
        self._out.clear()      
        return out      
  
    def probe(self, block):    
        """Только sync+offset, без выдачи текста. Тот же словарь, что у    
        JttyDecoder.probe: sync/score/ssnr/offset/offset_ok/frame_start.    
        feed() может вернуть несколько декодов за вызов — все они    
        ставятся в _probe_q и выдаются по одному hit на вызов."""    
        self._submit(block, want_probe=True)    
        if not self._probe_q:      
            return {'sync': False, 'score': self.sync_score,    
                    'ssnr': self.sync_snr, 'offset': None,    
                    'offset_ok': False, 'frame_start': -1}    
        r = self._probe_q.popleft()    
        key = r['sample_index']    
        self.sync_score = r['nsync']    
        self.sync_snr = r['snr']    
        offset = r['f1'] - self.f0    
        logger.emit("JTTY_OFFSET", offset=round(offset, 2), ok=True,    
                    boundary=False, peak_ratio=0.0, pos=key)    
        return {'sync': True, 'score': r['nsync'], 'ssnr': r['snr'],    
                'offset': offset, 'offset_ok': True,    
                'frame_start': key}    
  
    def drain_probe(self):    
        """Забрать все накопленные probe-hits разом (для drain-цикла    
        после flush() — барьера worker'а)."""    
        hits = []    
        while self._probe_q:    
            r = self._probe_q.popleft()    
            key = r['sample_index']    
            self.sync_score = r['nsync']    
            self.sync_snr = r['snr']    
            offset = r['f1'] - self.f0    
            logger.emit("JTTY_OFFSET", offset=round(offset, 2), ok=True,    
                        boundary=False, peak_ratio=0.0, pos=key)    
            hits.append({'sync': True, 'score': r['nsync'],    
                         'ssnr': r['snr'], 'offset': offset,    
                         'offset_ok': True, 'frame_start': key})    
        return hits    
    
    def close(self):      
        """Остановить worker-поток (вызывать при выходе/освобождении слота).      
        Идемпотентный: повторный вызов безопасен."""      
        if self._closed:    
            return    
        self._closed = True    
        self._stop.set()          
        # sentinel обязан попасть в очередь, но блокирующий put нельзя:    
        # если worker уже завершился (после flush()), а очередь полна    
        # необработанными блоками — put(None) повиснет навсегда.    
        # Поэтому: сначала put_nowait; при Full — выбросить один элемент    
        # (worker либо жив и заберёт sentinel, либо мёртв и он не нужен).    
        for _ in range(2):    
            try:    
                self._in_q.put_nowait(None)    
                break    
            except queue.Full:    
                try:    
                    self._in_q.get_nowait()    
                except queue.Empty:    
                    break    
        if self._worker is not None:          
            self._worker.join(timeout=5.0)   # дождаться конца feed()      
