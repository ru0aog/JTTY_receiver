# decoders/jtty_stream.py — потоковый JTTY-декодер на базе JttyReference.  
# Тот же интерфейс, что у JttyDecoder (process/probe/close), но внутри —  
# когерентный matched-filter acquisition + полная лестница list-WAVA  
# эталона. Выбор движка — config.JTTY_ENGINE: 'goertzel' | 'fft'.  
import numpy as np  
from collections import deque  
import queue  
  
import config  
from diagnostics import logger  
from decoders.jtty_reference import JttyReference  
  
  
class JttyStreamDecoder:  
    """process(block) -> str (может быть ''). Декоды приходят с задержкой  
    до chunk_s+hop_s относительно начала кадра — окно эталона 4 с."""  
  
    def __init__(self, f0_hz=953.125, input_rate=config.FS,  
                 probe_only=False):  
        self.fs = input_rate  
        self.f0 = f0_hz  
        self._probe_only = bool(probe_only)  
  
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
        self._probe_last = -1                    # антидубль probe по sample_index    
        self._probe_q = deque()                  # отложенные probe-hits    
  
        # диагностика (те же поля, что у JttyDecoder)  
        self.sync_score = 0  
        self.sync_snr = -99.0  
        self.snr_db = 0.0  
  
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
        """Скормить блок float32 @input_rate; вернуть текст или ''."""  
        self._collect(self._ref.feed(np.asarray(block, dtype=np.float32)))  
        if not self._out:  
            return ''  
        return self._out.popleft()  
  
    def flush(self):  
        """Добить хвост нулями (конец файла) — вернуть оставшиеся тексты."""  
        self._collect(self._ref.flush())  
        out = list(self._out)  
        self._out.clear()  
        return out  
  
    def probe(self, block):    
        """Только sync+offset, без выдачи текста. Тот же словарь, что у    
        JttyDecoder.probe: sync/score/ssnr/offset/offset_ok/frame_start.    
        feed() может вернуть несколько декодов за вызов — все они    
        ставятся в _probe_q и выдаются по одному hit на вызов."""    
        results = self._ref.feed(np.asarray(block, dtype=np.float32))    
        for r in results:    
            key = r['sample_index']    
            if abs(key - self._probe_last) <= self.fs:    
                continue                       # дубль    
            self._probe_last = key    
            self._probe_q.append(r)    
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
  
    def close(self):  
        """Совместимость с JttyDecoder.close() — worker'а нет, ничего не ждём."""  
        pass
