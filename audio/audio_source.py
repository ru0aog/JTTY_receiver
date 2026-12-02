# audio/audio_source.py — унифицированный источник аудио.  
# Контракт блока: float32 [-1,1], 16 кГц, mono, BLOCK отсчётов.  
import queue, threading, time  
import numpy as np  
import config  
from diagnostics import logger  
  
class AudioBlock:    
    __slots__ = ("sequence", "samples", "timestamp", "sample_start")    
    def __init__(self, sequence, samples, timestamp, sample_start):    
        self.sequence     = sequence      # порядковый номер блока    
        self.samples      = samples       # np.float32[BLOCK]    
        self.timestamp    = timestamp     # время захвата первого отсчёта (monotonic)    
        self.sample_start = sample_start  # абсолютный индекс первого отсчёта    
  
AUDIO_EOF = object()   # sentinel в очереди: WAV закончился,    
                       # блоков больше не будет. DSP-цикл обязан    
                       # выйти по нему, а не ждать timeout вечно.    
    
class AudioSource:    
    """Sounddevice или WAV -> очередь AudioBlock. DSP в callback не выполняется."""    
    def __init__(self, wav=None, device=None):  
        self.wav, self.device = wav, device  
        self.q = queue.Queue(maxsize=config.AUDIO_QUEUE_SIZE)  
        self.dropped = 0  
        self._seq = 0  
        self._stop = threading.Event()  
  
    def start(self):  
        if self.wav:  
            threading.Thread(target=self._wav_loop, daemon=True).start()  
        else:  
            import sounddevice as sd  
            self.stream = sd.InputStream(  
                samplerate=config.FS, channels=1, dtype='float32',  
                blocksize=config.BLOCK, device=self.device,  
                callback=self._cb)  
            self.stream.start()  
  
    def stop(self):  
        self._stop.set()  
        if not self.wav and hasattr(self, 'stream'):  
            self.stream.stop(); self.stream.close()  
  
    # -- producer side -------------------------------------------------------  
    def _push(self, samples_f32, timestamp):    
        blk = AudioBlock(self._seq, samples_f32, timestamp,    
                         self._seq * config.BLOCK)    
        self._seq += 1    
        try:  
            self.q.put_nowait(blk)  
        except queue.Full:  
            self.dropped += 1  
            logger.emit("AUDIO_DROP", level="WARNING",  
                        dropped=self.dropped, sequence=blk.sequence)  
  
    def _cb(self, indata, frames, t, status):  
        # timestamp — время захвата первого отсчёта по часам аудиодрайвера  
        self._push(indata[:, 0].copy(), t.inputBufferAdcTime)  
  
    def _wav_loop(self):  
        import soundfile as sf  
        try:  
            data, fs = sf.read(self.wav, dtype='float32', always_2d=True)  
        except Exception as e:  
            logger.emit("AUDIO_ERROR", level="ERROR", details=str(e))  
            return  
        mono = data.mean(axis=1).astype(np.float32)   # stereo -> mono      
        if fs != config.FS:      
            # входной ресемплер: любой WAV -> config.FS.      
            # resample_poly: up/down по НОД — точная дробная частота,      
            # встроенный anti-alias FIR. Для 48к->16к: up=1, down=3.      
            from scipy.signal import resample_poly      
            from math import gcd      
            g = gcd(int(round(fs)), config.FS)      
            up, down = config.FS // g, int(round(fs)) // g      
            mono = resample_poly(mono, up, down).astype(np.float32)      
            logger.emit("AUDIO_RESAMPLE", level="INFO",      
                        fs_in=fs, fs_out=config.FS,      
                        up=up, down=down,      
                        dur_s=round(len(mono) / config.FS, 1))       
        # pacing по абсолютному расписанию, без накопления дрейфа    
        t0 = time.monotonic()    
        blk_dur = config.BLOCK / config.FS    
        n = 0    
        # range(0, len(mono), BLOCK): последний неполный блок    
        # дополняется нулями — иначе хвост файла (<64 мс) теряется    
        for i in range(0, len(mono), config.BLOCK):    
            if self._stop.is_set():    
                break    
            chunk = mono[i:i + config.BLOCK]    
            if len(chunk) < config.BLOCK:    
                chunk = np.pad(chunk, (0, config.BLOCK - len(chunk)))    
            self._push(chunk, t0 + n * blk_dur)    
            n += 1    
            delay = t0 + n * blk_dur - time.monotonic()    
            if delay > 0:    
                time.sleep(delay)    
        # EOF: DSP-цикл должен выйти, а не крутиться на timeout.    
        # Блокирующий put — EOF обязан дойти даже при полной очереди;    
        # _stop покрывает ручное закрытие во время ожидания.    
        while not self._stop.is_set():    
            try:    
                self.q.put(AUDIO_EOF, timeout=0.1)    
                break    
            except queue.Full:    
                continue    
        logger.emit("AUDIO_EOF", level="INFO", blocks=n)    
  
    # -- consumer side -------------------------------------------------------  
    def read(self, timeout=0.2):  
        try:  
            return self.q.get(timeout=timeout)  
        except queue.Empty:  
            return None  

def list_input_devices():  
    """Список входных устройств: [(index, name), ...]."""  
    import sounddevice as sd  
    out = []  
    for i, d in enumerate(sd.query_devices()):  
        if d['max_input_channels'] > 0:  
            out.append((i, f"{i}: {d['name']}"))  
    return out  
