# audio/audio_buffer.py — кольцевой буфер для FFT-окна без np.roll.  
import numpy as np  
  
class AudioBuffer:  
    """Хранит последние size отсчётов; get_latest — одно копирование окна."""  
    def __init__(self, size):  
        self.buf = np.zeros(size, dtype=np.float32)  
        self.size = size  
        self.pos = 0          # позиция следующей записи  
        self.filled = 0  
  
    def write(self, block):  
        n = len(block)  
        if n >= self.size:  
            self.buf[:] = block[-self.size:]  
            self.pos = 0  
            self.filled = self.size  
            return  
        end = self.pos + n  
        if end <= self.size:  
            self.buf[self.pos:end] = block  
        else:  
            k = self.size - self.pos  
            self.buf[self.pos:] = block[:k]  
            self.buf[:end - self.size] = block[k:]  
        self.pos = end % self.size  
        self.filled = min(self.filled + n, self.size)  
  
    def get_latest(self, size=None):  
        """FFT-окно: последние size отсчётов в линейном порядке."""  
        size = size or self.size  
        out = np.empty(size, dtype=np.float32)  
        start = (self.pos - size) % self.size  
        if start + size <= self.size:  
            out[:] = self.buf[start:start + size]  
        else:  
            k = self.size - start  
            out[:k] = self.buf[start:]  
            out[k:] = self.buf[:size - k]  
        return out  
