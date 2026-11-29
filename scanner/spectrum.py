# scanner/spectrum.py — FFT-кадр: окно, мощность в дБ, частоты бинов.  
import numpy as np  
import config  
  
class SpectrumProcessor:  
    def __init__(self):  
        self.win = np.hanning(config.FFT_N).astype(np.float32)  
        self.hz_per_bin = config.FS / config.FFT_N  
        self.i0 = int(config.BAND_LO / self.hz_per_bin)  
        self.i1 = int(config.BAND_HI / self.hz_per_bin)  
  
    def process(self, samples):  
        """samples: float32[FFT_N] -> (freqs[Гц], power_db) по половине спектра."""  
        sp = np.abs(np.fft.rfft(samples * self.win)) ** 2  
        power_db = 10.0 * np.log10(sp + 1e-12)  
        freqs = np.arange(len(power_db)) * self.hz_per_bin  
        return freqs, power_db  
