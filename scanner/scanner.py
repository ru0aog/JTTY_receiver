# scanner/scanner.py — обзорный сканер. Не создаёт треков, не классифицирует.  
import config  
from audio.audio_buffer import AudioBuffer  
from scanner.spectrum import SpectrumProcessor  
from scanner.noise_estimator import NoiseEstimator  
from scanner.peak_detector import PeakDetector  
  
class Scanner:  
    def __init__(self):  
        self.buf = AudioBuffer(config.FFT_N)  
        self.spectrum_proc = SpectrumProcessor()  
        self.noise_est = NoiseEstimator(config.FFT_N // 2 + 1)  
        self.detector = PeakDetector(self.spectrum_proc)  
        self._power_db = None  
        self._candidates = []  
  
    def feed(self, block):  
        """block: AudioBlock или np.float32 массив."""  
        samples = block.samples if hasattr(block, 'samples') else block  
        self.buf.write(samples)  
        freqs, power_db = self.spectrum_proc.process(  
            self.buf.get_latest(config.FFT_N))  
        noise = self.noise_est.update(power_db)  
        self._power_db = power_db  
        self._candidates = self.detector.detect(power_db, noise)  
        return self._candidates  
  
    def get_spectrum(self):  
        return self._power_db  
  
    def get_candidates(self):  
        return self._candidates  
