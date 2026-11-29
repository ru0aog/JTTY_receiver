# scanner/peak_detector.py — спектральные объекты: группировка бинов,  
# суббинная интерполяция частоты для узких одиночных пиков.  
import numpy as np  
import config  
  
class SignalCandidate:  
    __slots__ = ("center_hz", "bandwidth_hz", "peak_db", "noise_db",  
                 "snr_db", "stability")  
    def __init__(self, center_hz, bandwidth_hz, peak_db, noise_db, snr_db):  
        self.center_hz = center_hz  
        self.bandwidth_hz = bandwidth_hz  
        self.peak_db = peak_db  
        self.noise_db = noise_db  
        self.snr_db = snr_db  
        self.stability = 0.0  
  
class PeakDetector:  
    def __init__(self, spectrum):  
        self.sp = spectrum   # SpectrumProcessor (i0, i1, hz_per_bin)  
  
    def detect(self, power_db, noise):  
        """power_db, noise: половина спектра -> список SignalCandidate."""  
        i0, i1 = self.sp.i0, self.sp.i1  
        hzb = self.sp.hz_per_bin  
        over = (power_db - noise) > config.DETECT_SNR  
        cands = []  
        i = i0 + 1  
        while i < i1 - 1:  
            if not over[i]:  
                i += 1  
                continue  
            # группа соседних бинов выше порога — один объект  
            j = i  
            while j + 1 < i1 - 1 and over[j + 1] and j + 1 - i < 64:  
                j += 1  
            pk = i + int(np.argmax(power_db[i:j + 1]))  
            center = pk * hzb  
            # суббинная интерполяция только для узкого пика (1–2 бина)  
            if j - i <= 1 and i0 < pk < len(power_db) - 1:  
                center = self._interp(power_db, pk) * hzb  
            cands.append(SignalCandidate(  
                center_hz=center,  
                bandwidth_hz=(j - i + 1) * hzb,  
                peak_db=float(power_db[pk]),  
                noise_db=float(noise[pk]),  
                snr_db=float(power_db[pk] - noise[pk])))  
            i = j + 1  
        return cands  
  
    @staticmethod  
    def _interp(power_db, pk):  
        """Quadratic interpolation в лог-области (Hann): смещение пика в бинах."""  
        a, b, c = power_db[pk - 1], power_db[pk], power_db[pk + 1]  
        denom = a - 2.0 * b + c  
        if abs(denom) < 1e-9:  
            return float(pk)  
        d = 0.5 * (a - c) / denom  
        return float(pk) + float(np.clip(d, -0.5, 0.5))  
