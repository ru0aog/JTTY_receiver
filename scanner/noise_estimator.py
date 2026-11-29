# scanner/noise_estimator.py — устойчивая оценка шумового фона.  
# Заменяет баговый np.maximum(noise, ema): фон больше не растёт необратимо.  
import numpy as np  
import config  
  
class NoiseEstimator:  
    """Нижний квантиль по скользящей истории спектра + ограничение скорости."""  
    def __init__(self, n_bins):  
        self.n_bins = n_bins  
        # длина истории в кадрах: блок BLOCK отсчётов за кадр  
        frames = max(8, int(config.NOISE_HISTORY_SEC *  
                            config.FS / config.BLOCK))  
        self.hist = np.full((frames, n_bins), -90.0, dtype=np.float32)  
        self.idx = 0  
        self.count = 0  
        self.noise = np.full(n_bins, -60.0, dtype=np.float32)  
        self._initialized = False  
  
    def update(self, power_db):  
        self.hist[self.idx] = power_db  
        self.idx = (self.idx + 1) % len(self.hist)  
        self.count = min(self.count + 1, len(self.hist))  
  
        # устойчивая оценка: нижний квантиль истории — сигналы её не поднимают  
        q = np.quantile(self.hist[:self.count], config.NOISE_QUANTILE, axis=0)  
  
        if not self._initialized:  
            # первый кадр: стартуем сразу с реального уровня, а не с -60 дБ —  
            # иначе вся полоса оказывается "над порогом" и рождается  
            # один гигантский кандидат bw ~2700 Гц  
            self.noise = q.astype(np.float32)  
            self._initialized = True  
            return self.noise  
  
        # ограничение скорости адаптации в обе стороны  
        delta = np.clip(q - self.noise,  
                        -config.NOISE_MAX_RATE_DB, config.NOISE_MAX_RATE_DB)  
        self.noise += delta  
        return self.noise  