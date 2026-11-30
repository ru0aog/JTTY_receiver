# tracking/signal_track.py — модель трека. Без списка freqs:  
# трек имеет текущую оценку центра и ограниченную историю.  
import time  
import config  
  
class SignalTrack:  
    _id = 0  
    CANDIDATE, ACTIVE, LOST = "candidate", "active", "lost"  
  
    def __init__(self, cand):  
        SignalTrack._id += 1  
        now = time.monotonic()  
        self.id = SignalTrack._id  
        self.center_hz = cand.center_hz  
        self.peak_hz = cand.peak_hz       # частота максимума (несущая для CW/AFC)  
        self.bandwidth_hz = cand.bandwidth_hz  
        self.peak_db = cand.peak_db  
        self.snr_db = cand.snr_db  
        self.first_seen = now  
        self.last_seen = now  
        self.state = SignalTrack.CANDIDATE  
        self.confidence = 0.0  
        self.mode = None            # 'CW' | 'RTTY' | 'JTTY' | None  
        self.channel = None  
        self.decoder = None  
        self.hits = 1               # сканирования с сопоставлением  
        self.misses = 0             # сканирования без сопоставления  
        self.text = ""  
  
    def update(self, cand):  
        now = time.monotonic()  
        a = config.FREQ_SMOOTH  
        # ограничение шага центра: трек не может прыгнуть дальше  
        # TRACK_MAX_STEP_HZ за одно сканирование (защита от ухода  
        # на чужой пик при широкой полосе/overlap-ассоциации)  
        max_step = getattr(config, 'TRACK_MAX_STEP_HZ', 20.0)  
        dc = cand.center_hz - self.center_hz  
        if abs(dc) > max_step:  
            dc = max_step if dc > 0 else -max_step  
        self.center_hz += a * dc  
        self.peak_hz = (1 - a) * self.peak_hz + a * cand.peak_hz  
        self.bandwidth_hz = (1 - a) * self.bandwidth_hz + a * cand.bandwidth_hz  
        b = config.SNR_SMOOTH  
        self.snr_db = (1 - b) * self.snr_db + b * cand.snr_db  
        self.peak_db = cand.peak_db  
        self.last_seen = now  
        self.hits += 1  
        self.misses = 0  
  
    def miss(self):  
        self.misses += 1  
  
    def confirm_ready(self):  
        return (self.state == SignalTrack.CANDIDATE and  
                self.hits >= config.TRACK_CONFIRM_COUNT)  
  
    def hold_time(self):  
        return (config.HOLD_CANDIDATE_SEC  
                if self.state == SignalTrack.CANDIDATE  
                else config.HOLD_ACTIVE_SEC)  
