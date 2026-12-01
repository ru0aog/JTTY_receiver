# decoders/jtty_probe_manager.py — менеджер JTTY-пробников (коммит 7B).  
# Потоковые JttyDecoder(probe_only=True) на сетке f0 вокруг пиков  
# сканера; sync-confirm через decoders/jtty_confirm.py (общие  
# критерии с офлайн-сканером). CW/RTTY-ветки не затрагивает.  
#  
# Контракты:  
# - экземпляр декодера ПЕРЕСОЗДАЁТСЯ при назначении слота новому  
#   треку (у JttyDecoder нет reset — состояние переживает трек);  
# - origin_sample = sample_start первого блока, поданного в  
#   экземпляр; абсолютное время hit:  
#   t = (origin_sample + frame_start * dec.hop) / FS;  
# - hits накапливаются только по одному кандидату (слоту).  
import config    
from diagnostics import logger    
from decoders.jtty_decoder import JttyDecoder    
from decoders.jtty_stream import JttyStreamDecoder    
from decoders.jtty_confirm import confirm_candidate    
  
  
def _make_probe(f0_hz):    
    """Пробник по движку config.JTTY_ENGINE:    
    'fft' — JttyStreamDecoder (matched filter, захват ±ftol Гц);    
    'goertzel' — legacy JttyDecoder (sync только вблизи f0)."""    
    if getattr(config, 'JTTY_ENGINE', 'goertzel') == 'fft':      
        # lossless=True: probe не должен терять аудиоблоки при      
        # переполнении очереди — иначе frame_start смещается      
        # относительно origin_sample и confirm_candidate отвергнет      
        # hits по timing_max_err      
        return JttyStreamDecoder(f0_hz=f0_hz, probe_only=True,      
                                 lossless=True)      
    return JttyDecoder(f0_hz=f0_hz, probe_only=True)    
  
FREE, PROBING, SYNC_CONFIRMED = 'free', 'probing', 'sync_confirmed'  
  
  
class _Slot:    
    __slots__ = ('state', 'track_id', 'f0', 'snr', 'dec',    
                 'origin_sample', 'hits', 'assigned_s', 'last_hit_s',    
                 'diag')    
    
    def __init__(self):    
        self.state = FREE    
        self.track_id = None    
        self.f0 = None    
        self.snr = 0.0    
        self.dec = None    
        self.origin_sample = None    
        self.hits = []    
        self.assigned_s = 0.0    
        self.last_hit_s = None    
        self.diag = None    
  
    def release(self):    
        if self.dec is not None:    
            try:    
                self.dec.close()    
            except Exception as e:    
                logger.emit('JTTY_PROBE_CLOSE_ERR', track=self.track_id,    
                            f0=self.f0, err=str(e))    
        self.__init__()    
  
  
class JttyProbeManager:  
    """Пул пробников с бюджетом MAX_JTTY_PROBES.  
  
    assign(track_id, f0_hz, now_s) — назначить слот треку/частоте.  
    feed(samples, sample_start) — прогнать блок через все PROBING-  
    слоты; возвращает список sync-подтверждённых кандидатов:  
    {'track_id', 'f0', 'f0_initial', 'f0_start', 'f0_end',  
     'n_unique', 'diag'} — каждый кандидат выдаётся один раз.  
    release_track(track_id) — TRACK_LOST: полный сброс слотов трека.  
    """  
  
    def __init__(self, max_probes=None, per_track=None,    
                 timeout_s=None, min_hold_s=None):    
        fft = getattr(config, 'JTTY_ENGINE', 'goertzel') == 'fft'    
        # fft-пробник = полный JttyReference (matched filter + лестница    
        # list-WAVA) — в десятки раз дороже goertzel-пробника на блок;    
        # бюджет и таймаут свои    
        self.max_probes = max_probes or getattr(    
            config, 'MAX_JTTY_PROBES_FFT' if fft else 'MAX_JTTY_PROBES',    
            3 if fft else 8)    
        self.per_track = per_track or getattr(    
            config, 'JTTY_PROBES_PER_TRACK', 5)    
        self.timeout_s = timeout_s or getattr(    
            config, 'JTTY_PROBE_TIMEOUT_FFT_S' if fft    
            else 'JTTY_PROBE_TIMEOUT_S',    
            20.0 if fft else 12.0)    
        self.min_hold_s = min_hold_s or getattr(  
            config, 'JTTY_PROBE_MIN_HOLD_S', 5.0)  
        self.slots = [_Slot() for _ in range(self.max_probes)]  
  
    # -- назначение ---------------------------------------------------  
    def assign(self, track_id, f0_hz, now_s, snr=0.0):    
        """Назначить слот треку на частоту f0_hz.    
        При исчерпании бюджета вытесняет PROBING-слот с наименьшим    
        snr, если он слабее нового трека и min_hold истёк.    
        SYNC_CONFIRMED не вытесняется никогда.    
        Возвращает True/False."""    
        fft = getattr(config, 'JTTY_ENGINE', 'goertzel') == 'fft'    
        # fft-пробник дорогой — не тратим слот на слабые треки:    
        # на шуме сканер плодит кандидатов с snr 13–19, каждый    
        # assign = новый JttyReference с FFT на блок    
        if fft and snr < getattr(config, 'JTTY_PROBE_MIN_SNR', 20.0):    
            return False    
        # fft-пробник с ftol≈±100 Гц покрывает всю сетку f0±grid      
        # одним экземпляром — сетка из 5 слотов нужна только goertzel      
        limit = 1 if fft else self.per_track      
        if self._track_slots(track_id) >= limit:        
            return False        
        if self._has(track_id, f0_hz):    
            return False                      # дубликат не создаём    
        slot = self._free_slot()    
        if slot is None:    
            slot = self._evictable(snr, now_s)    
            if slot is None:    
                return False    
            logger.emit('JTTY_PROBE_EVICT', track=slot.track_id,    
                        f0=slot.f0, snr=slot.snr, new_snr=snr)    
            slot.release()    
        slot.state = PROBING    
        slot.track_id = track_id    
        slot.f0 = f0_hz    
        slot.snr = snr    
        slot.dec = _make_probe(f0_hz)      
        slot.origin_sample = None             # до первого блока    
        slot.hits = []    
        slot.assigned_s = now_s    
        slot.last_hit_s = None    
        slot.diag = None    
        logger.emit('JTTY_PROBE_ASSIGN', track=track_id, f0=f0_hz,    
                    snr=snr)    
        return True    
  
    def release_track(self, track_id):  
        """TRACK_LOST: освободить все слоты трека."""  
        for s in self.slots:  
            if s.track_id == track_id:  
                s.release()  
  
    # -- потоковая обработка ------------------------------------------  
    def feed(self, samples, sample_start, now_s):  
        """Прогнать аудиоблок через PROBING-слоты.  
        Возвращает список новых sync-подтверждённых кандидатов."""  
        confirmed = []  
        for s in self.slots:  
            if s.state != PROBING or s.dec is None:  
                continue  
            if s.origin_sample is None:  
                s.origin_sample = sample_start  
            r = s.dec.probe(samples)    
            fs_ = r.get('frame_start') if r else None  
            if not r or not r.get('sync') or fs_ is None or fs_ < 0:  
                self._check_timeout(s, now_s)    
                continue    
            t = (s.origin_sample + fs_ * getattr(s.dec, 'hop', 1)) / config.FS
            s.hits.append({'t': t, 'score': r.get('score'),            
                           'ssnr': r.get('ssnr'), 'offset': r.get('offset')})            
            logger.emit('JTTY_PROBE_HIT', track=s.track_id, f0=s.f0,      
                        t=round(t, 3), score=r.get('score'),      
                        ssnr=r.get('ssnr'),      
                        offset=(round(r['offset'], 2)        
                                if r.get('offset') is not None else None))        
            if len(s.hits) > getattr(config, 'MAX_PROBE_HITS', 32):    
                s.hits = s.hits[-getattr(config, 'MAX_PROBE_HITS', 32):]    
            s.last_hit_s = now_s   # единая шкала с assigned_s/now_s —    
                                   # время аудиопотока, не время hit    
            ok, reason, diag = confirm_candidate(    
                s.hits,    
                getattr(config, 'CONFIRM_JTTY_MIN_HITS', 3),    
                getattr(config, 'CONFIRM_JTTY_BEACON_PERIOD', 2.496),    
                getattr(config, 'CONFIRM_JTTY_TIMING_TOL', 0.25),    
                getattr(config, 'CONFIRM_JTTY_OFFSET_RESIDUAL_MAD',    
                        2.0))    
            if ok:  
                s.state = SYNC_CONFIRMED  
                s.diag = diag  
                confirmed.append(self._candidate(s))  
                logger.emit('JTTY_SYNC_CONFIRMED', track=s.track_id,  
                            f0=s.f0, n_unique=diag['n_unique'])  
            else:  
                if reason != 'insufficient_hits' or len(s.hits) >= 3:  
                    logger.emit('JTTY_CONFIRM_REJECT', track=s.track_id,  
                                f0=s.f0, reason=reason,  
                                n_unique=diag.get('n_unique'),  
                                timing_err=diag.get('timing_max_err'),  
                                offset_mad=diag.get('offset_mad'))  
                self._check_timeout(s, now_s)    
        return confirmed  
  
    # -- внутреннее ----------------------------------------------------  
    def _candidate(self, s):    
        d = s.diag    
        # offset_intercept/slope/t_min/t_max выставляются в jtty_confirm    
        # одним блоком (при offset_n >= 4) — либо все есть, либо все None    
        f0i = s.f0 + d['offset_intercept'] \
            if d.get('offset_intercept') is not None else s.f0    
        slope = d.get('offset_slope') or 0.0  
        return {'track_id': s.track_id, 'f0': s.f0,  
                'f0_initial': f0i,  
                'f0_start': s.f0 + d['offset_intercept']  
                    + slope * d['offset_t_min']  
                    if d.get('offset_t_min') is not None else f0i,  
                'f0_end': s.f0 + d['offset_intercept']  
                    + slope * d['offset_t_max']  
                    if d.get('offset_t_max') is not None else f0i,  
                'n_unique': d['n_unique'], 'diag': d}  
  
    def _check_timeout(self, s, now_s):  
        if s.last_hit_s is None:  
            idle = now_s - s.assigned_s  
        else:  
            idle = now_s - s.last_hit_s  
        if idle > self.timeout_s and \
                now_s - s.assigned_s > self.min_hold_s:  
            logger.emit('JTTY_PROBE_TIMEOUT', track=s.track_id,  
                        f0=s.f0)  
            s.release()  
  
    def _track_slots(self, track_id):  
        return sum(1 for s in self.slots if s.track_id == track_id)  
  
    def _has(self, track_id, f0_hz):  
        return any(s.track_id == track_id and s.f0 == f0_hz  
                   for s in self.slots)  
  
    def _free_slot(self):  
        for s in self.slots:  
            if s.state == FREE:  
                return s  
        return None  

    def _evictable(self, new_snr, now_s):    
        """Слабейший PROBING-слот, который можно вытеснить:    
        snr ниже нового трека и min_hold истёк.    
        SYNC_CONFIRMED не вытесняется."""    
        cands = [s for s in self.slots    
                 if s.state == PROBING    
                 and s.snr < new_snr    
                 and now_s - s.assigned_s > self.min_hold_s]    
        return min(cands, key=lambda s: s.snr) if cands else None    

    def close(self):  
        for s in self.slots:  
            s.release()
