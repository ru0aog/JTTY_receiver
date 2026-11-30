#!/usr/bin/env python3  
# tools/test_probe_manager.py — unit-тесты JttyProbeManager.  
import sys, os  
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
import numpy as np  
import config  
from decoders.jtty_probe_manager import JttyProbeManager, FREE, PROBING, SYNC_CONFIRMED  
  
  
class FakeDec:  
    hop = 64  
    def __init__(self):  
        self.answers = []  
    def probe(self, samples):  
        return self.answers.pop(0) if self.answers else {'sync': False}  
    def close(self):  
        pass  
  
  
def _slot(m, track_id):  
    return next(s for s in m.slots if s.track_id == track_id)  
  
  
def _busy(m):  
    return sum(1 for s in m.slots if s.state != FREE)  
  
  
def test_probe_budget():  
    m = JttyProbeManager(max_probes=2, per_track=5)  
    assert m.assign(1, 950.0, 0.0)  
    assert m.assign(2, 960.0, 0.0)  
    assert not m.assign(3, 970.0, 0.0)          # бюджет исчерпан  
  
  
def test_per_track_limit():  
    m = JttyProbeManager(max_probes=8, per_track=2)  
    assert m.assign(1, 950.0, 0.0)  
    assert m.assign(1, 960.0, 0.0)  
    assert not m.assign(1, 970.0, 0.0)          # лимит на трек  
  
  
def test_duplicate_assignment():  
    m = JttyProbeManager()  
    assert m.assign(1, 950.0, 0.0)  
    assert not m.assign(1, 950.0, 0.0)          # дубликат отклонён  
    assert _busy(m) == 1  
  
  
def test_release_track():  
    m = JttyProbeManager()  
    m.assign(1, 950.0, 0.0); m.assign(1, 960.0, 0.0); m.assign(2, 970.0, 0.0)  
    m.release_track(1)  
    assert _busy(m) == 1  
    assert _slot(m, 2).state == PROBING  
  
  
def test_timeout():  
    m = JttyProbeManager(timeout_s=10.0)  
    m.assign(1, 950.0, 0.0)  
    s = _slot(m, 1)  
    s.dec = FakeDec()                            # не гонять реальный DSP  
    m.feed(np.zeros(512, np.float32), sample_start=0, now_s=11.0)  
    assert s.state == FREE                       # слот освобождён  
  
  
def test_min_hold():  
    m = JttyProbeManager(timeout_s=10.0, min_hold_s=5.0)  
    m.assign(1, 950.0, 0.0)  
    s = _slot(m, 1)  
    s.dec = FakeDec()  
    m.feed(np.zeros(512, np.float32), sample_start=0, now_s=11.0)    
    assert s.state == FREE      # idle > timeout и hold истёк (11 > 5)    
    # обратный случай: hold ещё действует — слот удерживается    
    m2 = JttyProbeManager(timeout_s=10.0, min_hold_s=20.0)  
    m2.assign(1, 950.0, 0.0)  
    s2 = _slot(m2, 1)  
    s2.dec = FakeDec()  
    m2.feed(np.zeros(512, np.float32), sample_start=0, now_s=11.0)  
    assert s2.state == PROBING                   # hold удержал  
  
  
def test_absolute_hit_time():  
    m = JttyProbeManager()  
    m.assign(1, 950.0, 0.0)  
    s = _slot(m, 1)  
    s.dec = FakeDec()  
    s.dec.answers = [{'sync': True, 'frame_start': 10,  
                      'score': 9, 'ssnr': 5.0, 'offset': 1.0}]  
    m.feed(np.zeros(512, np.float32), sample_start=1000, now_s=1.0)  
    expected = (1000 + 10 * 64) / config.FS  
    assert abs(s.hits[0]['t'] - expected) < 1e-9  
  
  
def test_confirmed_once():  
    m = JttyProbeManager()  
    m.assign(1, 950.0, 0.0)  
    s = _slot(m, 1)  
    s.dec = FakeDec()  
    period = getattr(config, 'CONFIRM_JTTY_BEACON_PERIOD', 2.496)    
    confirmed = []  
    for i in range(3):  
        s.dec.answers = [{'sync': True,  
                          'frame_start': int(i * period * config.FS / s.dec.hop),  
                          'score': 9, 'ssnr': 5.0, 'offset': 1.0}]  
        confirmed += m.feed(np.zeros(512, np.float32),  
                            sample_start=0, now_s=i * period)  
    assert len(confirmed) == 1  
    assert s.state == SYNC_CONFIRMED  
    # повторный feed не выдаёт кандидата снова  
    s.dec.answers = [{'sync': True, 'frame_start': 99999,  
                      'score': 9, 'ssnr': 5.0, 'offset': 1.0}]  
    assert m.feed(np.zeros(512, np.float32), sample_start=0, now_s=9.0) == []  
  
  
def test_decoder_recreated():  
    m = JttyProbeManager()  
    m.assign(1, 950.0, 0.0)  
    s = _slot(m, 1)  
    d1 = s.dec  
    m.release_track(1)  
    assert m.assign(2, 950.0, 0.0)  
    assert s.dec is not d1                       # новый экземпляр в том же слоте  
  
  
def test_hit_history_limit():  
    m = JttyProbeManager()  
    m.assign(1, 950.0, 0.0)  
    s = _slot(m, 1)  
    s.dec = FakeDec()  
    limit = getattr(config, 'MAX_PROBE_HITS', 32)  
    for i in range(limit + 5):  
        s.dec.answers = [{'sync': True, 'frame_start': i * 100,  
                          'score': 9, 'ssnr': 5.0, 'offset': 1.0}]  
        m.feed(np.zeros(512, np.float32), sample_start=0, now_s=float(i))  
    assert len(s.hits) <= limit  
  
  
if __name__ == '__main__':  
    test_probe_budget(); test_per_track_limit(); test_duplicate_assignment()  
    test_release_track(); test_timeout(); test_min_hold()  
    test_absolute_hit_time(); test_confirmed_once()  
    test_decoder_recreated(); test_hit_history_limit()  
    print('test_probe_manager: OK')
