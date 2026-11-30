#!/usr/bin/env python3  
# tools/test_probe_manager.py — unit-тесты JttyProbeManager.  
import sys, os  
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
import config  
from decoders.jtty_probe_manager import JttyProbeManager, MAX_PROBE_HITS  
import decoders.jtty_probe_manager as pm  
  
  
class FakeDec:  
    """Заглушка JttyDecoder: hop и probe() с заданными sync-ответами."""  
    hop = 64  
    def __init__(self, f0_hz=0.0, probe_only=True):  
        self.f0_hz = f0_hz  
        self.answers = []          # очередь dict'ов probe()  
    def probe(self, samples):  
        if self.answers:  
            return self.answers.pop(0)  
        return {'sync': False}  
    def close(self):  
        pass  
  
  
def make_manager(**kw):  
    return JttyProbeManager(**kw)  
  
  
def test_probe_budget():  
    m = make_manager(max_probes=2, per_track=5)  
    assert m.assign(1, 950.0) is not None  
    assert m.assign(2, 960.0) is not None  
    assert m.assign(3, 970.0) is None          # бюджет исчерпан  
  
  
def test_per_track_limit():  
    m = make_manager(max_probes=8, per_track=2)  
    assert m.assign(1, 950.0) is not None  
    assert m.assign(1, 960.0) is not None  
    assert m.assign(1, 970.0) is None          # лимит на трек  
  
  
def test_duplicate_assignment():  
    m = make_manager()  
    s1 = m.assign(1, 950.0)  
    s2 = m.assign(1, 950.0)  
    assert s1 is s2                            # дубликат не создан  
  
  
def test_release_track():  
    m = make_manager()  
    m.assign(1, 950.0); m.assign(1, 960.0); m.assign(2, 970.0)  
    m.release_track(1)  
    assert len(m.slots) == 1  
    assert m.slots[0].track_id == 2  
  
  
def test_timeout():  
    m = make_manager(timeout_s=10.0)  
    s = m.assign(1, 950.0)  
    s.assigned_s = 0.0  
    m.feed(b'\x00' * 512, sample_start=0, now_s=11.0)   # idle > timeout  
    assert len(m.slots) == 0  
  
  
def test_min_hold():  
    m = make_manager(max_probes=1, min_hold_s=5.0)  
    s = m.assign(1, 950.0)  
    s.assigned_s = 0.0  
    # новый трек с высоким SNR не должен вытеснить до hold  
    assert m.assign(2, 960.0, snr=99.0) is None  
  
  
def test_absolute_hit_time():  
    m = make_manager()  
    s = m.assign(1, 950.0)  
    s.dec = FakeDec()  
    s.dec.answers = [{'sync': True, 'frame_start': 10,  
                      'score': 9, 'ssnr': 5.0, 'offset': 1.0}]  
    s.origin_sample = 1000  
    m.feed(b'\x00' * 512, sample_start=1000, now_s=1.0)  
    expected = (1000 + 10 * 64) / config.FS  
    assert abs(s.hits[0]['t'] - expected) < 1e-9  
  
  
def test_confirmed_once():  
    m = make_manager()  
    s = m.assign(1, 950.0)  
    s.dec = FakeDec()  
    s.origin_sample = 0  
    # 3 hits с периодом BEACON_PERIOD -> sync_confirmed  
    period = config.BEACON_PERIOD  
    for i in range(3):  
        s.dec.answers = [{'sync': True,  
                          'frame_start': int(i * period * config.FS / s.dec.hop),  
                          'score': 9, 'ssnr': 5.0, 'offset': 1.0}]  
        m.feed(b'\x00' * 512, sample_start=0, now_s=i * period)  
    cands = m.pop_candidates()  
    assert len(cands) == 1  
    assert m.pop_candidates() == []            # выдаётся один раз  
  
  
def test_decoder_recreated():  
    m = make_manager()  
    s1 = m.assign(1, 950.0)  
    d1 = s1.dec  
    m.release_track(1)  
    s2 = m.assign(2, 950.0)  
    assert s2.dec is not d1                    # новый экземпляр  
  
  
def test_hit_history_limit():  
    m = make_manager()  
    s = m.assign(1, 950.0)  
    s.dec = FakeDec()  
    s.origin_sample = 0  
    for i in range(MAX_PROBE_HITS + 5):  
        s.dec.answers = [{'sync': True, 'frame_start': i * 100,  
                          'score': 9, 'ssnr': 5.0, 'offset': 1.0}]  
        m.feed(b'\x00' * 512, sample_start=0, now_s=float(i))  
    assert len(s.hits) <= MAX_PROBE_HITS  
  
  
if __name__ == '__main__':  
    test_probe_budget(); test_per_track_limit(); test_duplicate_assignment()  
    test_release_track(); test_timeout(); test_min_hold()  
    test_absolute_hit_time(); test_confirmed_once()  
    test_decoder_recreated(); test_hit_history_limit()  
    print('test_probe_manager: OK')
