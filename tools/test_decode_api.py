#!/usr/bin/env python3  
# tools/test_decode_api.py — изолированный тест API полного JttyDecoder.  
# Проверяет контракт обёртки _pop_out: per-frame CRC без изменения  
# decoders/jtty_decoder.py. Сверка с count_log_events (JTTY_DECODE /  
# JTTY_CRC_FAIL) — теми же счётчиками, что у run_offline.py.  
# Использование:  
#   python tools/test_decode_api.py tools/jtty_snr-15.wav --f0 953.125  
import sys, os, argparse, json, time  
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
  
import numpy as np  
import config  
from diagnostics import logger  
from run_offline import read_wav, count_log_events  
from decoders.jtty_decoder import JttyDecoder  
  
  
def run(path, f0):  
    x = read_wav(path)  
    f0_, c0_, _ = count_log_events()   # снимок до прогона  
  
    dec = JttyDecoder(f0, probe_only=False)  
  
    # --- обёртка _pop_out: фиксируем извлекаемый элемент ДО popleft ---  
    recorded = []  
    orig_pop = dec._pop_out  
    def recording_pop():  
        if dec._out:  
            recorded.append(dec._out[0])   # (text, frame_start); text=None = CRC fail  
        return orig_pop()  
    dec._pop_out = recording_pop  
    # ------------------------------------------------------------------  
  
    try:  
        for off in range(0, len(x) - config.BLOCK + 1, config.BLOCK):  
            dec.process(x[off:off + config.BLOCK])  
        # добивка хвоста — как в run_offline.py  
        dec.process(np.zeros(config.BLOCK, dtype=np.float32))  
        # дренаж worker'а (офлайн быстрее реального времени)  
        deadline = time.time() + 30.0  
        while not dec._frame_q.empty() and time.time() < deadline:  
            time.sleep(0.2)  
        # забираем остаток _out — каждый вызов идёт через обёртку  
        while dec.process(np.zeros(config.BLOCK, dtype=np.float32)):  
            pass  
    finally:  
        dec.close()  
  
    # дедупликация по frame_start: один кадр = одно измерение  
    frames = {}  
    for text, frame_start in recorded:  
        if frame_start not in frames:  
            frames[frame_start] = text  
    crc_ok_starts = sorted(s for s, t in frames.items() if t is not None)  
  
    f1_, c1_, _ = count_log_events()  
    log_decoded, log_crc_fail = f1_ - f0_, c1_ - c0_  
  
    return {  
        'file': path, 'f0': f0,  
        'recorded_total': len(recorded),  
        'decoded_frames': len(frames),          # уникальные кадры (OK + fail)  
        'crc_ok': len(crc_ok_starts),  
        'crc_fail': sum(1 for t in frames.values() if t is None),  
        'first_crc_frame_start': crc_ok_starts[0] if crc_ok_starts else None,  
        'last_crc_frame_start': crc_ok_starts[-1] if crc_ok_starts else None,  
        'log_frames_decoded': log_decoded,      # JTTY_DECODE из лога  
        'log_crc_fail': log_crc_fail,           # JTTY_CRC_FAIL из лога  
        'match': len(crc_ok_starts) == log_decoded,  
    }  
  
  
if __name__ == '__main__':  
    ap = argparse.ArgumentParser()  
    ap.add_argument('wav')  
    ap.add_argument('--f0', type=float, default=config.FIXED_JTTY_F0)  
    a = ap.parse_args()  
    print(json.dumps(run(a.wav, a.f0), ensure_ascii=False, indent=1))  
    logger.stop()  
