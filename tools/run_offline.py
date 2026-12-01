#!/usr/bin/env python3  
# tools/run_offline.py — офлайн-прогон WAV через декодер без UI.  
# Метрики: декодировано кадров/символов, тексты, df, время до первого декода.  
# Использование:  
#   python tools/run_offline.py tools/jtty_snr-15.wav --mode jtty --f0 953.125  
#   python tools/run_offline.py tools/rtty.wav --mode rtty --mark 1090 --space 906 --rus  
#   python tools/run_offline.py tools/cw.wav --mode cw --freq 800  
import sys, os, argparse, json  
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
  
import numpy as np  
import soundfile as sf  
import config  
from diagnostics import logger  
  
  
def read_wav(path):  
    x, fr = sf.read(path, dtype='float32', always_2d=True)  
    x = x[:, 0]  
    if fr != config.FS:  
        n_out = int(len(x) * config.FS / fr)  
        x = np.interp(np.linspace(0, len(x) - 1, n_out),  
                      np.arange(len(x)), x).astype(np.float32)  
    return x  

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    
  
def count_log_events(log_path=os.path.join(_REPO_ROOT, 'tools', 'jtty_rx.log')):    
    """Считает JTTY-события из лога diagnostics.logger (JSON-строки)."""    
    frames = crc_fail = sync_hits = 0    
    try:    
        with open(log_path, encoding='utf-8') as f:    
            for line in f:    
                if '"JTTY_DECODE"' in line:    
                    frames += 1    
                elif '"JTTY_CRC_FAIL"' in line:    
                    crc_fail += 1    
                elif '"JTTY_SYNC_HIT"' in line:    
                    sync_hits += 1    
    except OSError:    
        pass    
    return frames, crc_fail, sync_hits    

def run(path, mode, **kw):    
    x = read_wav(path)    
    dur = len(x) / config.FS    
    # снимок счётчиков лога до прогона — считаем только события этого файла    
    f0_, c0_, s0_ = count_log_events() if mode == 'jtty' else (0, 0, 0)    
  
    if mode == 'jtty':    
        from decoders.jtty_decoder import JttyDecoder    
        dec = JttyDecoder(kw.get('f0') or config.FIXED_JTTY_F0,    
                          probe_only=kw.get('probe', False))    
    elif mode == 'rtty':  
        from decoders.rtty_decoder import RttyDecoder  
        dec = RttyDecoder(kw.get('mark') or config.FIXED_MARK,    
                          kw.get('space') or config.FIXED_SPACE,    
                          rus=kw.get('rus', getattr(config, 'RTTY_RUS', False)))    
    elif mode == 'cw':    
        from decoders.cw_decoder import CwDecoder    
        dec = CwDecoder(kw.get('freq') or config.FIXED_FREQ)    
    else:  
        raise ValueError(mode)  
  
    texts, first_decode_t = [], None    
    probe_hits, probe_offsets, first_probe_t = 0, [], None    
    t = 0.0    
    for off in range(0, len(x) - config.BLOCK + 1, config.BLOCK):    
        blk = x[off:off + config.BLOCK]    
        t = off / config.FS    
        if mode == 'jtty' and kw.get('probe'):    
            r = dec.probe(blk)    
            if r['sync']:    
                probe_hits += 1    
                if r['offset_ok']:    
                    probe_offsets.append(r['offset'])    
                if first_probe_t is None:    
                    # время старта кадра, не момент детекции    
                    first_probe_t = r['frame_start'] * dec.hop / config.FS    
            continue    
        out = dec.process(blk) if mode == 'jtty' else dec.feed(blk)      
        if out:    
            if first_decode_t is None:    
                first_decode_t = t    
            texts.append((round(t, 2), out))    
  
    if mode == 'jtty' and kw.get('probe'):  
        # добивка хвоста через probe — последний кадр может достроиться  
        r = dec.probe(np.zeros(config.BLOCK, dtype=np.float32))  
        if r['sync']:  
            probe_hits += 1  
            if r['offset_ok']:  
                probe_offsets.append(r['offset'])  
            if first_probe_t is None:  
                first_probe_t = r['frame_start'] * dec.hop / config.FS  
    elif mode == 'jtty':            
        import time          
        # добиваем хвост нулевым блоком — _find_sync видит последний кадр          
        out = dec.process(np.zeros(config.BLOCK, dtype=np.float32))            
        if out:          
            if first_decode_t is None:        
                first_decode_t = t        
            texts.append((round(t, 2), out))        
        # дренаж: ждём пока worker разберёт _frame_q И закончит текущий    
        # кадр (он мог забрать его из очереди, но ещё не положить в _out).    
        # Критерий простоя: два подряд пустых process() с паузой.    
        deadline = time.time() + 30.0        
        idle = 0    
        while time.time() < deadline:    
            if not dec._frame_q.empty():    
                idle = 0    
                time.sleep(0.2)    
                continue    
            out = dec.process(np.zeros(config.BLOCK, dtype=np.float32))    
            if out:    
                idle = 0    
                if first_decode_t is None:    
                    first_decode_t = t    
                texts.append((round(t, 2), out))    
                continue    
            idle += 1    
            if idle >= 3:          # ~0.6 с тишины: очередь пуста, _out пуст    
                break    
            time.sleep(0.2)    
    
    if hasattr(dec, 'close'):    
        dec.close()    
  
    res = {    
        'file': path, 'mode': mode, 'dur_s': round(dur, 1),    
        'first_decode_s': first_decode_t,    
        'n_outputs': len(texts),    
        'text': ''.join(o for _, o in texts),    
        'outputs': texts,    
    }    
    if mode == 'jtty' and kw.get('probe'):    
        res['probe_hits'] = probe_hits    
        res['first_probe_s'] = (round(first_probe_t, 2)    
                                if first_probe_t is not None else None)    
        res['offsets'] = [round(o, 2) for o in probe_offsets]    
    elif mode == 'jtty':      
        f1_, c1_, s1_ = count_log_events()      
        res['frames_decoded'] = f1_ - f0_   # CRC-валидные кадры — метрика карты      
        res['crc_fail'] = c1_ - c0_      
        res['sync_hits'] = s1_ - s0_      
    return res      
  
  
if __name__ == '__main__':  
    ap = argparse.ArgumentParser()  
    ap.add_argument('wav')  
    ap.add_argument('--mode', required=True, choices=['jtty', 'rtty', 'cw'])  
    ap.add_argument('--f0', type=float)  
    ap.add_argument('--mark', type=float)  
    ap.add_argument('--space', type=float)  
    ap.add_argument('--freq', type=float)  
    ap.add_argument('--rus', action='store_true')    
    ap.add_argument('--probe', action='store_true',    
                    help='jtty: только sync+offset, без WAVA/CRC')    
    ap.add_argument('--json', action='store_true', help='полный JSON с outputs')    
    a = ap.parse_args()    
    
    r = run(a.wav, a.mode, f0=a.f0, mark=a.mark, space=a.space,    
            freq=a.freq, rus=a.rus, probe=a.probe)    
    if not a.json:  
        r.pop('outputs')  
    print(json.dumps(r, ensure_ascii=False, indent=1))  
    logger.stop()  
