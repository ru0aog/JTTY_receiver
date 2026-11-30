#!/usr/bin/env python3  
# tools/scan_jtty_grid.py — офлайн-сканер сетки f0 для JTTY.  
# Один WAV -> проба на каждой точке сетки -> группировка соседних  
# обнаружений -> JSON с кандидатами. Полный декод не запускается.  
# Использование:  
#   python tools/scan_jtty_grid.py tools/jtty_snr-15.wav --f0 953.125  
import sys, os, argparse, json  
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
  
import numpy as np  
import config  
from diagnostics import logger  
from run_offline import read_wav  
from decoders.jtty_decoder import JttyDecoder  
  
  
def group_candidates(grid_results, step, min_hits, f0_base):  
    """Чистая функция группировки: фильтр по min_hits -> сортировка  
    по f0 -> слияние соседних активных точек (разрыв <= step) ->  
    выбор победителя в каждой группе.  
    Не суммирует hits, не мутирует вход, не знает про WAV/декодер.  
    Возвращает список кандидатов, отсортированный по f0."""  
    active = [r for r in grid_results if r['probe_hits'] >= min_hits]  
    active.sort(key=lambda r: r['f0'])  
  
    groups, cur = [], []  
    for r in active:  
        if cur and r['f0'] - cur[-1]['f0'] > step:  
            groups.append(cur)  
            cur = []  
        cur.append(r)  
    if cur:  
        groups.append(cur)  
  
    def rank(r):  
        om = r['offset_med']  
        return (-r['probe_hits'],  
                abs(om) if om is not None else float('inf'),  
                abs(r['f0'] - f0_base),  
                r['f0'])  
  
    out = []  
    for g in groups:  
        best = min(g, key=rank)  
        om = best['offset_med']  
        out.append({  
            'f0': best['f0'],  
            'probe_hits': best['probe_hits'],  
            'offset_med': om,  
            'f0_est': (best['f0'] + om) if om is not None else None,  
            'group_f0s': [r['f0'] for r in g],  
        })  
    out.sort(key=lambda c: c['f0'])  
    return out  
  
  
def scan(path, f0_base, diag=False):    
    x = read_wav(path)          # уже моно и ресемплировано до config.FS    
    fs = config.FS    
    steps = getattr(config, 'PROBE_JTTY_F0_STEPS', [-16, -8, 0, 8, 16])    
    min_hits = getattr(config, 'PROBE_JTTY_MIN_HITS', 1)    
    step = min(abs(b - a) for a, b in    
               zip(sorted(steps), sorted(steps)[1:])) if len(steps) > 1 else 8    
    
    grid = []    
    for s in steps:    
        f = f0_base + s    
        dec = JttyDecoder(f0_hz=f, input_rate=fs, probe_only=True)    
        hits, offsets, first_s = 0, [], None    
        hits_detail = []    
        for i in range(0, len(x) - config.BLOCK + 1, config.BLOCK):    
            r = dec.probe(x[i:i + config.BLOCK])    
            if r['sync']:    
                hits += 1    
                # t — секунды от начала WAV по абсолютной позиции    
                # кадра; frame_start — в единицах метрик (hop-сетка)    
                t = r['frame_start'] * dec.hop / fs    
                if first_s is None:    
                    first_s = t    
                if r['offset_ok'] and r['offset'] is not None:    
                    offsets.append(r['offset'])    
                if diag:    
                    hits_detail.append({    
                        't': t,    
                        'frame_start': r['frame_start'],    
                        'score': r.get('score'),    
                        'ssnr': r.get('ssnr'),    
                        'offset': r['offset'],    
                        'offset_ok': r['offset_ok'],    
                    })    
        dec.close()    
        entry = {    
            'f0': f,    
            'probe_hits': hits,    
            'offset_med': float(np.median(offsets)) if offsets else None,    
            'first_probe_s': first_s,    
        }    
        if diag:    
            entry['hits_detail'] = hits_detail    
        grid.append(entry)    
    
    detected = group_candidates(grid, step, min_hits, f0_base)    
    return {'file': path, 'f0_base': f0_base,    
            'grid': grid, 'detected': detected}    
  
  
if __name__ == '__main__':    
    ap = argparse.ArgumentParser()    
    ap.add_argument('wav')    
    ap.add_argument('--f0', type=float, default=config.FIXED_JTTY_F0)    
    ap.add_argument('--diag', action='store_true',    
                    help='дамп hits_detail (t, score, ssnr, offset) на точку')    
    a = ap.parse_args()    
    print(json.dumps(scan(a.wav, a.f0, diag=a.diag),    
                     ensure_ascii=False, indent=1))    
    logger.stop()    
