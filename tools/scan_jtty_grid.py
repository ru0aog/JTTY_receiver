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
            # hits_detail победившей точки — для confirm-ступени;    
            # confirm работает по истории одной точки, не объединённой    
            'hits_detail': best.get('hits_detail', []),    
        })    
    out.sort(key=lambda c: c['f0'])  
    return out  

def confirm_candidate(cand, min_hits, frame_period, timing_tol, offset_mad):    
    """Подтверждение кандидата по hits_detail победившей точки.    
    Чистая функция: не знает про WAV/декодер, не мутирует вход.    
    Критерии (детерминированный приоритет отказа):    
      1. insufficient_hits — hits < min_hits    
      2. timing_fail — интервалы между hits не кратны периоду кадра    
         (Δt ≈ k·T ± timing_tol·T; пропуски кадров допустимы)    
      3. offset_fail — MAD валидных offsets > offset_mad    
    Недостаток валидных offsets (<2) — не отказ: критерий    
    пропускается (insufficient_data).    
    Возвращает (confirmed: bool, reject_reason: str|None)."""    
    hits = cand.get('hits_detail', [])    
    if len(hits) < min_hits:    
        return False, 'insufficient_hits'    
    
    # timing: дедупликация — hits ближе половины периода считаем      
    # повторной детекцией одного кадра и сливаем; затем каждый      
    # интервал должен быть кратен периоду (Δt ≈ k·T ± tol·T)      
    ts = sorted(h['t'] for h in hits)      
    ts = [t for i, t in enumerate(ts)      
          if i == 0 or t - ts[i - 1] > 0.5 * frame_period]      
    for dt in (b - a for a, b in zip(ts, ts[1:])):      
        k = dt / frame_period      
        if abs(k - round(k)) > timing_tol:      
            return False, 'timing_fail'      
    
    # offset: MAD по валидным оценкам; <2 значений — пропуск    
    offs = [h['offset'] for h in hits if h['offset_ok']    
            and h['offset'] is not None]    
    if len(offs) >= 2:    
        med = float(np.median(offs))    
        mad = float(np.median([abs(o - med) for o in offs]))    
        if mad > offset_mad:    
            return False, 'offset_fail'    
    
    return True, None    
  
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
                # собираем всегда — нужен для confirm-ступени;      
                # в JSON попадает только при --diag      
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
            # всегда — нужен confirm-ступени через group_candidates;      
            # из JSON удаляется ниже, если не --diag      
            'hits_detail': hits_detail,      
        }      
        grid.append(entry)      
    
    detected = group_candidates(grid, step, min_hits, f0_base)    
    
    # confirm-ступень: кандидаты без подтверждения остаются    
    # в выводе с confirmed=false и причиной отказа    
    c_min_hits = getattr(config, 'CONFIRM_JTTY_MIN_HITS', 3)    
    c_period = getattr(config, 'CONFIRM_JTTY_BEACON_PERIOD', 2.5)      
    c_tol = getattr(config, 'CONFIRM_JTTY_TIMING_TOL', 0.35)    
    c_mad = getattr(config, 'CONFIRM_JTTY_OFFSET_MAD', 2.0)    
    for c in detected:      
        ok, reason = confirm_candidate(      
            c, c_min_hits, c_period, c_tol, c_mad)      
        c['confirmed'] = ok      
        c['reject_reason'] = reason      
        # диагностика confirm: фактические значения критериев      
        hd = c.get('hits_detail', [])      
        ts = sorted(h['t'] for h in hd)      
        c['confirm_n_hits'] = len(hd)      
        c['confirm_dts'] = [round(b - a, 3)      
                            for a, b in zip(ts, ts[1:])]      
        offs = [h['offset'] for h in hd      
                if h['offset_ok'] and h['offset'] is not None]      
        c['confirm_offsets'] = [round(o, 2) for o in offs]      
        c.pop('hits_detail', None)   # служебное поле, в JSON не нужно      
    
    if not diag:      
        for e in grid:      
            e.pop('hits_detail', None)      
      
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
