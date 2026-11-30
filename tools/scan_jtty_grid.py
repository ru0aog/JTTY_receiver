#!/usr/bin/env python3  
# tools/scan_jtty_grid.py — офлайн-сканер сетки f0 для JTTY.  
# Один WAV -> проба на каждой точке сетки -> группировка соседних    
# обнаружений -> sync-confirm -> полный декод (CRC-12) для    
# sync-подтверждённых кандидатов -> JSON.    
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

def unique_hit_times(hits, frame_period):  
    """Времена hits без повторных детекций одного кадра.  
    Hits ближе 0.5·frame_period друг к другу сливаются в один  
    (сравнение с последней СОХРАНЁННОЙ отметкой, не исходной).  
    Возвращает отсортированный список уникальных времён."""  
    ts = sorted(h['t'] for h in hits)  
    out = []  
    for t in ts:  
        if not out or t - out[-1] > 0.5 * frame_period:  
            out.append(t)  
    return out  

def confirm_candidate(cand, min_hits, frame_period, timing_tol, offset_mad):      
    """Подтверждение кандидата по hits_detail победившей точки.      
    Чистая функция: не знает про WAV/декодер, не мутирует вход.      
    Критерии (детерминированный приоритет отказа):      
      1. insufficient_hits — уникальных времён < min_hits      
         (повторные детекции одного кадра не считаются)      
      2. timing_fail — интервал между уникальными отметками не кратен  
         frame_period ± timing_tol (при <2 уникальных — пропускается;  
         при штатном min_hits=3 недостижимо)  
      3. offset_fail — MAD остатков offsets после линейного  
         детренда по времени > offset_mad. Пары (t, offset)  
         дедуплицируются по временным кластерам (один кадр =  
         одно измерение). При <4 точек — пропуск (insufficient_data).  
    Возвращает (confirmed, reject_reason, diag) — diag:      
    {'n_unique', 'dts', 'timing_max_err', 'offset_n', 'offset_mad'}."""      
    hits = cand.get('hits_detail', [])      
      
    # дедупликация ДО проверки min_hits: три детекции одного кадра    
    # не должны проходить как три независимых наблюдения    
    ts = unique_hit_times(hits, frame_period)        
    diag = {'n_unique': len(ts), 'dts': [],        
            'timing_max_err': None, 'offset_n': 0, 'offset_mad': None,    
            'offset_slope': None, 'offset_intercept': None,  
            'offset_t_min': None, 'offset_t_max': None}          
    if len(ts) < min_hits:      
        return False, 'insufficient_hits', diag      
      
    # timing: каждый интервал кратен периоду (Δt ≈ k·T ± tol·T);    
    # при <2 уникальных отметок интервалов нет — критерий пропускается    
    dts = [b - a for a, b in zip(ts, ts[1:])]  
    errs = [abs(dt / frame_period - round(dt / frame_period))  
            for dt in dts]  
    diag['dts'] = [round(dt, 3) for dt in dts]  
    max_err = max(errs, default=0.0)  
    diag['timing_max_err'] = round(max_err, 3)  
    if max_err > timing_tol:  
        return False, 'timing_fail', diag  
      
    # offset: MAD остатков после линейного детренда по времени.  
    # Дрейф частоты — законное поведение сигнала; шумовые offsets  
    # случайны и детренд их не упорядочит.  
    # Пары (t, offset) дедуплицируются по тем же временным кластерам,  
    # что и timing: один кадр = одно измерение offset.  
    # Тренд по реальному времени h['t'], не по номеру hit —  
    # неравномерные интервалы не искажают оценку наклона.  
    # При <4 точек аппроксимация ненадёжна — критерий пропускается.  
    pairs = []  # (t, offset) по уникальным временным кластерам  
    for h in sorted(hits, key=lambda h: h['t']):  
        if not (h['offset_ok'] and h['offset'] is not None):  
            continue  
        if pairs and h['t'] - pairs[-1][0] <= 0.5 * frame_period:  
            continue                    # тот же кадр — пропуск  
        pairs.append((h['t'], h['offset']))  
    diag['offset_n'] = len(pairs)    
    if len(pairs) >= 4:    
        tt = np.array([p[0] for p in pairs])  
        oo = np.array([p[1] for p in pairs])  
        slope, intercept = np.polyfit(tt, oo, 1)   # Гц/с; intercept при t=0  
        resid = oo - (slope * tt + intercept)    
        med = float(np.median(resid))    
        mad = float(np.median(np.abs(resid - med)))    
        diag['offset_slope'] = round(float(slope), 3)    
        diag['offset_intercept'] = round(float(intercept), 3)  
        diag['offset_t_min'] = round(float(tt.min()), 3)  
        diag['offset_t_max'] = round(float(tt.max()), 3)  
        diag['offset_mad'] = round(mad, 3)    
        if mad > offset_mad:  
            return False, 'offset_fail', diag  
  
    return True, None, diag  

def protocol_check(path, f0_hz):  
    """Полный декод WAV на f0_hz с per-frame CRC через обёртку _pop_out.  
    _pop_out вызывается на каждый process() и молча выбрасывает  
    CRC-fail элементы (text=None -> ''), поэтому чтение _out после  
    прогона невозможно — только перехват в момент извлечения.  
    Дедупликация по frame_start: один кадр = одно измерение.  
    Возвращает {'decoded_frames', 'crc_ok', 'crc_fail',  
                'first_crc_frame_start', 'last_crc_frame_start', 'texts'}."""  
    x = read_wav(path)  
    dec = JttyDecoder(f0_hz=f0_hz, input_rate=config.FS)  
    recorded = []  
    orig_pop = dec._pop_out  
    def recording_pop():  
        if dec._out:  
            recorded.append(dec._out[0])  
        return orig_pop()  
    dec._pop_out = recording_pop  
    try:  
        for i in range(0, len(x) - config.BLOCK + 1, config.BLOCK):  
            dec.process(x[i:i + config.BLOCK])  
        # дренаж worker'а — как в run_offline.py  
        dec.process(np.zeros(config.BLOCK, dtype=np.float32))  
        import time  
        t0 = time.time()  
        while not dec._frame_q.empty() and time.time() - t0 < 5.0:  
            time.sleep(0.01)  
        for _ in range(64):  
            if not dec.process(np.zeros(config.BLOCK, dtype=np.float32)):  
                break  
    finally:  
        dec.close()  
    frames = {}  
    for text, frame_start in recorded:  
        if frame_start not in frames:  
            frames[frame_start] = text  
    crc_ok = [fs_ for fs_, t in frames.items() if t]  
    return {'decoded_frames': len(frames),  
            'crc_ok': len(crc_ok),  
            'crc_fail': len(frames) - len(crc_ok),  
            'first_crc_frame_start': min(crc_ok) if crc_ok else None,  
            'last_crc_frame_start': max(crc_ok) if crc_ok else None,  
            'texts': [t for t in frames.values() if t]}  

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
        try:    
            for i in range(0, len(x) - config.BLOCK + 1, config.BLOCK):      
                r = dec.probe(x[i:i + config.BLOCK])      
                if r['sync']:      
                    hits += 1      
                    t = r['frame_start'] * dec.hop / fs      
                    if first_s is None:      
                        first_s = t      
                    if r['offset_ok'] and r['offset'] is not None:      
                        offsets.append(r['offset'])      
                    hits_detail.append({        
                        't': t,        
                        'frame_start': r['frame_start'],        
                        'score': r.get('score'),        
                        'ssnr': r.get('ssnr'),        
                        'offset': r['offset'],        
                        'offset_ok': r['offset_ok'],        
                    })        
        finally:    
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
    c_period = getattr(config, 'CONFIRM_JTTY_BEACON_PERIOD', 2.496)  
    c_tol = getattr(config, 'CONFIRM_JTTY_TIMING_TOL', 0.25)  
    c_mad = getattr(config, 'CONFIRM_JTTY_OFFSET_RESIDUAL_MAD', 2.0)  
    for c in detected:          
        ok, reason, cd = confirm_candidate(          
            c, c_min_hits, c_period, c_tol, c_mad)          
        c['sync_confirmed'] = ok          
        c['reject_reason'] = reason                
        # диагностика confirm — из того же прохода, что и проверка    
        # (единый источник: уникальные отметки, те же интервалы)    
        hd = c.get('hits_detail', [])    
        c['confirm_n_hits'] = len(hd)    
        c['confirm_n_unique'] = cd['n_unique']    
        c['confirm_dts'] = cd['dts']    
        c['confirm_timing_max_err'] = cd['timing_max_err']    
        c['confirm_offset_n'] = cd['offset_n']  
        c['confirm_offset_mad'] = cd['offset_mad']  
        c['confirm_offset_slope'] = cd['offset_slope']    
        c['confirm_offset_intercept'] = cd['offset_intercept']  
        # частоты по абсолютной модели offset(t) = intercept + slope·t:  
        # f0_initial — при t=0 (старт записи), f0_start/f0_end — на  
        # границах измеренных offsets. Для декода всего WAV — f0_initial.  
        if cd['offset_intercept'] is not None:  
            f_grid = c['f0']  
            c['f0_initial'] = round(f_grid + cd['offset_intercept'], 2)  
            c['f0_start'] = round(f_grid + cd['offset_intercept']  
                                  + cd['offset_slope'] * cd['offset_t_min'], 2)  
            c['f0_end'] = round(f_grid + cd['offset_intercept']  
                                + cd['offset_slope'] * cd['offset_t_max'], 2)  
        else:  
            c['f0_initial'] = c['f0_est']  
            c['f0_start'] = c['f0_est']  
            c['f0_end'] = c['f0_est']  
        offs = [h['offset'] for h in hd    
                if h['offset_ok'] and h['offset'] is not None]    
        c['confirm_offsets'] = [round(o, 2) for o in offs]    
        # score/ssnr статистики — диагностика для решения о    
        # score_med-критерии; порогов пока нет, только сбор    
        scores = [h['score'] for h in hd if h.get('score') is not None]    
        ssnrs = [h['ssnr'] for h in hd if h.get('ssnr') is not None]    
        if scores:    
            c['confirm_score_med'] = float(np.median(scores))    
            c['confirm_score_min'] = min(scores)    
        if ssnrs:    
            c['confirm_ssnr_med'] = round(float(np.median(ssnrs)), 2)    
            c['confirm_ssnr_min'] = round(min(ssnrs), 2)    
        c.pop('hits_detail', None)   # служебное поле, в JSON не нужно      
  
        # protocol-ступень: полный декод только для sync_confirmed.  
        # null-семантика: не проверено != проверено и отклонено.  
        c['protocol_confirmed'] = None  
        c['protocol_reject_reason'] = None  
        c['decoded_frames'] = None  
        c['crc_ok'] = None  
        c['text'] = None  
        if ok and c['f0_initial'] is not None:  
            try:  
                pr = protocol_check(path, c['f0_initial'])  
                c['decoded_frames'] = pr['decoded_frames']  
                c['crc_ok'] = pr['crc_ok']  
                c['text'] = ''.join(pr['texts']) or None  
                if pr['crc_ok'] >= 2:  
                    c['protocol_confirmed'] = True  
                elif pr['crc_ok'] == 1:  
                    c['protocol_confirmed'] = False  
                    c['protocol_reject_reason'] = 'protocol_weak'  
                elif pr['decoded_frames'] > 0:  
                    c['protocol_confirmed'] = False  
                    c['protocol_reject_reason'] = 'protocol_fail'  
                else:  
                    c['protocol_confirmed'] = False  
                    c['protocol_reject_reason'] = 'no_frames'  
            except Exception:  
                c['protocol_confirmed'] = False  
                c['protocol_reject_reason'] = 'decoder_error'  
    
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
