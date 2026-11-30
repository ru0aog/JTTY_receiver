# decoders/jtty_confirm.py — критерии sync-подтверждения JTTY-кандидата.  
# Общая реализация для офлайн-сканера (tools/scan_jtty_grid.py) и  
# живого автодетектора (probe manager, коммит 7B).  
# Семантика: sync_confirmed=true = «статистически подтверждённая  
# последовательность sync с согласованной частотой (включая линейный  
# дрейф)», НЕ «достоверный JTTY» — для этого protocol confirmation.  
import numpy as np  
  
  
def unique_hit_times(hits, frame_period):  
    """Времена hits без повторных детекций одного кадра.  
    Hits ближе 0.5·frame_period друг к другу сливаются в один  
    (сравнение с последней СОХРАНЁННОЙ отметкой, не исходной).  
    Возвращает отсортированный список уникальных времён."""  
    out = []  
    for t in sorted(h['t'] for h in hits):  
        if not out or t - out[-1] > 0.5 * frame_period:  
            out.append(t)  
    return out  
  
  
def confirm_candidate(hits, min_hits, frame_period, timing_tol, offset_mad):  
    """Подтверждение кандидата по hits_detail победившей точки.  
    Чистая функция: не знает про WAV/декодер, не мутирует вход.  
    Критерии (детерминированный приоритет отказа):  
      1. insufficient_hits — уникальных времён < min_hits  
      2. timing_fail — интервал между уникальными hits не кратен  
         frame_period ± timing_tol (доля)  
      3. offset_fail — MAD остатков offsets после линейного детренда  
         по времени > offset_mad (пропуск при <4 точек)  
    Возвращает (confirmed, reject_reason, diag)."""  
    if len(hits) < min_hits:  
        return False, 'insufficient_hits', {'n_unique': 0, 'dts': [],  
            'timing_max_err': None, 'offset_n': 0, 'offset_mad': None,  
            'offset_slope': None, 'offset_intercept': None,  
            'offset_t_min': None, 'offset_t_max': None}  
  
    ts = unique_hit_times(hits, frame_period)  
    diag = {'n_unique': len(ts), 'dts': [],  
            'timing_max_err': None, 'offset_n': 0, 'offset_mad': None,  
            'offset_slope': None, 'offset_intercept': None,  
            'offset_t_min': None, 'offset_t_max': None}  
    if len(ts) < min_hits:  
        return False, 'insufficient_hits', diag  
  
    # timing: интервалы кратны frame_period ± timing_tol  
    dts = [b - a for a, b in zip(ts, ts[1:])]  
    errs = [abs(dt / frame_period - round(dt / frame_period))  
            for dt in dts]  
    diag['dts'] = [round(dt, 3) for dt in dts]  
    diag['timing_max_err'] = round(max(errs), 3)  
    if max(errs) > timing_tol:  
        return False, 'timing_fail', diag  
  
    # offset: MAD остатков после линейного детренда по времени.  
    # Пары (t, offset) дедуплицируются по тем же временным кластерам,  
    # что и timing — один кадр = одно измерение offset.  
    pairs = []  
    for h in sorted(hits, key=lambda h: h['t']):  
        if h['offset'] is None:  
            continue  
        if pairs and h['t'] - pairs[-1][0] <= 0.5 * frame_period:  
            continue  
        pairs.append((h['t'], h['offset']))  
    diag['offset_n'] = len(pairs)  
    if len(pairs) >= 4:  
        tt = np.array([p[0] for p in pairs])  
        oo = np.array([p[1] for p in pairs])  
        slope, intercept = np.polyfit(tt, oo, 1)  
        resid = oo - (slope * tt + intercept)  
        mad = float(np.median(np.abs(resid - np.median(resid))))  
        diag['offset_mad'] = round(mad, 3)  
        diag['offset_slope'] = round(float(slope), 3)  
        diag['offset_intercept'] = round(float(intercept), 3)  
        diag['offset_t_min'] = round(float(tt.min()), 3)  
        diag['offset_t_max'] = round(float(tt.max()), 3)  
        if mad > offset_mad:  
            return False, 'offset_fail', diag  
    return True, None, diag
