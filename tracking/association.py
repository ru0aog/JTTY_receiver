# tracking/association.py — сопоставление кандидатов и треков.  
# Hard gate: по центру ИЛИ по перекрытию полос (фрагменты одного сигнала —  
# юбка сильного CW — могут иметь центры дальше ASSOC_GATE_HZ).  
# Затем стоимость C = w_f*D_f + w_b*D_b + w_s*D_s,  
# жадное назначение по возрастанию стоимости.  
import config  
  
def _cost(track, cand):  
    df = abs(track.center_hz - cand.center_hz)  
    # перекрытие полос трека и кандидата  
    t_lo = track.center_hz - track.bandwidth_hz / 2  
    t_hi = track.center_hz + track.bandwidth_hz / 2  
    c_lo = cand.center_hz - cand.bandwidth_hz / 2  
    c_hi = cand.center_hz + cand.bandwidth_hz / 2  
    overlap = min(t_hi, c_hi) - max(t_lo, c_lo)  
    if df > config.ASSOC_GATE_HZ and overlap <= 0:   # hard gate  
        return None  
    # при перекрытии полос частотная составляющая зануляется:  
    # центроид широкой области гуляет с ключением сигнала.  
    # без перекрытия — честное расстояние по центрам.  
    d_f = (0.0 if overlap > 0 else df) / config.ASSOC_GATE_HZ  
    bw = max(track.bandwidth_hz, 1.0)  
    d_b = abs(track.bandwidth_hz - cand.bandwidth_hz) / bw  
    d_s = abs(track.snr_db - cand.snr_db) / 30.0     # 30 дБ — шкала SNR  
    c = (config.ASSOC_W_FREQ * d_f +  
         config.ASSOC_W_BW * d_b +  
         config.ASSOC_W_SNR * d_s)  
    return c if c <= config.ASSOC_MAX_COST else None  
  
def associate(tracks, candidates):  
    """-> (pairs[(track, cand)], unmatched_cands, unmatched_tracks)."""  
    pairs_all = []  
    for ti, t in enumerate(tracks):  
        for ci, c in enumerate(candidates):  
            cost = _cost(t, c)  
            if cost is not None:  
                pairs_all.append((cost, ti, ci))  
    pairs_all.sort(key=lambda x: x[0])  
    used_t, used_c, pairs = set(), set(), []  
    for cost, ti, ci in pairs_all:  
        if ti in used_t or ci in used_c:  
            continue  
        used_t.add(ti); used_c.add(ci)  
        pairs.append((tracks[ti], candidates[ci]))  
    unmatched_c = [c for i, c in enumerate(candidates) if i not in used_c]  
    unmatched_t = [t for i, t in enumerate(tracks) if i not in used_t]  
    return pairs, unmatched_c, unmatched_t  