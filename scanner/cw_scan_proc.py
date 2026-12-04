# scanner/cw_scan_proc.py — worker-процесс CW band-сканера (v2).  
# Зеркалирует scanner/jtty_scan_proc.py: кольцевой буфер, gap-detect,  
# дедуп по частоте, heartbeat. Отличия:  
#   - hit засчитывается по НОВЫМ импульсам CW (seen_pulses по  
#     абсолютным индексам начала ON-сегментов), а не по повторным  
#     подтверждениям перекрывающихся окон;  
#   - candidate_state с раздельными last_seen (спектр) и  
#     last_activity (keying) — heartbeat продлевает только keying;  
#   - все сравнения времени — в абсолютных индексах отсчётов,  
#     секунды только для диагностики;  
#   - любой ненулевой разрыв потока сбрасывает кольцо и состояния;  
#   - res_q ограничена, worker никогда не блокируется на отправке.  
#  
# Контракт out_q:  
#   ('scan_result', confirmed, visible, last_hit_abs)      
#       confirmed: [(freq_hz, t_first_s, q, hit_count, hit_starts)]    
#           — кандидаты, подтверждённые когда-либо и ещё живые;    
#           фасад дедуплицирует по частоте, повторы не создают    
#           новых декодеров; hit_count/hit_starts — диагностика    
#           для тестового стенда (абс. индексы начал импульсов)    
#       visible:   {freq_hz: last_activity_abs}  
#       last_hit_abs: int — абс. индекс последнего нового импульса  
#   ('metric', {cand, tracked, confirmed, state_drops, rejects})    
#       rejects: {reject_reason: count} — причины отказов по    
#           кандидатам текущего окна (диагностика, не влияет    
#           на решения)    
#   ('error', msg)  
  
import numpy as np    
import queue as _queue    
import time    
from scipy.signal import welch, medfilt    
  
from scanner import cw_scan_lib as cw  
  
  
def _try_put(out_q, msg, drop_oldest=False):  
    """Неблокирующая отправка; при переполнении опционально вытесняет  
    самое старое сообщение (для scan_result актуальное важнее)."""  
    try:  
        out_q.put_nowait(msg)  
    except _queue.Full:  
        if drop_oldest:  
            try:  
                out_q.get_nowait()  
            except _queue.Empty:  
                pass  
            try:  
                out_q.put_nowait(msg)  
            except _queue.Full:  
                pass  
  
  
def cw_scan_proc_main(in_q, out_q, cfg):  
    fs = int(cfg.get('FS', 16000))  
    win_n = int(cfg['CW_SCAN_WIN_S'] * fs)  
    hop_n = int(cfg['CW_SCAN_INTERVAL_S'] * fs)  
    ring_keep = int(cfg.get('CW_SCAN_RING_S', 12.0) * fs)    
    if ring_keep < win_n:    
        ring_keep = win_n + hop_n   # минимум: окно + один интервал    
    fmin = cfg['CW_SCAN_FMIN']  
    fmax = cfg['CW_SCAN_FMAX']  
    dedup_df = cfg['CW_SCAN_DEDUP_DF']    
    dedup_dt = int(cfg.get('CW_SCAN_DEDUP_DT', 0.020) * fs)  # 20 мс    
    min_hits = cfg['CW_SCAN_MIN_HITS']  
    lost_n = int(cfg['CW_SCAN_LOST_S'] * fs)  
    keep_n = int(cfg['CW_SCAN_HITS_KEEP_S'] * fs)    
    max_states = int(cfg.get('CW_SCAN_MAX_STATES', 64))    
    nfft = cfg.get('CW_SCAN_NFFT', 4096)      
    # валидация до входа в цикл — ошибки конфигурации видны сразу    
    if win_n <= 0 or hop_n <= 0:    
        raise ValueError('CW scan: WIN_S/INTERVAL_S must be > 0')    
    if not (0 < fmin < fmax <= fs / 2):    
        raise ValueError('CW scan: need 0 < FMIN < FMAX <= FS/2')    
    if min_hits < 1:    
        raise ValueError('CW scan: MIN_HITS must be >= 1')    
    if dedup_df <= 0 or dedup_dt <= 0:    
        raise ValueError('CW scan: DEDUP_DF/DEDUP_DT must be > 0')    
    lib_cfg = dict(cw.DEF)      
    lib_cfg.update(cfg.get('CW_SCAN_LIB_CFG', {}))    
    # адаптер: CW_SCAN_* -> ключи ядра (если в DEF их нет)    
    _alias = {    
        'CW_SCAN_THR_DB': 'thr_db',    
        'CW_SCAN_MAX_BW_HZ': 'max_bw_hz',    
        'CW_SCAN_MAX_CANDIDATES': 'max_candidates',      
        'CW_SCAN_MIN_PULSES': 'min_pulses',    
        'CW_SCAN_MIN_GAPS': 'min_gaps',    
        'CW_SCAN_DIAG_FSK': 'diag_fsk',    
    }    
    for src, dst in _alias.items():      
        if src in cfg and dst not in cfg.get('CW_SCAN_LIB_CFG', {}):      
            lib_cfg[dst] = cfg[src]      
  
    ring = np.zeros(0, dtype=np.float64)  
    ring_start_abs = None      # абс. индекс ring[0]  
    ring_end_abs = None        # абс. индекс следующего отсчёта  
    since_scan = 0  
    # candidate_state: список словарей, жизненный цикл по last_activity  
    cands = []    
    last_hit_abs = 0    
    state_limit_drops = 0    
  
    def _reset():  
        nonlocal ring, ring_start_abs, ring_end_abs, since_scan  
        nonlocal cands, last_hit_abs  
        ring = np.zeros(0, dtype=np.float64)  
        ring_start_abs = None  
        ring_end_abs = None  
        since_scan = 0  
        cands = []  
        last_hit_abs = 0  
  
    def _cand_for(f):    
        """Ближайший кандидат в пределах 2*dedup_df, иначе новый."""    
        nonlocal state_limit_drops    
        if cands:    
            best = min(cands, key=lambda c: abs(f - c['freq']))    
            if abs(f - best['freq']) <= dedup_df * 2.0:    
                return best    
        if len(cands) >= max_states:    
            stale = [c for c in cands if not c['confirmed']]    
            state_limit_drops += 1    
            if stale:    
                cands.remove(min(stale, key=lambda c: c['last_seen']))    
            else:    
                return None    
        c = {'freq': f, 'first_seen': 0, 'last_seen': 0,    
             'last_activity': 0, 'seen_pulses': set(),    
             'hits': [], 'confirmed': False, 'q': 0.0,    
             't_first': None}    
        cands.append(c)    
        return c    
  
    while True:  
        try:  
            item = in_q.get(timeout=0.5)  
        except _queue.Empty:  
            continue  
        if item is None:  
            break  
        try:  
            # валидация пакета внутри try — повреждённый блок не  
            # должен завершать worker без диагностики  
            iwave = item['iwave']  
            t_abs = item['t_abs']  
            if not isinstance(t_abs, (int, np.integer)) or t_abs < 0:  
                raise ValueError('bad t_abs')  
            iwave = np.asarray(iwave)    
            if iwave.ndim != 1 or iwave.size == 0:    
                raise ValueError('bad iwave')    
            if iwave.dtype != np.int16:    
                raise ValueError(f'bad iwave dtype {iwave.dtype}')    
            if iwave.size > 4 * fs:  
                raise ValueError('iwave too large')  
            blk = iwave.astype(np.float64) / 32768.0  
            n = len(blk)  
            blk_start = int(t_abs)  
  
            # --- gap-detect по абсолютным индексам ---  
            if ring_end_abs is not None:    
                gap = blk_start - ring_end_abs    
                if gap != 0:    
                    # любой ненулевой разрыв (пропуск, перекрытие,    
                    # переупорядочивание) — полный сброс истории    
                    _reset()    
                    _try_put(out_q, ('metric', {    
                        'event': 'gap_reset',    
                        'gap_n': int(gap),    
                        'new_t_abs': blk_start}))    
            # --- кольцо ---  
            ring = np.concatenate([ring, blk])  
            if ring_start_abs is None:  
                ring_start_abs = blk_start  
            ring_end_abs = blk_start + n  
            if len(ring) > ring_keep:  
                drop = len(ring) - ring_keep  
                ring = ring[drop:]  
                ring_start_abs += drop  
            since_scan += n  
  
            if since_scan < hop_n or len(ring) < win_n:    
                continue    
            # при отставании пропускаем целые интервалы — не копим    
            since_scan %= hop_n    
  
            seg = ring[-win_n:]    
            seg_start_abs = ring_end_abs - win_n    
            seg_end_abs = ring_end_abs    
            t_scan0 = time.monotonic()    
    
            # --- спектральный этап (Welch, как в офлайн-стенде) ---    
            _, P = welch(seg, fs=fs, window='hann', nperseg=nfft,  
                         noverlap=nfft // 2, nfft=nfft,  
                         scaling='density')  
            power_db = 10.0 * np.log10(P + 1e-20)  
            hzb = fs / nfft  
            i0 = max(1, int(fmin / hzb))  
            i1 = min(len(power_db) - 2, int(fmax / hzb))  
            if i1 <= i0:  
                continue  
            k = int(100.0 / hzb) | 1  
            noise_db = medfilt(power_db, kernel_size=k)  
            peaks = cw.find_narrow_peaks(  
                power_db[i0:i1], noise_db[i0:i1], hzb, lib_cfg)  
            stft = cw.compute_stft(seg, fs, lib_cfg['stft_nfft'],  
                                   lib_cfg.get('stft_hop',  
                                               lib_cfg['stft_nfft'] // 4))  
  
            # --- обновление состояний кандидатов ---    
            reject_stats = {}    
            for pk in peaks:      
                if pk.suppressed_reason:      
                    rej = f'SUPPRESSED_{pk.suppressed_reason}'    
                    reject_stats[rej] = reject_stats.get(rej, 0) + 1    
                    continue      
                f = pk.freq_hz + i0 * hzb      
                c = _cand_for(f)        
                if c is None:        
                    reject_stats['STATE_LIMIT'] = \
                        reject_stats.get('STATE_LIMIT', 0) + 1    
                    continue        
                c['last_seen'] = seg_end_abs        
                if not c['first_seen']:        
                    c['first_seen'] = seg_end_abs        
                # confirm_cw ждёт абсолютную частоту — копия кандидата      
                cand = cw.CwCandidate(freq_hz=f, snr_db=pk.snr_db,        
                                      bw_hz=pk.bw_hz)        
                rep = cw.confirm_cw(seg, fs, cand, lib_cfg, stft=stft)      
                rej = rep.reject_reason or 'CONFIRMED'    
                reject_stats[rej] = reject_stats.get(rej, 0) + 1    
                # heartbeat — только импульсы, прошедшие keying-гейты    
                # (valid_keying_starts), дедуп с допуском dedup_dt    
                new_pulses = 0    
                newest = 0    
                for ps in rep.valid_keying_starts:    
                    ps_abs = seg_start_abs + ps    
                    if any(abs(ps_abs - s) <= dedup_dt    
                           for s in c['seen_pulses']):    
                        continue    
                    c['seen_pulses'].add(ps_abs)    
                    c['hits'].append(ps_abs)    
                    newest = max(newest, ps_abs)    
                    new_pulses += 1    
                if new_pulses:      
                    # heartbeat привязан к времени импульса, не окна;    
                    # монотонен — перекрывающиеся окна не откатывают    
                    c['last_activity'] = max(c['last_activity'], newest)      
                    last_hit_abs = max(last_hit_abs, newest)      
                if rep.confirmed:    
                    c['q'] = max(c['q'], rep.quality_score)    
                    if not c['confirmed'] and \
                            len(c['hits']) >= min_hits:    
                        c['confirmed'] = True    
                        c['t_first'] = min(c['hits']) / fs    
  
            # --- жизненный цикл: видимость по last_activity ---  
            alive = []  
            for c in cands:  
                c['hits'] = [h for h in c['hits']    
                             if seg_end_abs - h <= keep_n]    
                # seen_pulses чистим по тому же окну, но не    
                # пересоздаём из hits — там могут быть другие индексы    
                c['seen_pulses'] = {s for s in c['seen_pulses']    
                                    if seg_end_abs - s <= keep_n}    
                if c['last_activity'] and \
                        seg_end_abs - c['last_activity'] <= lost_n:  
                    alive.append(c)  
                elif not c['last_activity'] and \
                        seg_end_abs - c['last_seen'] <= lost_n:  
                    alive.append(c)   # спектральный кандидат без  
                    # keying — живёт коротко, heartbeat не продлевает  
            cands = alive  
  
            confirmed = [(c['freq'], c['t_first'], c['q'],    
                          len(c['hits']), list(c['hits']))    
                         for c in cands if c['confirmed']]    
            visible = {round(c['freq'], 1): c['last_activity']  
                       for c in cands if c['last_activity']}  
            _try_put(out_q,  
                     ('scan_result', confirmed, visible, last_hit_abs),  
                     drop_oldest=True)  
            _try_put(out_q, ('metric', {        
                'scan_ms': round((time.monotonic() - t_scan0) * 1000),    
                'cand': len(peaks),        
                'tracked': len(cands),        
                'confirmed': len(confirmed),        
                'state_drops': state_limit_drops,      
                'rejects': reject_stats}))        
        except Exception as e:  
            _try_put(out_q, ('error', f'cw_scan_proc: {e}'))
