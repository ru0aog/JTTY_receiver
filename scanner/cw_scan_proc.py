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
#       confirmed: [(freq_hz, t_first_s, q)]  
#       visible:   {freq_hz: last_activity_abs}  
#       last_hit_abs: int — абс. индекс последнего нового импульса  
#   ('metric', {...})  
#   ('error', msg)  
  
import numpy as np  
import queue as _queue  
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
    fmin = cfg['CW_SCAN_FMIN']  
    fmax = cfg['CW_SCAN_FMAX']  
    dedup_df = cfg['CW_SCAN_DEDUP_DF']  
    min_hits = cfg['CW_SCAN_MIN_HITS']  
    lost_n = int(cfg['CW_SCAN_LOST_S'] * fs)  
    keep_n = int(cfg['CW_SCAN_HITS_KEEP_S'] * fs)  
    nfft = cfg.get('CW_SCAN_NFFT', 4096)  
    lib_cfg = dict(cw.DEF)  
    lib_cfg.update(cfg.get('CW_LIB_CFG', {}))  
  
    ring = np.zeros(0, dtype=np.float64)  
    ring_start_abs = None      # абс. индекс ring[0]  
    ring_end_abs = None        # абс. индекс следующего отсчёта  
    since_scan = 0  
    # candidate_state: список словарей, жизненный цикл по last_activity  
    cands = []  
    last_hit_abs = 0  
  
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
        if cands:  
            best = min(cands, key=lambda c: abs(f - c['freq']))  
            if abs(f - best['freq']) <= dedup_df * 2.0:  
                return best  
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
            since_scan -= hop_n   # остаток сохраняем — нет дрейфа  
  
            seg = ring[-win_n:]  
            seg_start_abs = ring_end_abs - win_n  
            seg_end_abs = ring_end_abs  
  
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
            for pk in peaks:  
                if pk.suppressed_reason:  
                    continue  
                f = pk.freq_hz + i0 * hzb  
                c = _cand_for(f)  
                c['last_seen'] = seg_end_abs  
                rep = cw.confirm_cw(seg, fs, pk, lib_cfg, stft=stft)  
                # heartbeat — только валидная keying-активность:  
                # новые импульсы, а не любой n_pulses>0  
                new_pulses = 0  
                for ps in rep.pulse_starts:  
                    ps_abs = seg_start_abs + ps  
                    if ps_abs not in c['seen_pulses']:  
                        c['seen_pulses'].add(ps_abs)  
                        c['hits'].append(ps_abs)  
                        new_pulses += 1  
                if new_pulses:  
                    c['last_activity'] = seg_end_abs  
                    last_hit_abs = max(last_hit_abs,  
                                       max(c['hits'][-new_pulses:]))  
                if rep.confirmed:  
                    c['q'] = max(c['q'], rep.quality_score)  
                    if not c['confirmed'] and \
                            len(c['hits']) >= min_hits:  
                        c['confirmed'] = True  
                        c['t_first'] = c['hits'][0] / fs  
  
            # --- жизненный цикл: видимость по last_activity ---  
            alive = []  
            for c in cands:  
                c['hits'] = [h for h in c['hits']  
                             if seg_end_abs - h <= keep_n]  
                c['seen_pulses'] = set(c['hits'])  
                if c['last_activity'] and \
                        seg_end_abs - c['last_activity'] <= lost_n:  
                    alive.append(c)  
                elif not c['last_activity'] and \
                        seg_end_abs - c['last_seen'] <= lost_n:  
                    alive.append(c)   # спектральный кандидат без  
                    # keying — живёт коротко, heartbeat не продлевает  
            cands = alive  
  
            confirmed = [(c['freq'], c['t_first'], c['q'])  
                         for c in cands if c['confirmed']]  
            visible = {round(c['freq'], 1): c['last_activity']  
                       for c in cands if c['last_activity']}  
            _try_put(out_q,  
                     ('scan_result', confirmed, visible, last_hit_abs),  
                     drop_oldest=True)  
            _try_put(out_q, ('metric', {  
                'cand': len(peaks),  
                'tracked': len(cands),  
                'confirmed': len(confirmed)}))  
        except Exception as e:  
            _try_put(out_q, ('error', f'cw_scan_proc: {e}'))
