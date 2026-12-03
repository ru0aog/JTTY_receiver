# scanner/cw_scan_proc.py — worker-процесс полосового CW-сканера.  
# Запускается через multiprocessing (spawn на Windows): вся NumPy-  
# нагрузка в отдельном адресном пространстве, GIL с DSP/UI не делится.  
# IPC-контракт (зеркало jtty_scan_proc):  
#   in_q  <- {'type':'block', 't_abs':int64, 'iwave':int16}  
#            t_abs — монотонный счётчик сэмплов @cfg['FS'] начала блока  
#            None                     poison pill — завершение  
#   Процесс сам накапливает кольцо CW_SCAN_HISTORY_S @FS и запускает  
#   скан каждые CW_SCAN_INTERVAL_S новых данных (и сразу, как только  
#   набралось окно CW_SCAN_WIN_S).  
#   out_q -> ('scan_result', confirmed, visible, last_hit_abs)  
#            confirmed = [(f, n_hits, t_first, q)]  
#            visible   = [(f, last_hit_abs)] — per-frequency heartbeat  
#          ('metric', {...})  
#          ('error', repr_str)  
#  
# Отличия от JTTY-сканера:  
#   - ресемплинга нет: cw_scan_lib работает на входной частоте fs;  
#   - hit засчитывается только как НОВОЕ событие: повторный hit по той  
#     же частоте не раньше CW_SCAN_HIT_GAP_S (окна перекрываются —  
#     подтверждение на перекрывающихся окнах не считается независимым);  
#   - heartbeat только от keying-активности (n_pulses>0 или confirmed):  
#     постоянная несущая и шум жизнь декодера не продлевают;  
#   - gap>50 мс во входном потоке сбрасывает кольцо И состояние hits.  
import time  
import numpy as np  
from scipy.signal import welch, medfilt  
  
from scanner import cw_scan_lib as cw  
  
  
def _welch_db(x, fs, nfft):  
    """Welch-PSD окна: сегменты nfft, 50% перекрытие — как в офлайн-  
    стенде и по разрешению сканера."""  
    _, p = welch(x, fs=fs, window='hann', nperseg=nfft,  
                 noverlap=nfft // 2, nfft=nfft,  
                 scaling='density', return_onesided=True)  
    return 10.0 * np.log10(p + 1e-20)  
  
  
def scan_proc_main(in_q, out_q, cfg):  
    """Точка входа дочернего процесса. cfg — plain dict (spawn-safe)."""  
    fs = cfg['FS']  
    fmin = cfg['CW_SCAN_FMIN']  
    fmax = cfg['CW_SCAN_FMAX']  
    min_hits = cfg['CW_SCAN_MIN_HITS']  
    lost_s = cfg['CW_SCAN_LOST_S']  
    keep_s = cfg['CW_SCAN_HITS_KEEP_S']  
    dedup_df = cfg['CW_SCAN_DEDUP_DF']        # Гц, кластеризация частот  
    hit_gap_s = cfg['CW_SCAN_HIT_GAP_S']      # мин. интервал независимого hit  
    nfft = cfg.get('CW_SCAN_NFFT', 4096)  
  
    lib_cfg = dict(cw.DEF)  
    lib_cfg['thr_db'] = cfg['CW_SCAN_THR_DB']  
    lib_cfg['diag_fsk'] = bool(cfg.get('CW_SCAN_DIAG_FSK', False))  
  
    hist_n = int(cfg['CW_SCAN_HISTORY_S'] * fs)  
    hop_n = int(cfg['CW_SCAN_INTERVAL_S'] * fs)  
    win_n = int(cfg['CW_SCAN_WIN_S'] * fs)  
    ring = np.zeros(0, dtype=np.float64)  
    ring_end_t = 0.0                          # abs-время конца ring, сек  
    since_scan = 0  
  
    # состояние подтверждений: кластеры по частоте  
    # groups: [{'freq': медиана, 'hits': [t,...], 'q': последний q}]  
    groups = []  
  
    def _group_for(f):  
        for g in groups:  
            if abs(f - g['freq']) <= dedup_df * 2.0:  
                return g  
        g = {'freq': f, 'hits': [], 'q': 0.0}  
        groups.append(g)  
        return g  
  
    while True:  
        item = in_q.get()                     # блокирующе — CPU не жрём  
        if item is None:                      # poison pill  
            return  
        if not isinstance(item, dict) or item.get('type') != 'block':  
            out_q.put(('error', f'bad packet: {type(item)}'))  
            continue  
        iwave_in = item['iwave']              # int16 @fs  
        blk_t0 = item['t_abs'] / fs  
        try:  
            # детект разрыва: блок пришёл не вплотную к концу кольца —  
            # кольцо не непрерывно. Сбрасываем историю И состояние  
            # подтверждений: hits до разрыва не доказывают устойчивость.  
            if ring.size and blk_t0 - ring_end_t > 0.05:  
                ring = np.zeros(0, dtype=np.float64)  
                since_scan = 0  
                groups = []  
            seg = iwave_in.astype(np.float64) / 32768.0  
            ring = np.concatenate((ring, seg))  
            ring_end_t = blk_t0 + len(iwave_in) / fs  
            since_scan += len(seg)  
            if len(ring) > hist_n:  
                ring = ring[-hist_n:]  
            # триггер: hop новых данных И полное окно набрано  
            if since_scan < hop_n or len(ring) < win_n:  
                continue  
            since_scan = 0  
            t_scan0 = time.monotonic()  
            x = ring[-win_n:]  
            seg_end = ring_end_t              # конец окна = конец кольца  
  
            # --- спектральный этап ---  
            power_db = _welch_db(x, fs, nfft)  
            hzb = fs / nfft  
            i0 = max(1, int(fmin / hzb))  
            i1 = min(len(power_db) - 2, int(fmax / hzb))  
            if i1 <= i0:  
                continue  
            k = int(100.0 / hzb) | 1          # медианный шум ~100 Гц  
            noise_db = medfilt(power_db, kernel_size=k)  
            cands = cw.find_narrow_peaks(  
                power_db[i0:i1], noise_db[i0:i1], hzb, lib_cfg)  
  
            # --- временной этап ---  
            stft = cw.compute_stft(  
                x, fs, lib_cfg['stft_nfft'],  
                lib_cfg.get('stft_hop', lib_cfg['stft_nfft'] // 4))  
            reports = []  
            for c in cands:  
                if c.suppressed_reason:  
                    continue  
                cand = cw.Candidate(  
                    freq_hz=c.freq_hz + i0 * hzb,  
                    snr_db=c.snr_db, bw_hz=c.bw_hz)  
                reports.append(cw.confirm_cw(x, fs, cand, lib_cfg,  
                                             stft=stft))  
  
            # --- hits: только независимые события ---  
            # повторный hit по кластеру не раньше hit_gap_s — окна  
            # перекрываются, подтверждение на перекрытии не независимо.  
            for rep in reports:  
                if not rep.confirmed:  
                    continue  
                g = _group_for(rep.freq_hz)  
                g['freq'] = 0.9 * g['freq'] + 0.1 * rep.freq_hz  
                g['q'] = rep.quality_score  
                if not g['hits'] or seg_end - g['hits'][-1] >= hit_gap_s:  
                    g['hits'].append(seg_end)  
  
            # устаревшие hits и пустые группы  
            cut = seg_end - keep_s  
            for g in groups:  
                g['hits'] = [t for t in g['hits'] if t > cut]  
            groups = [g for g in groups if g['hits']]  
  
            confirmed = [(g['freq'], len(g['hits']),  
                          g['hits'][0], g['q'])  
                         for g in groups if len(g['hits']) >= min_hits]  
  
            # heartbeat: только от keying-активности, строго per-frequency.  
            # confirmed-кандидат всегда heartbeat; неподтверждённый —  
            # только если был реальный keying (n_pulses>0): частичная  
            # CW-передача продлевает жизнь, несущая и шум — нет.  
            last_by_f = {}  
            for rep in reports:  
                if not (rep.confirmed or rep.n_pulses > 0):  
                    continue  
                k = round(rep.freq_hz, 1)  
                if seg_end > last_by_f.get(k, 0.0):  
                    last_by_f[k] = seg_end  
            vis = sorted(last_by_f.items())  
            last_hit_abs = max(last_by_f.values(), default=0.0)  
  
            out_q.put(('scan_result', confirmed, vis, last_hit_abs))  
            out_q.put(('metric',  
                       {'scan_ms': round(  
                            (time.monotonic() - t_scan0) * 1000),  
                        'n_cands': len(cands),  
                        'n_reports': len(reports),  
                        'n_confirmed': len(confirmed),  
                        'n_visible': len(vis)}))  
        except Exception as e:  
            import traceback  
            out_q.put(('error',  
                       f'{e!r}\n{traceback.format_exc(limit=5)}'))
