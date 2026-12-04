# scanner/jtty_scan_proc.py — worker-процесс полосового JTTY-сканера.  
# Запускается через multiprocessing (spawn на Windows): вся NumPy/Numba-  
# нагрузка в отдельном адресном пространстве, GIL с DSP/UI не делится.  
# IPC-контракт:      
#   in_q  <- {'type':'block', 't_abs':int64, 'iwave':int16}      
#            t_abs — монотонный счётчик сэмплов @cfg['FS'] начала блока      
#            None                     poison pill — завершение      
#   Процесс сам накапливает кольцо SCAN_HISTORY_S @FS_REF и запускает      
#   скан каждые SCAN_INTERVAL_S новых данных (и сразу, как только      
#   набралось минимальное окно SCAN_MIN_WIN_S).      
#   out_q -> ('scan_result', confirmed, visible, last_hit_abs)    
#            visible = [(f, last_hit_abs)] — per-frequency heartbeat    
#          ('error', repr_str)    
# Временная шкала внутри — секунды: t_abs / FS + i0 / FS6.    
# Один пакет scan_result на один скан — порядок событий детерминирован.  
import time    
import numpy as np    
from scipy.signal import resample_poly    
from fractions import Fraction    
  
from scanner.jtty_scan_lib import (FS_REF, FS6, DF2, N13,    
                                  ana64a, gen_syncwave,    
                                  scan_chunk, confirm_periodic,    
                                  _HAVE_NUMBA)    
  
  
def _warmup(out_q):    
    """Прогрев Numba в дочернем процессе: JIT-компиляция не должна    
    попадать в первый реальный скан. cache=True отработает с диска.    
    Вызываем _nms_rows напрямую с реальной сигнатурой (rows, cols, h,    
    bounds) — scan_chunk на нулях может не дойти до ядра."""    
    if not _HAVE_NUMBA:    
        return    
    try:      
        from scanner.jtty_scan_lib import _nms_rows      
        # сигнатура ядра: rows/cols — 1D индексы кандидатов (по элементу      
        # на кандидата), h — высоты, bounds — границы строк (len = n_rows+1)      
        rows = np.array([0, 0, 1, 1], dtype=np.int64)   # 4 кандидата, 2 строки      
        cols = np.array([0, 1, 0, 1], dtype=np.int64)      
        h = np.array([1.0, 2.0, 3.0, 4.0])      
        bounds = np.array([0, 2, 4], dtype=np.int64)    # строка0:[0,2) строка1:[2,4)      
        _nms_rows(rows, cols, h, bounds)      
    except Exception as e:      
        out_q.put(('error', f'warmup: {e!r}'))      
  
  
def scan_proc_main(in_q, out_q, cfg):  
    """Точка входа дочернего процесса. cfg — plain dict (spawn-safe)."""  
    csync = gen_syncwave()  
    ja = max(3, int(cfg['SCAN_FMIN'] / DF2))  
    jb = min(4096 - 6, int(cfg['SCAN_FMAX'] / DF2))  
    i0_step = 12                              # 2 мс @6k, как в offline  
    thr_db = cfg['SCAN_THR_DB']  
    max_peaks = cfg['SCAN_MAX_PEAKS']  
    min_hits = cfg['SCAN_MIN_HITS']  
    lost_s = cfg['SCAN_LOST_S']    
    keep_s = cfg['SCAN_HITS_KEEP_S']    
    dedup_dt = cfg['SCAN_DEDUP_DT']          # сек, допуск по времени    
    dedup_df = cfg['SCAN_DEDUP_DF']          # Гц, допуск по частоте    
    fs = cfg['FS']    
    frac = Fraction(FS_REF / fs).limit_denominator(1000)    
    
    _warmup(out_q)    
  
    hits = []                                 # (t_abs, f, pk_db)          
    dedup = {}                                # (int, int) -> [(t, f)]          
    suppressed = []                           # занятые CW-частоты, Гц      
    single_last = {}                          # f-группа -> t последнего      
                                            # single-кандидата (cooldown)      
    hist_n = int(cfg['SCAN_HISTORY_S'] * FS_REF)      # кольцо @12k    
    hop_n  = int(cfg.get('SCAN_INTERVAL_S', 3.0) * FS_REF)    
    min_n  = int(cfg.get('SCAN_MIN_WIN_S', 4.0) * FS_REF)    
    ring = np.zeros(0, dtype=np.int16)        # история @FS_REF      
    ring_end_t = 0.0                          # abs-время конца ring, сек      
    since_scan = 0                            # новых сэмплов @12k с прошлого скана      
    scanned_i0 = 0                            # граница сканирования в координатах      
                                            # c0 @6k: сдвиги < scanned_i0 уже      
                                            # обработаны прошлыми сканами      
    while True:      
        item = in_q.get()                     # блокирующе — CPU не жрём      
        if item is None:                      # poison pill      
            return      
        if not isinstance(item, dict):        
            out_q.put(('error', f'bad packet: {type(item)}'))        
            continue        
        if item.get('type') == 'suppress':    
            # список занятых CW-частот — hits рядом с ними не трекаем    
            suppressed = [float(f) for f in item.get('freqs', ())]    
            continue    
        if item.get('type') != 'block':        
            out_q.put(('error', f'bad packet: {type(item)}'))        
            continue        
        iwave_in = item['iwave']               # int16 @fs          
        blk_t0 = item['t_abs'] / fs            # сэмплы -> секунды          
        try:          
            # детект разрыва: блок пришёл не вплотную к концу кольца      
            # (drop в DSP или старт потока) — кольцо не непрерывно,      
            # t0_abs соврёт. Сбрасываем историю и начинаем с этого блока.      
            if ring.size and blk_t0 - ring_end_t > 0.05:          
                ring = np.zeros(0, dtype=np.int16)          
                since_scan = 0          
                scanned_i0 = 0                # разрыв: история новая,        
                                            # сканируем с нуля        
                single_last.clear()           # cooldown в абс. времени —        
                                            # после разрыва недействителен        
            # ресемплинг блока -> кольцо @FS_REF      
            x = resample_poly(iwave_in.astype(np.float64),        
                              frac.numerator, frac.denominator)        
            seg = np.clip(x, -32768, 32767).astype(np.int16)        
            ring = np.concatenate((ring, seg))        
            ring_end_t = blk_t0 + len(iwave_in) / fs        
            since_scan += len(seg)        
            if len(ring) > hist_n:      
                ring = ring[-hist_n:]      
            # триггер: hop новых данных И минимальное окно набрано    
            if since_scan < hop_n or len(ring) < min_n:      
                continue      
            since_scan = 0        
            t_scan0 = time.monotonic()           # метрика длительности скана          
            iwave = ring        
            t0_abs = ring_end_t - len(ring) / FS_REF        
            t_ana0 = time.monotonic()            # --- тайминг этапов ---  
            c0 = ana64a(iwave)        
            n6 = len(iwave) // 2        
            c0[n6:] = 0.0        
            seg_end = t0_abs + len(iwave) / FS_REF        
            ms_ana = (time.monotonic() - t_ana0) * 1000        
            t_det0 = time.monotonic()        
            n_peaks = 0                          # сырых пиков из scan_chunk        
            # дальше без изменений: scan_chunk -> дедуп -> hits ->        
            # confirm_periodic -> heartbeat -> out_q (scan_result + metric)        
            # инкрементальный скан: обрабатываем только новый хвост окна.      
            # i0_min = scanned_i0 - N13: overlap на один sync-интервал,      
            # чтобы кандидат, начавшийся до границы, но ещё не уместившийся      
            # целиком в прошлый скан, был пойман сейчас. Дедуп по (t,f)      
            # отфильтрует повторные срабатывания в зоне overlap.      
            i0_min = max(0, scanned_i0 - N13)      
            for _spk, i0, j, pk_db in scan_chunk(          
                    c0, n6, csync, ja, jb, i0_step, thr_db,          
                    max_peaks=max_peaks, i0_min=i0_min):          
                n_peaks += 1        
                t = t0_abs + i0 / FS6         # абс. шкала — монотонная        
                f = j * DF2      
                # suppression: CW-сканер занял частоту — не трекаем    
                if any(abs(f - sf) < 100.0 for sf in suppressed):    
                    continue    
                # дедуп перекрывающихся окон: (f, t_abs) с допусками    
                # из cfg. Сетка ячеек = 2×допуск — проверка 3×3 соседних    
                # покрывает все пары в пределах допуска.    
                kt, kf = int(t / (2 * dedup_dt)), int(f / (2 * dedup_df))    
                dup = False      
                for dt in (-1, 0, 1):      
                    for df in (-1, 0, 1):      
                        for ht, hf in dedup.get((kt + dt, kf + df), ()):      
                            if abs(t - ht) < dedup_dt and abs(f - hf) < dedup_df:     
                                dup = True    
                                break    
                        if dup:    
                            break    
                    if dup:    
                        break    
                if dup:    
                    continue    
                hits.append((t, f, pk_db))      
                dedup.setdefault((kt, kf), []).append((t, f))      
      
            scanned_i0 = n6                     # всё до конца окна обработано      
            ms_detect = (time.monotonic() - t_det0) * 1000   # scan_chunk+дедуп          
            t_prune0 = time.monotonic()        
            cut = seg_end - keep_s        
            hits = [h for h in hits if h[0] > cut]      
            # выкидываем уже натреканные hits на подавленных частотах —    
            # иначе они продолжат heartbeat/confirm после suppress    
            if suppressed:    
                hits = [h for h in hits    
                        if not any(abs(h[1] - sf) < 100.0    
                                   for sf in suppressed)]    
            # пересборка dedup-индекса по живым hits — дешевле, чем      
            # точечное удаление; раз в скан, O(len(hits))      
            dedup = {}        
            for ht, hf, _ in hits:        
                dedup.setdefault((int(ht / (2 * dedup_dt)),      
                                  int(hf / (2 * dedup_df))),      
                                 []).append((ht, hf))      
    
            # cap на hits: при шторме (десятки hits на шуме) confirm_periodic      
            # растёт сверхлинейно — scan_ms уходил за 7 с при интервале ~3 с.      
            # Per-frequency cap: топ-N внутри каждой частотной группы      
            # (~150 Гц — полоса JTTY-сигнала), затем общий лимит по pk_db.      
            # Глобальный топ-N вытеснял слабый настоящий сигнал шумовым      
            # штормом на соседней частоте (1800.29 терялся при шторме на 952).      
            hits_cap = cfg.get('SCAN_HITS_CAP', 12)      
            per_f_cap = cfg.get('SCAN_HITS_PER_F', 4)      
            f_group = cfg.get('SCAN_HITS_FGROUP_HZ', 150.0)      
            n_hits_raw = len(hits)      
            if len(hits) > hits_cap:      
                groups = {}      
                for h in hits:      
                    groups.setdefault(int(h[1] / f_group), []).append(h)      
                kept = []      
                for g in groups.values():      
                    g.sort(key=lambda h: -h[2])      
                    kept.extend(g[:per_f_cap])      
                kept.sort(key=lambda h: -h[2])      
                hits = kept[:hits_cap]      
    
            ms_prune = (time.monotonic() - t_prune0) * 1000  # вычистка+cap        
            t_conf0 = time.monotonic()          
            confirmed = confirm_periodic(hits, min_hits=min_hits)        
            # одиночные hits: непериодический JTTY (одиночная посылка,        
            # QSO) не ложится на решётку confirm_periodic и раньше        
            # терялся. Каждый hit — уже sync-корреляционный пик; даём        
            # ему шанс породить декодер, CRC — финальный арбитр.        
            # Приоритет у confirmed: singles добирают остаток бюджета.        
            single_budget = max(0, cfg.get('MAX_JTTY_DECODERS', 4)          
                                  - len(confirmed))          
            single_min_pk = cfg.get('SCAN_SINGLE_MIN_PK', 25.0)          
            single_cooldown = cfg.get('SCAN_SINGLE_COOLDOWN_S', 30.0)          
            # veto по близости: hits-образы настоящего сигнала (боковые        
            # пики sync-корреляции в ±~60-90 Гц от f0) порождали ложные        
            # single-декодеры, которые жили на heartbeat и жгли CPU        
            # (ms_sync ~10 мс/блок, _tried рос до десятков тысяч).        
            # Single не стартует в пределах veto-зоны от confirmed        
            # этого скана и от уже выданных singles.        
            single_veto_hz = cfg.get('SCAN_SINGLE_VETO_HZ', 100.0)          
            busy_f = [c[0] for c in confirmed]          
            singles = []          
            if single_budget:        
                # группировка по ~40 Гц (сетка дедупа): один single        
                # на группу за скан, strongest по pk_db        
                groups = {}        
                for h in hits:        
                    if h[2] < single_min_pk:        
                        continue        
                    g = int(h[1] / 40.0)        
                    if g not in groups or h[2] > groups[g][2]:        
                        groups[g] = h        
                for g, best in sorted(groups.items(),          
                                      key=lambda kv: -kv[1][2]):          
                    if seg_end - single_last.get(g, -1e9) < single_cooldown:          
                        continue          
                    # veto: рядом с confirmed/single — это образ, не новый        
                    # сигнал. Настоящий сигнал в veto-зоне не стартует        
                    # как single, но confirmed-ветка его всё равно видит.        
                    if any(abs(best[1] - bf) < single_veto_hz        
                           for bf in busy_f):        
                        continue        
                    # тот же формат (f, n_hits, t_first, pk_db), что у        
                    # confirm_periodic — иначе распаковка в scan_result        
                    # упадёт на dict. Singles отличимы по n_hits == 1        
                    # (confirmed всегда >= min_hits) и по n_singles.        
                    singles.append((float(best[1]), 1,            
                                    float(best[0]), float(best[2])))     
                    single_last[g] = seg_end          
                    busy_f.append(float(best[1]))   # два образа одного        
                                                  # сигнала не породят        
                                                  # два декодера        
                    if len(singles) >= single_budget:        
                        break        
            confirmed.extend(singles)        
            ms_confirm = (time.monotonic() - t_conf0) * 1000          
            # heartbeat: для каждой видимой частоты — время её последнего      
            # hit. DSP продлевает жизнь декодера по СВОЕЙ частоте, а не по    
            # глобальному максимуму (иначе шумовой hit на другой частоте    
            # будет держать мёртвый декодер вечно).    
            last_by_f = {}    
            for h in hits:    
                if h[0] > seg_end - lost_s:    
                    k = round(h[1], 1)    
                    if h[0] > last_by_f.get(k, 0.0):    
                        last_by_f[k] = h[0]    
            # sorted по (f, t) — f первый элемент кортежа, порядок по частоте  
            vis = sorted(last_by_f.items())        # [(f, last_hit_abs)]    
            last_hit_abs = max(last_by_f.values(), default=0.0)      
            out_q.put(('scan_result',      
                       [(f, n, t0, pk) for f, n, t0, pk in confirmed],      
                       vis, last_hit_abs))      
            # метрика: длительность скана и размер истории hits.      
            # Рост scan_ms с n_hits -> узкое место в confirm_periodic/      
            # дедупе (лечится cap'ом hits или меньшим SCAN_HITS_KEEP_S).      
            out_q.put(('metric',          
                       {'scan_ms': round(          
                            (time.monotonic() - t_scan0) * 1000),          
                        'ms_ana': round(ms_ana),           # ana64a (FFT окна)      
                        'ms_detect': round(ms_detect),     # scan_chunk + дедуп      
                        'ms_prune': round(ms_prune),       # вычистка + cap      
                        'ms_confirm': round(ms_confirm),   # confirm_periodic      
                        'n_peaks': n_peaks,                # сырых пиков детекта      
                        'n_hits': n_hits_raw,          # до cap — реальная нагрузка      
                        'n_hits_kept': len(hits),      # после cap      
                        'n_confirmed': len(confirmed),            
                        'n_singles': len(singles),       # из них одиночные        
                        'n_visible': len(vis)}))            
        except Exception as e:    
            import traceback    
            out_q.put(('error',    
                       f'{e!r}\n{traceback.format_exc(limit=5)}'))    

