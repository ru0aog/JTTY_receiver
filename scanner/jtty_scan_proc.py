# scanner/jtty_scan_proc.py — worker-процесс полосового JTTY-сканера.  
# Запускается через multiprocessing (spawn на Windows): вся NumPy/Numba-  
# нагрузка в отдельном адресном пространстве, GIL с DSP/UI не делится.  
# IPC-контракт:    
#   in_q  <- {'type':'scan', 't_abs':int64, 'iwave':int16}    
#            t_abs — монотонный счётчик сэмплов @cfg['FS'] начала снимка    
#            None                     poison pill — завершение    
#   out_q -> ('scan_result', confirmed, visible, last_hit_abs)    
#            visible = [(f, last_hit_abs)] — per-frequency heartbeat    
#          ('error', repr_str)    
# Временная шкала внутри — секунды: t_abs / FS + i0 / FS6.    
# Один пакет scan_result на один скан — порядок событий детерминирован.  
import time    
import numpy as np    
from scipy.signal import resample_poly    
from fractions import Fraction    
  
from scanner.jtty_scan_lib import (FS_REF, FS6, DF2,  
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
    # дедуп-индекс: ключ (f_округл, t_округл) -> True. Допуски дедупа    
    # (±3 Гц, ±1 с) покрываются проверкой 3×3 соседних ячеек сетки    
    # 6 Гц × 2 с — грубая сетка + точная проверка внутри неё.    
    dedup = {}                                # (int, int) -> [(t, f)]    
    while True:    
        item = in_q.get()                     # блокирующе — CPU не жрём    
        if item is None:                      # poison pill    
            return    
        if not isinstance(item, dict) or item.get('type') != 'scan':    
            out_q.put(('error', f'bad packet: {type(item)}'))    
            continue    
        iwave_in = item['iwave']               # int16 @fs      
        t0_abs = item['t_abs'] / fs            # сэмплы -> секунды      
        try:      
            if len(iwave_in) < fs:               # <1 с аудио — скан бессмыслен      
                continue      
            t_scan0 = time.monotonic()           # метрика длительности скана      
            x = resample_poly(iwave_in.astype(np.float64),    
                              frac.numerator, frac.denominator)    
            iwave = np.clip(x, -32768, 32767).astype(np.int16)    
            c0 = ana64a(iwave)    
            n6 = len(iwave) // 2    
            c0[n6:] = 0.0    
            seg_end = t0_abs + len(iwave) / FS_REF    
    
            for _spk, i0, j, pk_db in scan_chunk(    
                    c0, n6, csync, ja, jb, i0_step, thr_db,    
                    max_peaks=max_peaks):    
                t = t0_abs + i0 / FS6         # абс. шкала — монотонная    
                f = j * DF2    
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
    
            cut = seg_end - keep_s    
            hits = [h for h in hits if h[0] > cut]    
            # пересборка dedup-индекса по живым hits — дешевле, чем    
            # точечное удаление; раз в скан, O(len(hits))    
            dedup = {}      
            for ht, hf, _ in hits:      
                dedup.setdefault((int(ht / (2 * dedup_dt)),    
                                  int(hf / (2 * dedup_df))),    
                                 []).append((ht, hf))    
  
            confirmed = confirm_periodic(hits, min_hits=min_hits)  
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
                        'n_hits': len(hits),      
                        'n_confirmed': len(confirmed),      
                        'n_visible': len(vis)}))      
        except Exception as e:    
            import traceback    
            out_q.put(('error',    
                       f'{e!r}\n{traceback.format_exc(limit=5)}'))    

