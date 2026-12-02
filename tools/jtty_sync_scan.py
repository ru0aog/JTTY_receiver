# tools/jtty_sync_scan.py — поиск JTTY-сигналов свёрткой с sync-шаблоном.  
# Принцип (refs/jtty/jtty_decode.f90:114-137):  
#   y = conjg(csync) * c0[i0:i0+13*nss]  ->  FFT 8192  ->  сглаженный спектр  
# Пик в спектре = сигнал: позиция пика -> f_true, сдвиг i0 -> t_sync.  
# Использование:  
#   python tools/jtty_sync_scan.py tools/jtty_snr-5.wav [--fmin 100] [--fmax 2900]  
#        [--thr-db 8] [--hop-ms 2] [--chunk-s 4.0] [--hop-s 1.5] [--min-hits 4]  
# Пайплайн: скользящее окно -> scan_chunk (пики) -> confirm_periodic  
# (решётка 2.496 с + стабильность фазы/амплитуды + слияние юбок) -> CONFIRMED.  
  
import sys  
import time  
import numpy as np  
from scipy.io import wavfile  
from scipy.signal import resample_poly, find_peaks  
from fractions import Fraction  
  
try:  
    from numba import njit  
    _HAVE_NUMBA = True  
except ImportError:  
    _HAVE_NUMBA = False  
  
if _HAVE_NUMBA:  
    @njit(cache=True)  
    def _nms_rows(rows, cols, h, bounds):  
        """Жадный NMS distance=5 по строкам — точная семантика SciPy:  
        обход по убыванию высоты (stable), пик подавляет соседей  
        в той же строке на расстоянии <5. Подавленный не подавляет.  
        bounds — границы строк в отсортированных (rows, cols)."""  
        n = len(h)  
        # argsort(-h) уже от высоких к низким — обход ПРЯМОЙ.  
        # kind='stable': при равной высоте меньший gi раньше —  
        # совпадает с tie-breaking fallback (меньшая позиция выигрывает).  
        order = np.argsort(-h, kind='mergesort')  
        keep = np.ones(n, dtype=np.bool_)  
        for oi in range(n):  
            gi = order[oi]  
            if not keep[gi]:  
                continue  
            k, j = rows[gi], cols[gi]  
            # соседи в той же строке: ищем по позиции внутри bounds  
            s0 = bounds[k]  
            e0 = bounds[k + 1]  
            for p in range(gi - 1, s0 - 1, -1):  
                if j - cols[p] >= 5:  
                    break  
                keep[p] = False  
            for p in range(gi + 1, e0):  
                if cols[p] - j >= 5:  
                    break  
                keep[p] = False  
        return keep  
  
# --- константы из decoders/jtty_reference.py ---  
FS_REF = 12000          # референс ждёт 12 кГц  
FS6    = 6000           # после ana64a  
NSS    = 192            # сэмплов/символ @6k  
NFFT   = 8192           # df2 = 0.732 Гц  
NH2    = NFFT // 2  
IS13   = [0,2,2,3,0,0,3,2,1,3,1,2,0]  
N13    = 13 * NSS       # sync-интервал = 2496 сэмплов = 416 мс  
DF2    = FS6 / NFFT     # 0.732 Гц/бин  
SYNC_PERIOD = 2.496     # период sync-кадра, с  
  
  
def ana64a(iwave):  
    """int16 @12k -> complex @6k (порт ana64a.f90 / jtty_reference.py:46-60)."""  
    npts = len(iwave)  
    nfft1 = 2 ** int(np.floor(np.log2(npts) + 1.0))  
    nfft2 = nfft1 // 2  
    fac = 2.0 / (32767.0 * nfft1)  
    c0 = np.zeros(nfft1, dtype=np.complex128)  
    c0[:npts] = fac * iwave.astype(np.float64)  
    C = np.fft.fft(c0)  
    C[nfft2 // 2 + 1:nfft2] = 0.0  
    C[0] *= 0.5  
    return np.fft.ifft(C[:nfft2]) * nfft2  
  
  
def gen_syncwave(nss=NSS):  
    """CPFSK-эталон 13 sync-символов (gen_syncwave.f90 / jtty_reference.py:64-77)."""  
    twopi = 2.0 * np.pi  
    baud = FS6 / nss  
    dt = 1.0 / FS6  
    csync = np.zeros(13 * nss, dtype=np.complex128)  
    phi, k = 0.0, 0  
    for i in range(13):  
        dphi = twopi * IS13[i] * baud * dt  
        for _ in range(nss):  
            csync[k] = complex(np.cos(phi), np.sin(phi))  
            phi += dphi  
            k += 1  
    return csync  
  
  
def scan_chunk(c0, n_valid, csync, ja, jb, i0_step=12, thr_db=8.0,  
               max_peaks=8, diag_fs=(), batch_size=128, prof=None,  
               i0_min=0):  
    """Один чанк complex @6k -> список кандидатов (spk, i0, j, pk_db).  
    Батч-FFT по batch_size сдвигов — та же сетка i0, та же логика.  
    i0_min — пропуск сдвигов, уже обработанных предыдущим чанком  
    (дедуп перекрытия): FFT для них не считается."""  
    i0_max = n_valid - N13  
    if i0_max < 0:  
        return []  
    raw = []  
    csync_conj = np.conj(csync)  
    offsets = np.arange(N13)  
    # первый i0 >= i0_min на сетке i0_step  
    i0_first = ((i0_min + i0_step - 1) // i0_step) * i0_step  
    i0_values = np.arange(i0_first, i0_max + 1, i0_step,  
                          dtype=np.int64)  
    for start in range(0, len(i0_values), batch_size):  
        i0s = i0_values[start:start + batch_size]  
        n = len(i0s)  
        # окна для всех сдвигов батча — те же i0, что в исходном цикле  
        seg = c0[i0s[:, None] + offsets[None, :]]  
        block = np.zeros((n, NFFT), dtype=np.complex128)  
        block[:, :N13] = seg * csync_conj[None, :]  
        t0 = time.perf_counter()  
        spec = np.fft.fft(block, axis=1)[:, :NH2 + 1]  
        s = np.abs(spec) ** 2  
        # сглаживание — та же формула, векторно по всем сдвигам  
        sm_all = (s[:, ja-2:jb+1] + 2*s[:, ja-1:jb+2] + 3*s[:, ja:jb+3]  
                  + 2*s[:, ja+1:jb+4] + s[:, ja+2:jb+5])  
        
        if prof is not None:  
            prof['fft'] += time.perf_counter() - t0  
            t0 = time.perf_counter()  
  
        # --- поиск пиков: точная семантика find_peaks(distance=5) + порог ---  
        # порог по медиане строки — та же формула pk_db, что раньше  
        # медиана через partition — тот же результат, быстрее np.median  
        m_cols = sm_all.shape[1]  
        part = np.partition(sm_all, m_cols // 2, axis=1)  
        if m_cols % 2:  
            meds = part[:, m_cols // 2]  
        else:  
            meds = (part[:, m_cols // 2 - 1] + part[:, m_cols // 2]) / 2  
        ok_med = meds > 0  
        with np.errstate(divide='ignore', invalid='ignore'):  
            pk_db_all = 10 * np.log10(sm_all / np.where(ok_med, meds, 1.0)[:, None])  
        above = (pk_db_all >= thr_db) & ok_med[:, None]  
        m = sm_all.shape[1]  
        if prof is not None:  
            prof['median'] += time.perf_counter() - t0  
            t0 = time.perf_counter()  
  
        # strict-пики (плато длины 1): sm[j] > обоих соседей  
        cand_mask = np.zeros(sm_all.shape, dtype=bool)  
        cand_mask[:, 1:-1] = ((sm_all[:, 1:-1] > sm_all[:, :-2]) &  
                              (sm_all[:, 1:-1] > sm_all[:, 2:]))  
  
        # плато длины >= 2: обходим только позиции с равными соседями  
        # (в шуме — единицы). SciPy: подъём слева, спуск  
        # справа, края массива не пики, индекс (l + r) // 2.  
        eq = (sm_all[:, 1:] == sm_all[:, :-1])  
        for k, i in zip(*np.nonzero(eq)):  
            if i > 0 and eq[k, i - 1]:  
                continue                       # не начало серии  
            v = sm_all[k, i]  
            r = i + 1  
            while r + 1 < m and sm_all[k, r + 1] == v:  
                r += 1  
            if (i > 0 and v > sm_all[k, i - 1]  
                    and r < m - 1 and v > sm_all[k, r + 1]):  
                cand_mask[k, (i + r) // 2] = True  
        if prof is not None:  
            prof['local_max'] += time.perf_counter() - t0  
            t0 = time.perf_counter()  

        # NMS distance=5 — жадный, точная семантика SciPy: обход по  
        # убыванию высоты, пик подавляет соседей в той же строке  
        # ближе 5 бинов; подавленный сам никого не подавляет.  
        # Numba-ядро при наличии, иначе per-row Python fallback.  
        rows, cols = np.nonzero(cand_mask)  
        if len(rows):  
            h_all = sm_all[rows, cols]  
            # границы строк: bounds[k]..bounds[k+1] — индексы строки k  
            n_rows = sm_all.shape[0]  
            bounds = np.zeros(n_rows + 1, dtype=np.int64)  
            bounds[1:] = np.cumsum(np.bincount(  
                rows, minlength=n_rows))  
            t_nms = time.perf_counter()  
            if _HAVE_NUMBA:  
                keep = _nms_rows(rows, cols, h_all, bounds)  
            else:  
                # fallback: тот же жадный NMS, per-row Python  
                keep = np.ones(len(rows), dtype=bool)  
                for k in range(n_rows):  
                    s0, e0 = bounds[k], bounds[k + 1]  
                    if e0 - s0 <= 1:  
                        continue  
                    js = cols[s0:e0]  
                    h = h_all[s0:e0]  
                    order = np.argsort(-h, kind='stable')  
                    alive = np.ones(len(js), dtype=bool)  
                    for idx in order:  
                        if not alive[idx]:  
                            continue  
                        j0 = js[idx]  
                        # подавляем только ближних соседей — без  
                        # создания маски на всю строку  
                        for p in range(idx - 1, -1, -1):  
                            if j0 - js[p] >= 5:  
                                break  
                            alive[p] = False  
                        for p in range(idx + 1, len(js)):  
                            if js[p] - j0 >= 5:  
                                break  
                            alive[p] = False  
                    keep[s0:e0] = alive  
            if prof is not None:  
                prof['row_nms'] += time.perf_counter() - t_nms  
            # порог ПОСЛЕ NMS: подпороговый пик тоже подавляет соседей  
            for gi in np.nonzero(keep)[0]:  
                k, j = rows[gi], cols[gi]  
                if above[k, j]:  
                    raw.append((sm_all[k, j], int(i0s[k]),  
                                ja + int(j), pk_db_all[k, j]))  
        if prof is not None:  
            prof['nms'] += time.perf_counter() - t0  

    t_b = time.perf_counter()  
    raw.sort(key=lambda r: -r[0])  
    # NMS по корзинам (i0-шаг, частота): кандидат подавляется, если  
    # рядом (±4 шага i0, ±3 бина) уже есть более сильный — то же  
    # условие, что у any(), но O(1) на кандидата вместо O(n)  
    out = []  
    buckets = {}  
    for r in raw:  
        spk, i0, j, pk_db = r  
        q = i0 // i0_step  
        fq = j // 4  
        suppressed = False  
        for dq in range(-4, 5):  
            for dfq in (-1, 0, 1):  
                for old_i0, old_j in buckets.get((q + dq, fq + dfq), ()):  
                    # точное условие исходного any(): корзины — только  
                    # ускоряющая структура, не замена проверки  
                    if (abs(i0 - old_i0) <= 4 * i0_step  
                            and abs(j - old_j) <= 3):  
                        suppressed = True  
                        break  
                if suppressed:  
                    break  
            if suppressed:  
                break  
        if suppressed:  
            continue  
        out.append(r)  
        buckets.setdefault((q, fq), []).append((i0, j))  
    if prof is not None:  
        prof['bucket'] += time.perf_counter() - t_b  
    if diag_fs:  
        sel = out[:max_peaks]  
        diag = ' '.join(  
            f'{f0:.1f}Hz='  
            f'{sum(1 for c in out if abs(c[2] * DF2 - f0) < 5.0)}/'  
            f'{sum(1 for c in sel if abs(c[2] * DF2 - f0) < 5.0)}'  
            for f0 in diag_fs)  
        print(f'# cand={len(out)} {diag} cap={max_peaks}',  
              file=sys.stderr)  
    return out[:max_peaks]  
  
def confirm_periodic(hits, period=SYNC_PERIOD, tol=0.15, min_hits=4,  
                     f_tol=3.0):  
    """Подтверждение кандидатов. Этапы:  
    1) группировка hits по частоте (±f_tol Гц);  
    2) решётка: >= min_hits hits на t0 + k*period (±tol);  
    3) стабильность фазы: размах (t mod period) <= 0.10 с — у сигнала  
       hits сидят на одном i0 (квант i0_step), у шума разбросаны до ±tol;  
    4) стабильность амплитуды: max(pk) - median(pk) <= 8 дБ;  
    5) слияние юбок: группа, чьи hits совпадают по времени (±0.6 с)  
       с более сильной — частичное совпадение того же сигнала.  
    Возвращает список (f_med, n_hits, t_first, pk_max)."""  
    hits = sorted(hits, key=lambda h: h[1])          # по частоте  
    groups = []  
    for t, f, pk in hits:  
        if groups and abs(f - groups[-1][0][1]) <= f_tol:  
            groups[-1].append((t, f, pk))  
        else:  
            groups.append([(t, f, pk)])  
    out = []  
    for g in groups:  
        ts = sorted(h[0] for h in g)  
        # оценка периода из самих hits: медиана интервалов между  
        # соседними hits, близких к номиналу (±0.1 с). У сигнала  
        # diffs кучные около истинного периода кадров (может отличаться  
        # от 2.496 на единицы мс — генератор/дрейф); у шума разбросаны.  
        diffs = [b - a for a, b in zip(ts, ts[1:])  
                 if abs(b - a - period) <= 0.1]  
        per = float(np.median(diffs)) if len(diffs) >= 2 else period  
        # hits, лежащие на лучшей решётке t0 + k*per  
        best_t0, on_grid = ts[0], []  
        for t0 in ts:  
            cur = [h for h in g  
                   if abs((h[0] - t0) / per  
                          - round((h[0] - t0) / per)) * per <= tol]  
            if len(cur) > len(on_grid):  
                on_grid, best_t0 = cur, t0  
        if len(on_grid) >= min_hits:  
            # этап 3 — стабильность фазы: остатки t mod per у сигнала  
            # кучные (±~20 мс — квант i0_step), у шума разбросаны до ±tol  
            resid = [((h[0] - best_t0) % per) for h in on_grid]  
            resid = [min(r, per - r) for r in resid]   # свёртка к [0, per/2]  
            if max(resid) - min(resid) > 0.10:  
                continue                    # фаза гуляет — шум  
            # этап 4 — стабильность амплитуды: у сигнала разброс pk  
            # 1-3 дБ, у шума — от порога до случайных значений  
            pks = [h[2] for h in on_grid]  
            if max(pks) - float(np.median(pks)) > 8.0:  
                continue                    # амплитуда гуляет — шум  
            f_med = float(np.median([h[1] for h in on_grid]))  
            pk_max = max(pks)  
            ts_g = sorted(h[0] for h in on_grid)  
            ts_all = sorted(h[0] for h in g)   # все hits группы — для слияния  
            out.append((f_med, len(on_grid), ts_g[0], pk_max, ts_all))  
    # слияние: если большинство hits слабой группы совпадает по времени  
    # (±0.6 с) с hits более сильной — это юбка того же сигнала  
    # (частичное совпадение на соседнем i0), а не вторая станция.  
    out.sort(key=lambda o: -o[3])  
    merged = []  
    for o in out:  
        dup = False  
        for m in merged:  
            common = sum(1 for t in o[4]  
                         if any(abs(t - tm) <= 0.6 for tm in m[4]))  
            if common >= max(2, len(o[4]) // 2):  
                dup = True  
                break  
        if not dup:  
            merged.append(o)  
    return [(f, n, t0, pk) for f, n, t0, pk, _ in merged]  

def main():  
    argv = sys.argv[1:]  
    wav = next((a for a in argv if not a.startswith('--')), None)  
    if wav is None:  
        sys.exit('usage: jtty_sync_scan.py file.wav '  
                 '[--fmin Hz] [--fmax Hz] [--thr-db N] [--hop-ms N] '  
                 '[--chunk-s N] [--hop-s N] [--min-hits N] [--max-peaks N]')  
    def opt(name, default):  
        flag = f'--{name}'  
        for a in argv:  
            if a.startswith(flag + '='):  
                return float(a.split('=', 1)[1])  
        if flag in argv:  
            i = argv.index(flag)  
            if i + 1 < len(argv) and not argv[i + 1].startswith('--'):  
                return float(argv[i + 1])  
        return default  
    fmin   = opt('fmin', 100.0)  
    fmax   = opt('fmax', 2900.0)  
    thr_db = opt('thr-db', 8.0)     # пик над медианой шума, дБ  
    chunk_s = opt('chunk-s', 4.0)  
    hop_s   = opt('hop-s', 1.5)  
    i0_step = max(1, int(opt('hop-ms', 2.0) * FS6 / 1000))  # сэмплы @6k  
    min_hits = int(opt('min-hits', 4))               # hits на решётке для confirm  
    max_peaks = int(opt('max-peaks', 8))             # cap кандидатов на чанк  
    diag_f = [float(v) for a in argv if a.startswith('--diag-f=')  
              for v in a.split('=', 1)[1].split(',')]  # частоты для отладки  
  
    fs, data = wavfile.read(wav)  
    if data.ndim > 1:  
        data = data[:, 0]  
    x = data.astype(np.float64)  
    if data.dtype == np.int16:  
        x /= 32767.0  
    elif np.abs(x).max() > 1.5:      # float-WAV вне [-1,1] — нормализуем  
        x /= np.abs(x).max()  
  
    # -> int16 @12k  
    if fs != FS_REF:  
        frac = Fraction(FS_REF / fs).limit_denominator(1000)  
        x = resample_poly(x, frac.numerator, frac.denominator)  
    iwave = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)  
  
    csync = gen_syncwave()  
    ja = max(3, int(fmin / DF2))  
    jb = min(NH2 - 6, int(fmax / DF2))   # +5 бинов запас под сглаживание  
  
    win = int(chunk_s * FS_REF)  
    hop = int(hop_s * FS_REF)  
    prof = {'fft': 0.0, 'median': 0.0, 'local_max': 0.0,  
            'nms': 0.0, 'row_nms': 0.0, 'bucket': 0.0}  
    hits = []                       # все кандидаты (t, f, pk_db)  
    hop6 = hop // 2                 # шаг чанка в сэмплах @6k  
    n6 = win // 2  
    # ana64a один раз на весь файл: каждая абсолютная позиция i0  
    # получает одно согласованное значение c0 — дедуп перекрытий  
    # становится точным (раньше per-chunk FFT давал разные c0 для  
    # одной и той же позиции в соседних чанках -> расходились hits).  
    c0_full = ana64a(iwave)  
    for w0 in range(0, len(iwave) - win + 1, hop):  
        w6 = w0 // 2  
        n_valid = min(n6, len(c0_full) - w6)  
        if n_valid <= 0:  
            break  
        c0 = c0_full[w6:w6 + n_valid]      # view, без копии  
        # сдвиги, уже покрытые предыдущим чанком: abs_i0 <= i0_max.  
        # Новые: i0 > i0_max - hop6 -> i0_min на сетке i0_step.  
        i0_min = max(0, n6 - N13 - hop6 + 1) if w0 else 0  
        for _spk, i0, j, pk_db in scan_chunk(c0, n_valid, csync, ja, jb,  
                                             i0_step, thr_db,  
                                             max_peaks=max_peaks,  
                                             diag_fs=diag_f,  
                                             prof=prof,  
                                             i0_min=i0_min):  
            t = w0 / FS_REF + i0 / FS6  
            f = j * DF2  
            if any(abs(t - h[0]) < 1.0 and abs(f - h[1]) < 3.0  
                   for h in hits):  
                continue  
            hits.append((t, f, pk_db))  
  
    # диагностика: сырые hits вблизи заданных частот (до confirm)  
    for t, f, p in hits:  
        if any(abs(f - df) < 5 for df in diag_f):  
            print(f'# hit t={t:7.2f}s f={f:8.2f}Hz pk={p:5.1f}dB',  
                  file=sys.stderr)  
  
    print(f"# prof: fft={prof['fft']:.1f}s median={prof['median']:.1f}s "  
          f"local_max={prof['local_max']:.1f}s nms={prof['nms']:.1f}s "  
          f"(row_nms={prof['row_nms']:.1f}s bucket={prof['bucket']:.1f}s) "  
          f"numba={_HAVE_NUMBA}", file=sys.stderr)  
  
    # confirm: только сигналы с периодом sync 2.496 с  
    for f_med, n, t0, pk in confirm_periodic(hits, min_hits=min_hits):  
        print(f"CONFIRMED f={f_med:8.2f}Hz  hits={n}  "  
              f"t_first={t0:7.2f}s  peak={pk:5.1f}dB")  
  
if __name__ == '__main__':  
    main()  

# Что делает  
# ana64a + gen_syncwave — взяты из decoders/jtty_reference.py без изменений.  
# scan_chunk — порт цикла do i0=0,nframe6/4,12 из jtty_decode.f90:114-137,  
# но сканирует весь чанк (i0 = 0..n_valid-N13), а не четверть кадра:  
# на каждом сдвиге — ВСЕ локальные максимумы (find_peaks, distance=5)  
# выше медианы на thr_db, не более max_peaks по мощности (multi-signal).  
# confirm_periodic — решётка 2.496 с + фильтры фазы/амплитуды + слияние  
# юбок по времён hits; вывод — только CONFIRMED-строки (f, hits, t, peak).  
#  
# Проверенная чувствительность (7 кадров, f0=953.125 Гц):  
#   -5 дБ -> peak 30.6 дБ, -15 -> 20.2, -18 -> 17.6, -20 -> 15.8; hits=6/7,  
#   ложных групп 0. Ошибка частоты ~0.24 Гц (треть бина).  
#  
# Ограничения этой версии  
# Частота — с точностью бина 0.732 Гц; параболическую интерполяцию можно  
# добавить из jtty_reference.py:604-614.  
# Дедуп hits в main — O(n^2) по списку; при --thr-db < 10 на длинных  
# файлах список раздувается — поднимать порог или переписать на сортировку.  
# Два маяка с синхронными кадрами (одна фаза sync) — слабый будет  
# подавлен слиянием юбок.  
# Производительность: FFT 8192 на каждый сдвиг i0 (шаг 2 мс -> ~1800 FFT  
# на 4-с чанк, ~7 с на 18-с файл). Для live — --hop-ms 8-16 (пик живёт  
# ±16 мс, пропусков не будет) или scipy.fft с планом.  
#  
# Генерация тестового файла:  
# python tools/gen_jtty_wav.py --snr -5 --out tools/jtty_snr-5.wav  
# Проверка:  
# python tools/jtty_sync_scan.py tools/jtty_snr-5.wav  
# ожидается одна строка CONFIRMED f≈953.1±1 Гц, hits≈6-7  
#  
# проверка на границе чувствительности:  
# python tools/gen_jtty_wav.py --snr -15 --out tools/jtty_snr-15.wav  
# python tools/jtty_sync_scan.py tools/jtty_snr-15.wav --thr-db 12  
# python tools/gen_jtty_wav.py --snr -20 --out tools/jtty_snr-20.wav  
# python tools/jtty_sync_scan.py tools/jtty_snr-20.wav  
# (на -20 дБ порог не поднимать: слабые sync-пики 9-12 дБ отсеются,  
#  hits < min_hits и сигнал потеряется; шум режут фильтры, не порог)  
#  
