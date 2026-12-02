# scanner/jtty_scan_lib.py — библиотечная часть JTTY band-сканера.  
# Копия tools/jtty_sync_scan.py без CLI: импортируется scanner/jtty_scan_proc.py.  
# Алгоритм идентичен offline-сканеру: ana64a -> scan_chunk (батч-FFT,  
# векторные пики, Numba-NMS) -> confirm_periodic (решётка 2.496 с).  
# НЕ редактировать отдельно от tools/jtty_sync_scan.py — правки алгоритма  
# вносить в оба файла или держать этот как единственный источник.  
  
import sys    
import time    
import numpy as np    
  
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
            for p in range(int(gi) - 1, int(s0) - 1, -1):  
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
  
  
# ============================================================================  
# ДЕКОД КАДРА — порт из decoders/jtty_reference.py (бит-в-бит).  
# Используется decoders/jtty_scan_decoder.py: сканер даёт (i0, f1),  
# здесь — верификация sync -> коррелятор payload -> list-WAVA -> CRC -> TEXT5.  
# ============================================================================  
  
N_DATA       = 46             # 34 payload + 12 CRC  
PAYLOAD_BITS = 34  
CRC_BITS     = 12  
NU           = 9              # memory_nu, K=10  
NSTATES      = 1 << NU        # 512  
G0, G1       = 0o1167, 0o1545  
REG_MASK     = (1 << (NU + 1)) - 1  
STATE_MASK   = NSTATES - 1  
CRC_POLY     = 0x80F  
CRC_TOP      = 1 << (CRC_BITS - 1)  
CRC_MASK     = (1 << CRC_BITS) - 1  
ALPHABET     = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ +-./?!\"#$%,&*()_'=[]{}<>|:;"  
NEG_INF      = -1.0e30  
  
COHERENT_LENGTHS = (1, 2, 4)  
CIRCULAR_PASSES  = 2  
PER_STATE_WIDTH  = 4  
MAX_HYPOTHESES   = 4  
RESERVED_BIT     = 33         # 1-based  
  
  
def gen_ctones(nss=NSS):  
    """Эталоны 4 тонов для коррелятора (gen_ctones.f90)."""  
    twopi = 2.0 * np.pi  
    baud = FS6 / nss  
    dt = 1.0 / FS6  
    ct = np.zeros((nss, 4), dtype=np.complex128)  
    for i in range(4):  
        phi = 0.0  
        dphi = twopi * i * baud * dt  
        for j in range(nss):  
            ct[j, i] = complex(np.cos(phi), np.sin(phi))  
            phi += dphi  
    return ct  
  
  
def twkfreq(x, df_hz, fs=FS6):  
    """Сдвиг частоты комплексного сигнала (twkfreq.f90)."""  
    n = np.arange(len(x))  
    return x * np.exp(2j * np.pi * df_hz * n / fs)  
  
  
def _db(x):  
    return 10.0 * np.log10(x) if x > 0 else -99.0  
  
  
def _nint(x):  
    """Fortran NINT: half away from zero."""  
    return int(np.floor(x + 0.5)) if x >= 0 else -int(np.floor(-x + 0.5))  
  
  
# --- TBCC: таблицы переходов -------------------------------------------------  
def _parity(v):  
    return bin(v).count('1') & 1  
  
  
def _tbcc_transition(state, bit):  
    reg = ((state << 1) | bit) & REG_MASK  
    b0 = _parity(reg & G0)  
    b1 = _parity(reg & G1)  
    return reg & STATE_MASK, 2 * b0 + (b0 ^ b1)  
  
  
_NEXT = np.zeros((NSTATES, 2), dtype=np.int32)  
_TONE = np.zeros((NSTATES, 2), dtype=np.int32)  
for _s in range(NSTATES):  
    for _b in range(2):  
        _NEXT[_s, _b], _TONE[_s, _b] = _tbcc_transition(_s, _b)  
  
  
def _coherent_metric(corr, first_symbol, tones):  
    s = 0j  
    for off, t in enumerate(tones):  
        s += corr[t, first_symbol + off]  
    return (s.real * s.real + s.imag * s.imag) / len(tones)  
  
  
def _tailbiting_state(bits):  
    st = 0  
    for i in range(N_DATA - NU, N_DATA):  
        st = ((st << 1) | bits[i]) & STATE_MASK  
    return st  
  
  
def _crc_valid(bits):  
    reg = 0  
    for i in range(N_DATA):  
        reg ^= bits[i] << (CRC_BITS - 1)  
        if reg & CRC_TOP:  
            reg = ((reg << 1) ^ CRC_POLY) & CRC_MASK  
        else:  
            reg = (reg << 1) & CRC_MASK  
    return reg == 0  
  
  
def _candidate_identity(bits):  
    ident = 0  
    for i in range(N_DATA):  
        if bits[i]:  
            ident |= 1 << i  
    return ident  
  
  
def _score_candidate(corr, coherent_length, bits):  
    start = _tailbiting_state(bits)  
    end = start  
    metric = 0.0  
    for bs in range(0, N_DATA, coherent_length):  
        bl = min(coherent_length, N_DATA - bs)  
        tones = []  
        for off in range(bl):  
            end, t = _NEXT[end, bits[bs + off]], _TONE[end, bits[bs + off]]  
            tones.append(int(t))  
        metric += _coherent_metric(corr, bs, tones)  
    return metric, end == start  
  
  
def _survivor_precedes(cand, sv, prefix_length):  
    if cand[1] != sv[1]:  
        return cand[1] > sv[1]  
    if cand[2] != sv[2]:  
        return cand[2] < sv[2]  
    for i in range(prefix_length):  
        if cand[3][i] != sv[3][i]:  
            return cand[3][i] < sv[3][i]  
    return False  
  
  
def _insert_survivor(lst, cand, width, prefix_length):  
    for i, sv in enumerate(lst):  
        if not sv[0]:  
            continue  
        if sv[2] != cand[2]:  
            continue  
        if sv[3][:prefix_length] != cand[3][:prefix_length]:  
            continue  
        if cand[1] <= sv[1]:  
            return  
        del lst[i]  
        break  
    pos = len(lst)  
    for i, sv in enumerate(lst):  
        if (not sv[0]) or _survivor_precedes(cand, sv, prefix_length):  
            pos = i  
            break  
    if pos >= width:  
        return  
    lst.insert(pos, cand)  
    del lst[width:]  
  
  
if _HAVE_NUMBA:  
    @njit(cache=True)  
    def _nb_precedes(cm, co, cb, sm, so, sb, prefix):  
        if cm != sm:  
            return cm > sm  
        if co != so:  
            return co < so  
        for i in range(prefix):  
            if cb[i] != sb[i]:  
                return cb[i] < sb[i]  
        return False  
  
    @njit(cache=True)  
    def _nb_insert(met, org, bits, cnt, cm, co, cb, width, prefix):  
        for i in range(cnt):  
            if org[i] != co:  
                continue  
            same = True  
            for j in range(prefix):  
                if bits[i, j] != cb[j]:  
                    same = False  
                    break  
            if same:  
                if cm <= met[i]:  
                    return cnt  
                for k in range(i, cnt - 1):  
                    met[k] = met[k + 1]  
                    org[k] = org[k + 1]  
                    bits[k, :] = bits[k + 1, :]  
                cnt -= 1  
                break  
        pos = cnt  
        for i in range(cnt):  
            if _nb_precedes(cm, co, cb, met[i], org[i], bits[i], prefix):  
                pos = i  
                break  
        if pos >= width:  
            return cnt  
        n = cnt if cnt < width else width - 1  
        for k in range(n, pos, -1):  
            met[k] = met[k - 1]  
            org[k] = org[k - 1]  
            bits[k, :] = bits[k - 1, :]  
        met[pos] = cm  
        org[pos] = co  
        bits[pos, :] = cb  
        return cnt + 1 if cnt < width else width  
  
    @njit(cache=True)  
    def _nb_trellis(bend, bmet, bbits, bstarts, blens, bcounts,  
                    reserved0, width, passes, ndata):  
        ns = 512  
        pm = np.zeros((ns, width))  
        po = np.zeros((ns, width), np.int32)  
        pb = np.zeros((ns, width, ndata), np.int8)  
        pc = np.zeros(ns, np.int32)  
        cm_ = np.zeros((ns, width))  
        co_ = np.zeros((ns, width), np.int32)  
        cb_ = np.zeros((ns, width, ndata), np.int8)  
        cc = np.zeros(ns, np.int32)  
        for s in range(ns):  
            pc[s] = 1  
            po[s, 0] = s  
        for _ in range(passes):  
            for s in range(ns):  
                for i in range(pc[s]):  
                    po[s, i] = s  
                    pb[s, i, :] = 0  
            for bi in range(len(bstarts)):  
                bs = bstarts[bi]  
                bl = blens[bi]  
                bc = bcounts[bi]  
                has_res = bs <= reserved0 < bs + bl  
                cc[:] = 0  
                for s in range(ns):  
                    for i in range(pc[s]):  
                        m0 = pm[s, i]  
                        o0 = po[s, i]  
                        for w in range(bc):  
                            if has_res and bbits[bi, w, reserved0 - bs] != 0:  
                                continue  
                            es = int(bend[bi, s, w])  
                            ext = pb[s, i].copy()  
                            for o in range(bl):  
                                ext[bs + o] = bbits[bi, w, o]  
                            cc[es] = _nb_insert(  
                                cm_[es], co_[es], cb_[es], cc[es],  
                                m0 + bmet[bi, s, w], o0, ext,  
                                width, bs + bl)  
                pm, cm_ = cm_, pm  
                po, co_ = co_, po  
                pb, cb_ = cb_, pb  
                pc, cc = cc, pc  
        return pm, po, pb, pc  
  
  
def list_wava(corr, coherent_length, prune_reserved_zero=True):  
    """jtty_tbcc_list_wava — бит-в-бит порт. corr: (4,46) complex.  
    Возвращает (cands, pool_count)."""  
    block_count = (N_DATA + coherent_length - 1) // coherent_length  
  
    block_starts, block_lengths = [], []  
    branch_bits, branch_end, branch_met = [], [], []  
    for bi in range(block_count):  
        bs = bi * coherent_length  
        bl = min(coherent_length, N_DATA - bs)  
        block_starts.append(bs)  
        block_lengths.append(bl)  
        bcount = 1 << bl  
        bb = [[(w >> (bl - 1 - o)) & 1 for o in range(bl)]  
              for w in range(bcount)]  
        be = np.zeros((NSTATES, bcount), np.int32)  
        bm = np.zeros((NSTATES, bcount))  
        for w in range(bcount):  
            ib = bb[w]  
            for s in range(NSTATES):  
                st, tones = s, []  
                for o in range(bl):  
                    tones.append(int(_TONE[st, ib[o]]))  
                    st = _NEXT[st, ib[o]]  
                be[s, w] = st  
                bm[s, w] = _coherent_metric(corr, bs, tones)  
        branch_bits.append(bb)  
        branch_end.append(be)  
        branch_met.append(bm)  
  
    if _HAVE_NUMBA and prune_reserved_zero:  
        maxbc = max(1 << bl for bl in block_lengths)  
        bend = np.zeros((block_count, NSTATES, maxbc), np.int32)  
        bmet = np.zeros((block_count, NSTATES, maxbc))  
        bbits = np.zeros((block_count, maxbc, N_DATA), np.int8)  
        bstarts = np.array(block_starts, np.int32)  
        blens = np.array(block_lengths, np.int32)  
        bcounts = np.array([1 << bl for bl in block_lengths], np.int32)  
        for bi in range(block_count):  
            bc = int(bcounts[bi])  
            bend[bi, :, :bc] = branch_end[bi]  
            bmet[bi, :, :bc] = branch_met[bi]  
            for w in range(bc):  
                bbits[bi, w, :block_lengths[bi]] = branch_bits[bi][w]  
        pm, po, pb, pc = _nb_trellis(  
            bend, bmet, bbits, bstarts, blens, bcounts,  
            RESERVED_BIT - 1, PER_STATE_WIDTH, CIRCULAR_PASSES, N_DATA)  
        previous = [[[True, float(pm[s, i]), int(po[s, i]),  
                      pb[s, i].tolist()]  
                     for i in range(int(pc[s]))]  
                    for s in range(NSTATES)]  
    else:  
        previous = [[] for _ in range(NSTATES)]  
        for s in range(NSTATES):  
            previous[s] = [[True, 0.0, s, [0] * N_DATA]]  
        for _wrap in range(CIRCULAR_PASSES):  
            for s in range(NSTATES):  
                for sv in previous[s]:  
                    if sv[0]:  
                        sv[2] = s  
                        sv[3] = [0] * N_DATA  
            for bi in range(block_count):  
                bs, bl = block_starts[bi], block_lengths[bi]  
                bcount = 1 << bl  
                contains_reserved = (bs <= RESERVED_BIT - 1 < bs + bl)  
                current = [[] for _ in range(NSTATES)]  
                for s in range(NSTATES):  
                    for sv in previous[s]:  
                        if not sv[0]:  
                            continue  
                        for w in range(bcount):  
                            if prune_reserved_zero and contains_reserved and \
                               branch_bits[bi][w][RESERVED_BIT - 1 - bs] != 0:  
                                continue  
                            es = int(branch_end[bi][s, w])  
                            ext = [True, sv[1] + branch_met[bi][s, w],  
                                   sv[2], sv[3][:]]  
                            ext[3][bs:bs + bl] = branch_bits[bi][w]  
                            _insert_survivor(current[es], ext,  
                                             PER_STATE_WIDTH, bs + bl)  
                previous = current  
  
    pool = {}  
    for s in range(NSTATES):  
        for sv in previous[s]:  
            if not sv[0] or sv[2] != s:  
                continue  
            ident = _candidate_identity(sv[3])  
            if ident in pool:  
                if sv[1] > pool[ident][3] or \
                   (sv[1] == pool[ident][3] and s < pool[ident][4]):  
                    pool[ident][3], pool[ident][4] = sv[1], s  
                continue  
            cm, closed = _score_candidate(corr, coherent_length, sv[3])  
            if not closed:  
                raise RuntimeError('closed TBCC survivor failed clean scoring')  
            pool[ident] = [sv[3], ident, cm, sv[1], s, _crc_valid(sv[3])]  
  
    cands = sorted(pool.values(),  
                   key=lambda c: (-c[2], c[1], c[4], -c[3]))  
    return cands[:MAX_HYPOTHESES], len(pool)  
  
  
def jtty_tbcc_decode(zsym, zhalf):  
    """Лестница L=1,2,4 на zsym, затем L=1 на zhalf.  
    -> (payload34|None, success, result-dict)."""  
    result = dict(accepted_hypothesis_rank=0, exported_candidate_count=0,  
                  circular_candidate_count=0, coherent_block_length=0,  
                  evaluated_rung_count=0, accepted_identity=0,  
                  accepted_metric=NEG_INF,  
                  used_half_symbol_observation=False)  
  
    for rung, cl in enumerate(COHERENT_LENGTHS, start=1):  
        cands, pool_count = list_wava(zsym, cl)  
        result['exported_candidate_count'] = len(cands)  
        result['circular_candidate_count'] = pool_count  
        result['coherent_block_length'] = cl  
        for rank, c in enumerate(cands, start=1):  
            if not c[5]:  
                continue  
            if all(b == 0 for b in c[0][:PAYLOAD_BITS]):  
                break  
            result.update(accepted_hypothesis_rank=rank,  
                          accepted_identity=c[1],  
                          accepted_metric=c[2],  
                          evaluated_rung_count=rung)  
            return c[0][:PAYLOAD_BITS], True, result  
  
    cands, pool_count = list_wava(zhalf.astype(np.complex128), 1)  
    result['exported_candidate_count'] = len(cands)  
    result['circular_candidate_count'] = pool_count  
    result['coherent_block_length'] = 1  
    for rank, c in enumerate(cands, start=1):  
        if not c[5]:  
            continue  
        if all(b == 0 for b in c[0][:PAYLOAD_BITS]):  
            break  
        result.update(accepted_hypothesis_rank=rank,  
                      accepted_identity=c[1],  
                      accepted_metric=c[2],  
                      evaluated_rung_count=4,  
                      used_half_symbol_observation=True)  
        return c[0][:PAYLOAD_BITS], True, result  
  
    result['evaluated_rung_count'] = 4  
    return None, False, result  
  
  
def correlate_payload(c1, payload_start, nss=NSS):  
    """zsym (4,46) complex, zhalf (4,46) real."""  
    ref = np.exp(2j * np.pi * np.outer(np.arange(4), np.arange(nss)) / nss)  
    zsym = np.zeros((4, N_DATA), dtype=np.complex128)  
    zhalf = np.zeros((4, N_DATA))  
    half = nss // 2  
    avail = min(N_DATA, (len(c1) - payload_start) // nss)  
    for sym in range(avail):  
        first = payload_start + sym * nss  
        seg = c1[first:first + nss]  
        z = np.conj(ref) @ seg  
        zsym[:, sym] = z  
        e = np.abs(ref[:, :half] @ np.conj(seg[:half])) ** 2 + \
            np.abs(ref[:, half:] @ np.conj(seg[half:])) ** 2  
        zhalf[:, sym] = np.sqrt(e)  
    return zsym, zhalf  
  
  
def unpack_payload(payload34):  
    """34 бита MSB-first -> (text, eom, valid)."""  
    atom = 0  
    for i in range(32):  
        atom = (atom << 1) | payload34[i]  
    reserved = payload34[32]  
    eom = payload34[33]  
    if reserved != 0 or atom == 0 or (atom & 0x03) != 3:  
        return '', eom, False  
    packed = atom >> 2  
    chars = []  
    for i in range(4, -1, -1):  
        idx = (packed >> (6 * i)) & 0x3F  
        chars.append(ALPHABET[idx])  
    return ''.join(chars), eom, True  
  
  
# --- точка входа для JttyScanDecoder ------------------------------------------  
_CTONES = gen_ctones(NSS)          # эталоны тонов — один раз на модуль  
  
  
def decode_frame(c0, i0, f1, n_valid, smin=3.0, soft_min=0.45):  
    """Декод одного кадра по известным (i0, f1) из scan_chunk.  
  
    c0      — complex @6k (ana64a), длина >= n_valid  
    i0      — начало sync-слова, сэмплы @6k  
    f1      — частота первого тона, Гц (уже с интерполяцией, если есть)  
    n_valid — число валидных сэмплов в c0  
    smin    — порог ssnr, дБ  
    soft_min— порог мягкого гейта (доля энергии на sync-тонах)  
  
    Возвращает dict(text, f1, snr, nsync, eom, tbcc) или None —  
    кадр не прошёл гейт/FEC. AFC: caller берёт res['f1'] - f0."""  
    nframe6 = 59 * NSS  
    if i0 < 0 or i0 + nframe6 > n_valid:  
        return None  
  
    c1 = twkfreq(c0[:n_valid], -f1)  
  
    # --- верификация sync: 13 символов против IS13 ---  
    pt = pa = 0.0  
    irx = [-1] * 13  
    for j in range(13):  
        s0 = i0 + j * NSS  
        if s0 + NSS > n_valid:  
            break  
        pow4 = np.abs(np.conj(_CTONES).T @ c1[s0:s0 + NSS]) ** 2  
        irx[j] = int(np.argmax(pow4))  
        pt += pow4[IS13[j]]  
        pa += pow4.sum()  
    nsync = sum(1 for j in range(13) if irx[j] == IS13[j])  
    pn = (pa - pt) / 3.0  
    ssnr = _db(pt / pn) if pn > 0 else -99.0  
  
    soft = pt / pa if pa > 0 else 0.0  
    gate = (nsync > 6 and ssnr > smin) or \
           (soft > soft_min and ssnr > smin - 3.0)  
    if not gate:  
        return None  
  
    # --- payload: 46 символов -> list-WAVA -> CRC -> TEXT5 ---  
    pstart = i0 + 13 * NSS  
    zsym, zhalf = correlate_payload(c1, pstart)  
    payload, ok, tbcc_res = jtty_tbcc_decode(zsym, zhalf)  
    if not ok:  
        return None  
    text, eom, valid = unpack_payload(payload)  
    if not valid:  
        return None  
    return dict(text=text, f1=f1, snr=ssnr, nsync=nsync,  
                eom=eom, tbcc=tbcc_res)  
