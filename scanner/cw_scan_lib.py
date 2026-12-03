# scanner/cw_scan_lib.py — библиотечная часть CW band-сканера (v6.3).  
# Чистое ядро без multiprocessing:  
#   спектральные кандидаты -> огибающая (гетеродин + zero-phase LPF +  
#   resample_poly с FIR по kaiserord) -> run-length сегментация ->  
#   итерационная частотная поправка по фазе baseband ->  
#   оценка достоверности CW по 4 группам признаков.  
#  
# Спектральный этап только находит кандидатов; решение принимается по  
# временной структуре. Обязательные гейты не обходятся суммарным баллом.  
#  
# Политика при fsk_valid=False (явная, консервативная):  
#   неизмеренный FSK-тест + неоднозначный dit -> отказ  
#   FSK_UNVERIFIED_AMBIGUOUS_DIT. Неизмеренный FSK при определённом dit  
#   даёт q_fsk=0.5 (штраф, но не запрет).  
#  
# cfg['diag_fsk']=True: FSK-диагностика выполняется ДО keying-гейтов —  
# для офлайн-анализа спектрального этапа. Live-режим: FSK только для  
# кандидатов, прошедших дешёвые CW-гейты.  
  
import numpy as np  
from dataclasses import dataclass, field  
from scipy.signal import (lfilter, filtfilt, firwin, resample_poly,  
                          kaiserord)  
  
# --- параметры по умолчанию (переопределяются cfg из config.py) ---------  
DEF = dict(  
    thr_db          = 8.0,     # порог пика над шумом, дБ  
    max_bw_hz       = 60.0,    # предпочтительная ширина пика (не абсолют)  
    max_candidates  = 16,      # cap кандидатов по SNR  
    nms_hz          = 30.0,    # радиус NMS: один кандидат на несущую  
    lpf_hz          = 60.0,    # полоса канального LPF (zero-phase)  
    aa_cut_hz       = 75.0,    # срез FIR-антиалиасинга перед децимацией  
    aa_trans_hz     = 20.0,    # переходная полоса FIR (75..95 Гц)  
    aa_ripple_db    = 60.0,    # подавление внеполосных, дБ  
    env_win_ms      = 5.0,     # шаг децимации -> ~200 отс/с  
    freq_refine_hz  = 20.0,    # макс. поправка частоты от центроида  
    refine_tol_hz   = 0.5,     # остаток offset для сходимости поправки  
    refine_max_iter = 3,  
    refine_max_stab = 15.0,    # разброс фазы выше — поправку не доверяем  
    min_snr_db      = 8.0,     # обязательный гейт SNR  
    min_on_off_db   = 6.0,     # обязательный гейт ON/OFF contrast  
    min_pulses      = 3,       # обязательный гейт: ПОЛНЫХ импульсов  
    min_gaps        = 2,       # обязательный гейт: внутренних пауз  
    tone_min_ms     = 20.0,    # мин. длительность тона  
    tone_max_ms     = 800.0,   # макс. длительность тона  
    gap_max_ms      = 2000.0,  # макс. внутренняя пауза  
    debounce_ms     = 20.0,    # сегменты короче — удалить/сшить  
    duty_max        = 0.85,    # макс. доля key_down (гейт, не score)  
    hyst_hi         = 0.6,     # гистерезис OFF->ON  
    hyst_lo         = 0.4,     # гистерезис ON->OFF  
    morse_tol       = 0.30,    # допуск отношений 1:3 dit  
    dit_min_ms      = 25.0,    # диапазон гипотез dit  
    dit_max_ms      = 240.0,  
    dit_refit_iter  = 3,       # итерации назначение->МНК->переназначение  
    jtty_step_hz    = 31.25,   # шаг тонов JTTY (4-FSK)  
    rtty_shift_hz   = 170.0,   # разнос mark/space RTTY  
    fsk_veto        = 0.7,     # fsk_score выше — критический признак  
    dit_min_conf    = 0.25,    # ниже — dit считается неоднозначным    
    morse_min_score = 0.5,     # ниже — интервалы не согласованы с    
                               # структурой Морзе (гейт, не score)    
    dit_merge_tol   = 0.15,    # слияние близких гипотез dit  
    fsk_min_frames  = 20,      # мин. активных кадров для измеренного FSK  
    fsk_min_conf    = 10,      # мин. уверенных кадров для dyn-измерения  
    q_threshold     = 0.70,    # порог взвешенной оценки  
    w_signal        = 0.25,    # веса групп признаков  
    w_timing        = 0.30,  
    w_morse         = 0.25,  
    w_fsk           = 0.20,  
    stab_min_pairs  = 40,      # мин. фазовых пар для offset (~200 мс  
                             # суммарно, не обязательно непрерывно)  
    stab_min_segs   = 2,       # мин. независимых ON-фрагментов для stab  
    stab_erode_ms   = 10.0,    # эрозия ON-маски от фронтов  
    stft_nfft       = 2048,    # длинная STFT: 7.8125 Гц/бин  
    dyn_win_ms      = 32.0,    # окно когерентных корреляторов (~символ)  
    dyn_min_dwell_ms = 18.0,   # ниже символа JTTY 32 мс — одиночные  
                               # символы не должны сшиваться
    dyn_guard_step  = 1.0,     # guard-каналы за краями решётки, в шагах  
    diag_fsk        = False,   # True: FSK-диагностика до keying-гейтов  
)  
  
  
# ======================================================================  
# Структуры результата  
# ======================================================================  
  
@dataclass  
class CwCandidate:  
    freq_hz: float  
    snr_db: float  
    bw_hz: float  
    suppressed_reason: str = ''   # 'NMS' / 'CANDIDATE_LIMIT' — исключён  
    warning: str = ''             # 'WIDE_LOW_SNR' — остаётся в работе  
  
  
@dataclass  
class CwReport:  
    freq_hz: float  
    confirmed: bool = False  
    reject_reason: str = ''  
    # спектральный этап  
    candidate_snr_db: float = 0.0  
    candidate_bw_hz: float = 0.0  
    # частота  
    freq_offset_hz: float = 0.0      # остаточная расстройка f_refined  
    freq_stability_hz: float = -1.0  # -1 = не измерено  
    freq_refine_status: str = ''     # CONVERGED/NO_DATA/UNSTABLE/...  
    freq_refine_iters: int = 0  
    # keying    
    n_pulses: int = 0    
    n_gaps: int = 0    
    n_valid_gaps: int = 0            # паузы в пределах gap_max_ms    
    # индексы в iwave (0 = начало окна), НЕ абсолютные индексы потока    
    pulse_starts_samples: list = field(default_factory=list)    
                                     # начала ПОЛНЫХ ON-сегментов    
    valid_keying_starts: list = field(default_factory=list)    
                                     # то же, только прошедшие    
                                     # keying-гейты (для heartbeat    
                                     # и MIN_HITS в cw_scan_proc)    
    duty: float = 0.0                # по всему окну (диагностика)  
    duty_complete: float = 0.0       # только полные сегменты  
    on_off_db: float = 0.0  
    agc_range_db: float = 0.0        # диагностика следящего AGC  
    # морзе  
    dit_ms: float = 0.0              # 0 = неоднозначно  
    dit_confidence: float = 0.0  
    morse_score: float = 0.0  
    grid32_score: float = 0.0        # только диагностика  
    # анти-FSK  
    fsk_valid: bool = False          # False = тест не проводился/не измерен  
    fsk_score: float = 0.0  
    fsk_reject_reason: str = 'NOT_RUN'  
    fsk_hypothesis: str = ''  
    # итог  
    q_signal: float = 0.0  
    q_timing: float = 0.0  
    q_morse: float = 0.0  
    q_fsk: float = 0.0  
    quality_score: float = 0.0  
  
  
# ======================================================================  
# 1. Спектральный поиск кандидатов  
# ======================================================================  
  
def find_narrow_peaks(power_db, noise_db, hzb, cfg=DEF):  
    """Локальные пики над шумом -> кандидаты CW.  
  
    power_db, noise_db — спектр и шумовой фон (noise_db скаляр или вектор  
    той же длины). Начальная частота — спектральный центроид пика по  
    линейной избыточной мощности max(10^(P/10)-10^(N/10), 0) — корректно  
    на наклонном фоне. Ширина max_bw_hz — предпочтительный критерий:  
    расширенный пик с высоким SNR допускается (warning='WIDE_LOW_SNR').  
    NMS: подавление только относительно ВЫБРАННЫХ кандидатов — цепочного  
    подавления нет. Подавленные возвращаются с suppressed_reason.  
    """  
    power_db = np.asarray(power_db, dtype=np.float64)  
    scalar_noise = np.isscalar(noise_db) or np.ndim(noise_db) == 0  
    if not scalar_noise:  
        noise_db = np.asarray(noise_db, dtype=np.float64)  
    thr = cfg['thr_db']  
    above = power_db > (float(noise_db) if scalar_noise  
                        else noise_db) + thr  
    cands = []  
    n = len(power_db)  
    i = 0  
    while i < n:  
        if not above[i]:  
            i += 1  
            continue  
        j = i  
        while j + 1 < n and above[j + 1]:  
            j += 1  
        pk = i + int(np.argmax(power_db[i:j + 1]))  
        if scalar_noise:  
            noise_slice = float(noise_db)  
            local_noise = noise_slice  
            n_lin = 10.0 ** (noise_slice / 10.0)  
        else:  
            noise_slice = noise_db[i:j + 1]  
            local_noise = float(noise_db[pk])  
            n_lin = np.power(10.0, noise_slice / 10.0)  
        snr = float(power_db[pk] - local_noise)  
        bw = (j - i + 1) * hzb  
        # центроид по линейной избыточной мощности  
        p_lin = np.power(10.0, power_db[i:j + 1] / 10.0)  
        w = np.maximum(p_lin - n_lin, 0.0)  
        if w.sum() > 0:  
            centroid = float(np.dot(np.arange(i, j + 1), w) / w.sum())  
            f_hz = centroid * hzb  
        else:  
            f_hz = pk * hzb  
        c = CwCandidate(freq_hz=f_hz, snr_db=snr, bw_hz=bw)  
        if bw > cfg['max_bw_hz']:  
            c.warning = 'WIDE_LOW_SNR'   # диагностика, кандидат в работе  
        cands.append(c)  
        i = j + 1  
    # NMS: только относительно выбранных — без цепочного подавления  
    cands.sort(key=lambda c: -c.snr_db)  
    selected = []  
    for c in cands:  
        if any(abs(c.freq_hz - k.freq_hz) < cfg['nms_hz']  
               for k in selected):  
            c.suppressed_reason = 'NMS'  
        else:  
            selected.append(c)  
    # cap по SNR  
    if len(selected) > cfg['max_candidates']:  
        for c in selected[cfg['max_candidates']:]:  
            c.suppressed_reason = 'CANDIDATE_LIMIT'  
        selected = selected[:cfg['max_candidates']]  
    return sorted(selected + [c for c in cands  
                              if c.suppressed_reason],  
                  key=lambda c: c.freq_hz)  
  
  
# ======================================================================  
# 2. Огибающая канала: гетеродин + LPF + децимация  
# ======================================================================  
  
def _chan_lpf(fs, cfg):  
    """Однополюсный LPF канала (коэффициенты для filtfilt — zero-phase,  
    фронты keying симметричны)."""  
    a = 1.0 - np.exp(-2.0 * np.pi * cfg['lpf_hz'] / fs)  
    return [a], [1.0, a - 1.0]  
  
  
def _decimate_fir(z, dec, fs, cfg):  
    """Децимация complex baseband: FIR по kaiserord (подавление  
    aa_ripple_db, переход aa_trans_hz) + resample_poly — корректная  
    временная привязка и компенсация групповой задержки."""  
    cutoff = min(cfg['aa_cut_hz'], 0.45 * fs / dec)  
    ntap, beta = kaiserord(cfg['aa_ripple_db'],  
                           cfg['aa_trans_hz'] / (fs / 2.0))  
    ntap = max(ntap, 3) | 1  
    h = firwin(ntap, cutoff, fs=fs, window=('kaiser', beta))  
    return resample_poly(z, 1, dec, window=h)  
  
  
def envelope_at(iwave, fs, f_hz, cfg=DEF):  
    """z[n] = LPF{x[n]·exp(-j2πf·n/fs)}; env = |z|; децимация до ~200 Гц.  
  
    Возвращает (env, z_dec, fs_env): комплексный baseband сохраняется —  
    фаза нужна для freq_stability/refine_frequency.  
    """  
    x = np.asarray(iwave, dtype=np.float64)  
    n = len(x)  
    t = np.arange(n) / fs  
    z = x * np.exp(-2j * np.pi * f_hz * t)  
    b, a = _chan_lpf(fs, cfg)  
    z = filtfilt(b, a, z)  
    dec = max(1, int(round(fs * cfg['env_win_ms'] / 1000.0)))  
    fs_env = fs / dec  
    z_dec = _decimate_fir(z, dec, fs, cfg)  
    return np.abs(z_dec), z_dec, fs_env  
  
  
# ======================================================================  
# 3. Частотная оценка по фазе baseband  
# ======================================================================  
  
def freq_stability(z_dec, fs_env, on_mask, env, cfg=DEF):  
    """Остаточное смещение и стабильность частоты по комплексному  
    baseband на ON-участках.  
  
    Маска эродируется от фронтов (stab_erode_ms). Пары отсчётов —  
    только где ОБА конца внутри эродированной маски. Минимальная  
    амплитуда — 20% медианы ON. Требования раздельные:  
    offset — stab_min_pairs фазовых пар суммарно;  
    stability — дополнительно stab_min_segs независимых фрагментов  
    (стартов эродированной маски).  
    Возвращает (offset_hz, stab_hz); не измерено -> None.  
    """  
    k = max(1, int(round(cfg['stab_erode_ms'] / 1000.0 * fs_env)))  
    m = np.asarray(on_mask, dtype=bool)  
    if len(m) > 2 * k:  
        er = np.convolve(m.astype(np.int32),  
                         np.ones(2 * k + 1, dtype=np.int32),  
                         mode='same') == (2 * k + 1)  
    else:  
        er = m.copy()  
    pair_mask = er[:-1] & er[1:]  
    if np.count_nonzero(pair_mask) < cfg['stab_min_pairs']:  
        return None, None  
    # независимые фрагменты — старты эродированной маски  
    prev = np.concatenate([[False], er[:-1]])   # без wraparound    
    n_segs = int(np.count_nonzero(er & ~prev))    
    # минимальная амплитуда — 20% медианы ON  
    a_on = env[er]  
    if len(a_on) == 0:  
        return None, None  
    a_min = 0.2 * float(np.median(a_on))  
    ok_amp = (env[:-1] > a_min) & (env[1:] > a_min)  
    pm = pair_mask & ok_amp  
    if np.count_nonzero(pm) < cfg['stab_min_pairs']:  
        return None, None  
    dphi = np.angle(z_dec[1:][pm] * np.conj(z_dec[:-1][pm]))  
    df = dphi * fs_env / (2.0 * np.pi)  
    offset = float(np.median(df))  
    if n_segs < cfg['stab_min_segs']:  
        return offset, None  
    stab = float(np.median(np.abs(df - offset)) * 1.4826)  # MAD->sigma  
    return offset, stab  
  
  
def refine_frequency(iwave, fs, f_centroid, cfg=DEF):  
    """Итерационная поправка частоты по остаточному offset.  
  
    f += offset, пока |offset| > refine_tol_hz; не более refine_max_iter  
    итераций и не дальше freq_refine_hz от центроида. Поправка не  
    применяется при stab > refine_max_stab (хаотичная фаза FSK).  
    После последнего обновления f выполняется ЗАКЛЮЧИТЕЛЬНОЕ измерение —  
    возвращаемый offset всегда соответствует возвращаемой частоте.  
    Возвращает (f_refined, offset_hz, stab_hz, iters, converged, status).  
    status: CONVERGED / NO_DATA / UNSTABLE / MAX_ITER / MAX_DEVIATION.  
    """  
    f = float(f_centroid)  
    offset = 0.0  
    stab = None  
    status = 'NO_DATA'  
    converged = False  
    it_done = 0  
    for it in range(cfg['refine_max_iter']):  
        it_done = it + 1  
        env, z_dec, fs_env = envelope_at(iwave, fs, f, cfg)  
        thr = np.percentile(env, 60)  
        on_mask = env > thr  
        off, stab = freq_stability(z_dec, fs_env, on_mask, env, cfg)  
        if off is None:  
            status = 'NO_DATA'  
            converged = False  
            break  
        if abs(off) <= cfg['refine_tol_hz']:  
            offset = off  
            status = 'CONVERGED'  
            converged = True  
            break  
        if stab is not None and stab > cfg['refine_max_stab']:  
            offset = off  
            status = 'UNSTABLE'  
            break  
        f_new = f + off  
        if abs(f_new - f_centroid) > cfg['freq_refine_hz']:  
            f_new = f_centroid + np.sign(off) * cfg['freq_refine_hz']  
            f = f_new  
            status = 'MAX_DEVIATION'  
            # заключительное измерение на новой частоте  
            env, z_dec, fs_env = envelope_at(iwave, fs, f, cfg)  
            thr = np.percentile(env, 60)  
            on_mask = env > thr  
            off2, stab2 = freq_stability(z_dec, fs_env, on_mask, env,    
                                         cfg)    
            if off2 is not None:    
                offset = off2    
                stab = stab2    
            else:    
                offset = None   # нет измерения на финальной частоте    
                stab = None    
            break    
        f = f_new  
        offset = off  
        status = 'MAX_ITER'    
    # если цикл завершился по исчерпанию итераций с обновлением f —  
    # заключительное измерение для согласованной пары (f, offset)  
    if status == 'MAX_ITER':  
        env, z_dec, fs_env = envelope_at(iwave, fs, f, cfg)  
        thr = np.percentile(env, 60)  
        on_mask = env > thr  
        off2, stab2 = freq_stability(z_dec, fs_env, on_mask, env, cfg)    
        if off2 is not None:    
            offset = off2    
            stab = stab2    
            if abs(off2) <= cfg['refine_tol_hz']:    
                status = 'CONVERGED'    
                converged = True    
        else:    
            offset = None    
            stab = None    
    return f, offset, stab, it_done, converged, status  
  
  
# ======================================================================  
# 4. Keying-сегментация огибающей  
# ======================================================================  
  
def _runs(key):  
    """Бинарная маска -> список [state, start, end] (end исключит.)."""  
    n = len(key)  
    runs = []  
    i = 0  
    while i < n:  
        j = i  
        while j + 1 < n and key[j + 1] == key[i]:  
            j += 1  
        runs.append([int(key[i]), i, j + 1])  
        i = j + 1  
    return runs  
  
  
def _debounce_runs(runs, min_len):  
    """Сшивание сегментов короче min_len с соседями (run-length).  
  
    В бинарной чередующейся последовательности оба соседа внутреннего  
    сегмента имеют одно состояние — короткий сегмент перекрашивается в  
    него, три серии сливаются. Повторяется до отсутствия коротких  
    внутренних сегментов. Граничные сегменты не трогаем.  
    complete-флаг: слитый сегмент наследует complete/partial соседей —  
    слияние с граничным не делает результат полным.  
    runs: список [state, start, end, complete].  
    """  
    runs = [r[:] for r in runs]  
    changed = True  
    while changed:  
        changed = False  
        for k in range(1, len(runs) - 1):  
            length = runs[k][2] - runs[k][1]  
            if length < min_len:  
                # перекрасить в состояние соседей (они одинаковы)  
                st = runs[k - 1][0]  
                runs[k - 1][2] = runs[k + 1][2]  
                runs[k - 1][3] = (runs[k - 1][3] and runs[k + 1][3])  
                del runs[k:k + 2]  
                changed = True  
                break  
    return runs  
  
  
def count_keying(env, fs_env, cfg=DEF):  
    """AGC -> нормализация -> гистерезис -> run-length сегментация.  
  
    Уровни: lo=20-й, hi=90-й перцентили огибающей. Гистерезис  
    OFF->ON при >hyst_hi, ON->OFF при <hyst_lo. Debounce по run-length.  
    Граничные сегменты помечены неполными и не участвуют в гейтах.  
    ON/OFF contrast — медианы амплитуд внутренних частей ПОЛНЫХ  
    сегментов (после сегментации, не следящий AGC).  
    """  
    env = np.asarray(env, dtype=np.float64)  
    n = len(env)  
    out = dict(ok=False, on_ms=[], off_ms=[], on_ms_all=[],    
               off_ms_all=[], on_starts=[], n_pulses=0, n_gaps=0,    
               n_valid_gaps=0,    
               duty=0.0, duty_complete=0.0, on_off_db=0.0,    
               agc_range_db=0.0, on_mask=np.zeros(n, bool),    
               complete_on_mask=np.zeros(n, bool),    
               complete_off_mask=np.zeros(n, bool))    
    if n < 8:  
        return out  
    lo = float(np.percentile(env, 20))  
    hi = float(np.percentile(env, 90))  
    if hi <= lo * 1.01:  
        return out  
    sig = (env - lo) / (hi - lo)  
    # следящий AGC — только диагностика agc_range_db  
    agc_peak = max(hi, 1e-12)  
    noise_floor = max(lo, 1e-12)  
    out['agc_range_db'] = float(20.0 * np.log10(agc_peak / noise_floor))  
    # гистерезис  
    key = np.zeros(n, dtype=bool)  
    state = False  
    for i in range(n):  
        if not state and sig[i] > cfg['hyst_hi']:  
            state = True  
        elif state and sig[i] < cfg['hyst_lo']:  
            state = False  
        key[i] = state  
    out['on_mask'] = key  
    # run-length + complete-флаги границ  
    raw = _runs(key)  
    runs = []  
    for idx, (st, a, b) in enumerate(raw):  
        complete = (idx > 0) and (idx < len(raw) - 1)  
        runs.append([st, a, b, complete])  
    min_len = max(1, int(round(cfg['debounce_ms'] / 1000.0 * fs_env)))  
    runs = _debounce_runs(runs, min_len)  
    # сегменты  
    on_ms, off_ms = [], []  
    on_all, off_all = [], []  
    on_c_sum = off_c_sum = 0  
    a_on_vals, a_off_vals = [], []  
    ms = 1000.0 / fs_env  
    for st, a, b, complete in runs:  
        dur = (b - a) * ms  
        # внутренняя часть сегмента для амплитуды (без фронтов)  
        m = max(1, (b - a) // 4)  
        seg = env[a + m:b - m] if (b - a) > 2 * m else env[a:b]  
        if st:    
            on_all.append(dur)    
            if complete:    
                on_ms.append(dur)    
                on_c_sum += b - a    
                out['complete_on_mask'][a:b] = True    
                a_on_vals.append(float(np.median(seg)))    
                out['on_starts'].append(a)   # децимир. индекс начала    
        else:  
            off_all.append(dur)  
            if complete:  
                off_ms.append(dur)  
                off_c_sum += b - a  
                out['complete_off_mask'][a:b] = True  
                a_off_vals.append(float(np.median(seg)))  
    out['on_ms'] = on_ms  
    out['off_ms'] = off_ms  
    out['on_ms_all'] = on_all  
    out['off_ms_all'] = off_all  
    out['n_pulses'] = len(on_ms)  
    out['n_gaps'] = len(off_ms)  
    out['n_valid_gaps'] = sum(1 for d in off_ms  
                              if d <= cfg['gap_max_ms'])  
    out['duty'] = float(np.count_nonzero(key) / n)  
    tot_c = on_c_sum + off_c_sum  
    out['duty_complete'] = (float(on_c_sum / tot_c)  
                            if tot_c > 0 else out['duty'])  
    if a_on_vals and a_off_vals:  
        a_on = float(np.median(a_on_vals))  
        a_off = float(np.median(a_off_vals))  
        out['on_off_db'] = float(  
            20.0 * np.log10((a_on + 1e-9) / (a_off + 1e-9)))  
    out['ok'] = True  
    return out  
  
  
# ======================================================================  
# 5. Оценка dit и Morse timing  
# ======================================================================  
  
def estimate_dit(on_ms, off_ms, cfg=DEF):  
    """Оценка dit перебором гипотез d/k с итеративным уточнением.  
  
    Гипотезы — ВСЕ допустимые кратности: ON -> {1,3}·dit,  
    OFF -> {1,3,7}·dit (межсловные паузы валидны). Окно из одних  
    тире+пауз даёт правильный dit. Каждая гипотеза уточняется МНК  
    (dit = sum(d)/sum(k)) и должна поддерживаться >=2 интервалами.  
    Итерации назначение->МНК->переназначение (dit_refit_iter), после  
    цикла — финальное переназначение для окончательного dit.  
    Близкие гипотезы (15%) сливаются. Неоднозначность -> (0, conf).  
    """  
    items = ([(d, 'on') for d in on_ms]  
             + [(d, 'off') for d in off_ms  
                if d <= cfg['gap_max_ms']])  
    if len(items) < 2:  
        return 0.0, 0.0  
    tol = cfg['morse_tol']  
    dmin, dmax = cfg['dit_min_ms'], cfg['dit_max_ms']  
  
    def assign(dit):  
        """Назначение интервалов кратностям; ON->{1,3}, OFF->{1,3,7}.  
        Возвращает (score, assigned, n_excluded)."""  
        score = 0.0  
        assigned = []  
        n_excl = 0  
        for d, kind in items:  
            ks = (1, 3) if kind == 'on' else (1, 3, 7)  
            best = None  
            for k in ks:  
                dev = abs(d - k * dit) / (k * dit)  
                if dev <= tol and (best is None or dev < best[0]):  
                    best = (dev, k)  
            if best is not None:  
                score += 1.0 - best[0] / tol  
                assigned.append((d, best[1]))  
            else:  
                n_excl += 1  
        return score, assigned, n_excl  
  
    # гипотезы из всех допустимых кратностей  
    hyps = sorted(set(  
        d / k  
        for d, kind in items  
        for k in ((1, 3) if kind == 'on' else (1, 3, 7))  
        if dmin <= d / k <= dmax))  
    best = (0.0, 0.0)  # (score, dit)  
    for h in hyps:  
        dit = h  
        for _ in range(cfg['dit_refit_iter']):  
            sc, assigned, _ = assign(dit)  
            if len(assigned) < 2:  
                break  
            num = sum(d for d, k in assigned)  
            den = sum(k for d, k in assigned)  
            new_dit = num / den  
            if abs(new_dit - dit) < 0.02 * dit:  
                dit = new_dit  
                break  
            dit = new_dit  
        # финальное переназначение для окончательного dit  
        sc, assigned, n_excl = assign(dit)  
        if len(assigned) < 2:  
            continue  
        if not (dmin <= dit <= dmax):  
            continue  
        if sc > best[0]:  
            best = (sc, dit)  
    if best[1] <= 0:  
        return 0.0, 0.0  
    # confidence: лучший кластер гипотез vs лучший АЛЬТЕРНАТИВНЫЙ    
    # кластер — близкие гипотезы (один кластер dit) сливаются и не    
    # занижают confidence    
    scored = []    
    for h in hyps:    
        sc, assigned, _ = assign(h)    
        if len(assigned) >= 2:    
            scored.append((sc, h))    
    scored.sort(key=lambda t: -t[0])    
    clusters = []                       # [(score, dit)]    
    for sc, d in scored:    
        for ci, cl in enumerate(clusters):    
            if abs(d - cl[1]) / cl[1] <= cfg['dit_merge_tol']:    
                if sc > cl[0]:    
                    clusters[ci] = (sc, d)    
                break    
        else:    
            clusters.append((sc, d))    
    clusters.sort(key=lambda t: -t[0])    
    conf = 1.0    
    if len(clusters) > 1 and clusters[0][0] > 0:    
        conf = float(1.0 - clusters[1][0] / clusters[0][0])    
        conf = max(0.0, min(1.0, conf))    
    return best[1], conf    
  
  
def check_morse_timing(on_ms, off_ms, dit_ms, cfg=DEF):  
    """Согласованность интервалов с dit: ON->{1,3}, OFF->{1,3,7}.  
  
    Короткие несоответствующие интервалы -> 0; длинные паузы  
    (>gap_max_ms) и неоднозначный dit -> нейтрально (исключаются).  
    Возвращает долю согласованных интервалов 0..1; dit<=0 -> 0.5.  
    """  
    if dit_ms <= 0:  
        return 0.5  
    tol = cfg['morse_tol']  
    total = 0  
    good = 0.0  
    for d in on_ms:  
        total += 1  
        for k in (1, 3):  
            if abs(d - k * dit_ms) <= tol * k * dit_ms:  
                good += 1.0  
                break  
    for d in off_ms:  
        if d > cfg['gap_max_ms']:  
            continue  # длинная пауза — нейтральна  
        total += 1  
        for k in (1, 3, 7):  
            if abs(d - k * dit_ms) <= tol * k * dit_ms:  
                good += 1.0  
                break  
    if total == 0:  
        return 0.5  
    return float(good / total)  
  
  
def grid32_score(on_ms, off_ms):  
    """Диагностика: доля интервалов, кратных 32 мс (сетка JTTY).  
    НЕ используется в решении — только отчёт."""  
    ints = list(on_ms) + list(off_ms)  
    if not ints:  
        return 0.0  
    hit = sum(1 for d in ints  
              if abs(d / 32.0 - round(d / 32.0)) < 0.15)  
    return float(hit / len(ints))  
  
  
# ======================================================================  
# 6. Анти-FSK: энергетика (длинная STFT) + динамика (корреляторы)  
# ======================================================================  
  
def compute_stft(iwave, fs, nfft, hop):  
    """STFT мощности. Возвращает (P[nfr, nbin], freqs, t_centers).  
    t_centers — центры кадров в секундах (явная временная привязка)."""  
    x = np.asarray(iwave, dtype=np.float64)  
    nfr = max(0, (len(x) - nfft) // hop + 1)  
    if nfr == 0:  
        return np.zeros((0, nfft // 2 + 1)), \
            np.fft.rfftfreq(nfft, 1.0 / fs), np.zeros(0)  
    w = np.hanning(nfft)  
    frames = np.lib.stride_tricks.as_strided(  
        x, shape=(nfr, nfft),  
        strides=(x.strides[0] * hop, x.strides[0])).copy()  
    spec = np.abs(np.fft.rfft(frames * w, axis=1)) ** 2  
    t_centers = (np.arange(nfr) * hop + nfft / 2.0) / fs  
    return spec, np.fft.rfftfreq(nfft, 1.0 / fs), t_centers  
  
  
def _channel_masks(freqs, centers, half):  
    """Непересекающиеся маски каналов: каждый бин — максимум одному  
    каналу (ближайший центр в пределах half)."""  
    masks = []  
    assigned = np.zeros(len(freqs), dtype=bool)  
    for c in centers:  
        m = np.abs(freqs - c) <= half  
        masks.append(m & ~assigned)  
        assigned |= m  
    return masks  
  
  
def _band_energy(P, mask, bg_mask):  
    """Средняя энергия канала по маске бинов минус фон (медиана  
    bg-бинов), нормированная на число бинов канала."""  
    if not np.any(mask):  
        return np.zeros(P.shape[0]), 0  
    nb = int(np.count_nonzero(mask))  
    e = P[:, mask].mean(axis=1)  
    if np.any(bg_mask):  
        bg = np.median(P[:, bg_mask], axis=1)  
        e = e - bg  
    return e, nb  
  
  
def _tone_dynamics(iwave, fs, f_tones, cfg):  
    """Динамика тональных позиций: когерентные корреляторы на частотах  
    f_tones + guard-каналы за краями решётки.  
  
    Каждый коррелятор: mix на fc -> когерентная сумма в окне dyn_win_ms  
    с Hann-весом -> |coh|². Шаг = env_win_ms. Разрешение не зависит от  
    FFT-сетки — различает тоны с шагом 31.25 Гц.  
    Активность: суммарная энергия решётки > медиана guard-каналов *  
    n_tones * 1.5 — независимый критерий.  
    Позиция кадра: argmax по решётке, уверенная если доминирует над  
    вторым каналом >= 3 дБ; иначе -1.  
    RLE: короткие серии ВАЛИДНЫХ позиций сшиваются с более длинным  
    соседом; серии -1 НЕ сшиваются — они разделители. После сшивания  
    соседние серии одной позиции объединяются. Переход — только между  
    устойчивыми валидными позициями; prev_pos сбрасывается на -1.  
    Возвращает (trans_rate, med_dwell_ms, n_active, n_confident,  
    n_stable_runs).  
    """  
    x = np.asarray(iwave, dtype=np.float64)  
    n = len(x)  
    win = max(8, int(round(fs * cfg['dyn_win_ms'] / 1000.0)))  
    hop = max(1, int(round(fs * cfg['env_win_ms'] / 1000.0)))  
    nfr = max(0, (n - win) // hop + 1)  
    if nfr < 4:  
        return 0.0, 0.0, 0, 0, 0  
    t = np.arange(n) / fs  
    w = np.hanning(win)  
    w_sum = w.sum()  
    idx = np.arange(nfr)[:, None] * hop + np.arange(win)[None, :]  
    n_tones = len(f_tones)  
    # guard-каналы за краями решётки  
    step = (f_tones[1] - f_tones[0]) if n_tones > 1 else 50.0  
    g = cfg['dyn_guard_step']  
    f_all = ([f_tones[0] - step * g]  
             + list(f_tones)  
             + [f_tones[-1] + step * g])  
    ch = np.zeros((len(f_all), nfr))  
    for ci, fc in enumerate(f_all):  
        zb = x * np.exp(-2j * np.pi * fc / fs * t)  
        coh = (zb[idx] * w).sum(axis=1) / w_sum  
        ch[ci] = np.abs(coh) ** 2  
    grid = ch[1:1 + n_tones]  
    guard = np.concatenate([ch[:1], ch[1 + n_tones:]], axis=0)  
    total = grid.sum(axis=0)  
    noise_est = float(np.median(guard)) * n_tones  
    active = total > noise_est * 1.5  
    n_active = int(np.count_nonzero(active))  
    # доминирующая позиция: уверенная если >= 3 дБ над вторым каналом  
    dom = np.argmax(grid, axis=0)  
    srt = np.sort(grid, axis=0)  
    confident = srt[-1] > srt[-2] * 2.0  # ~3 дБ  
    pos = np.where(active & confident, dom, -1)  
    n_confident = int(np.count_nonzero(active & confident))  
    # RLE по позициям; -1 — разделитель, не сшивается  
    runs = []  
    i = 0  
    while i < nfr:  
        j = i  
        while j + 1 < nfr and pos[j + 1] == pos[i]:  
            j += 1  
        runs.append([int(pos[i]), j - i + 1])  
        i = j + 1  
    min_run = max(1, int(round(cfg['dyn_min_dwell_ms']  
                               / cfg['env_win_ms'])))  
    changed = True  
    while changed:  
        changed = False  
        for k in range(1, len(runs) - 1):  
            if runs[k][0] == -1:  
                continue  # неопределённые серии — разделители  
            if runs[k][1] < min_run:  
                # сшить с более длинным ВАЛИДНЫМ соседом  
                l_ok = runs[k - 1][0] != -1  
                r_ok = runs[k + 1][0] != -1  
                if l_ok and r_ok:  
                    tgt = k - 1 if runs[k - 1][1] >= runs[k + 1][1] \
                        else k + 1  
                elif l_ok:  
                    tgt = k - 1  
                elif r_ok:  
                    tgt = k + 1  
                else:  
                    continue  
                runs[tgt][1] += runs[k][1]  
                del runs[k]  
                changed = True  
                break  
    # объединение соседних серий одной позиции (через удалённые -1 нет —  
    # -1 не сшивались, поэтому соседи одной позиции возможны только  
    # после сшивания короткой валидной серии)  
    merged = True  
    while merged:  
        merged = False  
        for k in range(len(runs) - 1):  
            if runs[k][0] == runs[k + 1][0] and runs[k][0] != -1:  
                runs[k][1] += runs[k + 1][1]  
                del runs[k + 1]  
                merged = True  
                break  
    # переходы между устойчивыми валидными позициями  
    dwells = []  
    n_trans = 0  
    prev_pos = -1  
    active_frames = 0  
    for p, ln in runs:  
        if p == -1:  
            prev_pos = -1  
            continue  
        active_frames += ln  
        if ln < min_run:  
            continue  
        dwells.append(ln * cfg['env_win_ms'])  
        if prev_pos != -1 and p != prev_pos:  
            n_trans += 1  
        prev_pos = p  
    n_stable = len(dwells)  
    act_time_s = active_frames * cfg['env_win_ms'] / 1000.0  
    trans_rate = (n_trans / act_time_s) if act_time_s > 0 else 0.0  
    med_dwell = float(np.median(dwells)) if dwells else 0.0  
    return trans_rate, med_dwell, n_active, n_confident, n_stable  
  
  
def check_fsk_activity(iwave, fs, f_hz, cfg=DEF, stft=None):  
    """Анти-FSK: энергетика (длинная STFT, непересекающиеся каналы) +  
    динамика (когерентные корреляторы, JTTY 4 тона + RTTY 2 тона).  
  
    Энергетика: для каждой гипотезы (JTTY k0..k3 — позиция кандидата в  
    решётке; RTTY mark/space) e_n = канал кандидата, e_o = сумма  
    остальных тонов; фон — кольцо бинов вне всех гипотез. Признаки:  
    отрицательная корреляция e_n/e_o на кадрах, активных по  
    НЕЗАВИСИМОМУ широкому каналу e_wide=e_n+e_o; transfer — доля  
    относительных спадов e_n, компенсированных ростом e_o.  
    Динамика: _tone_dynamics по решётке гипотезы; измерена только при  
    >= fsk_min_conf уверенных кадров И >=1 устойчивой серии.  
    valid = измерена хотя бы одна гипотеза (энерг. или дин.).  
    """  
    out = dict(valid=False, fsk_rejection_score=0.0,  
               reject_reason='NOT_RUN', best_hypothesis='',  
               en_score=0.0, dyn_score=0.0)  
    hop = max(1, int(round(fs * cfg['env_win_ms'] / 1000.0)))  
    if stft is None:  
        P, freqs, _ = compute_stft(iwave, fs, cfg['stft_nfft'], hop)  
    else:  
        P, freqs, _ = stft  
    if P.shape[0] < cfg['fsk_min_frames']:  
        out['reject_reason'] = 'FEW_FRAMES'  
        return out  
    step = cfg['jtty_step_hz']  
    hzb = freqs[1] - freqs[0]  
    half = step / 2.0  
    # фон: бины вне всех гипотез в полосе ±(4*step + rtty_shift)  
    span = max(4 * step, cfg['rtty_shift_hz']) + 2 * step  
    bg_mask = (np.abs(freqs - f_hz) < span)  
    # исключить окрестности всех возможных тонов из фона  
    for k in range(4):  
        for m in range(4):  
            bg_mask &= np.abs(freqs - (f_hz - k * step  
                                       + m * step)) > half  
    for sgn in (-1, 1):  
        bg_mask &= np.abs(freqs - (f_hz + sgn  
                                   * cfg['rtty_shift_hz'])) > half  
    tested = 0      # гипотез с достаточным числом активных кадров  
    measured = 0    # гипотез с вычислимым признаком  
    best_en = 0.0  
    best_en_hyp = ''  
    # --- энергетические гипотезы ---  
    hyps = []  
    for k in range(4):  
        f_base = f_hz - k * step  
        hyps.append(('JTTY_k%d' % k,  
                     [f_base + m * step for m in range(4)],  
                     f_hz))  
    hyps.append(('RTTY_mark', [f_hz, f_hz - cfg['rtty_shift_hz']],  
                 f_hz))  
    hyps.append(('RTTY_space', [f_hz, f_hz + cfg['rtty_shift_hz']],  
                 f_hz))  
    for name, tones, f_cand in hyps:  
        masks = _channel_masks(freqs, tones, half)  
        e_ch = []  
        for m in masks:  
            e, _ = _band_energy(P, m, bg_mask)  
            e_ch.append(e)  
        ci = tones.index(min(tones, key=lambda t: abs(t - f_cand)))  
        e_n = e_ch[ci]  
        e_o = np.sum([e_ch[j] for j in range(len(e_ch)) if j != ci],  
                     axis=0)  
        e_wide = e_n + e_o  
        # активность по независимому широкому каналу  
        med_w = float(np.median(e_wide))  
        if med_w <= 0:  
            continue  
        active = e_wide > med_w * 1.2  
        if np.count_nonzero(active) < cfg['fsk_min_frames']:  
            continue  
        tested += 1    
        a_n = e_n[active]    
        a_o = e_o[active]    
        # вариация должна быть заметной относительно уровня канала —    
        # иначе корреляция/transfer считаются по шуму квантования    
        if (np.std(a_n) < 0.05 * np.median(a_n)    
                or np.std(a_o) < 0.05 * np.median(a_o)):    
            continue    
        # измеримость: энергия реально распределяется между позициями    
        # гипотезы — доля «остальных» тонов не на краях [0,1]    
        share_o = float(np.median(a_o)    
                        / (np.median(a_n) + np.median(a_o) + 1e-12))    
        if not (0.05 < share_o < 0.95):    
            continue    
        measured += 1    
        corr = float(np.corrcoef(a_n, a_o)[0, 1])  
        # transfer: относительные спады e_n, компенсированные e_o  
        d_n = np.diff(e_n)  
        d_o = np.diff(e_o)  
        med_n = float(np.median(e_n[active]))  
        thr_drop = -0.1 * med_n if med_n > 0 else -1e-12  
        drops = (d_n < thr_drop)    
        act_pair = active[:-1] & active[1:]    
        drops = drops & act_pair  # только кадры внутри активных участков    
        if np.count_nonzero(drops) > 0:  
            transfer = float(np.count_nonzero(  
                drops & (d_o > -d_n * 0.5)) / np.count_nonzero(drops))  
        else:  
            transfer = 0.0  
        om = float(np.median(a_o) / (np.median(a_n) + 1e-12))  
        sc = float(np.clip(  
            0.5 * np.clip(-corr, 0, 1)  
            + 0.3 * np.clip(transfer, 0, 1)  
            + 0.2 * np.clip(om / 2.0, 0, 1), 0, 1))  
        if sc > best_en:  
            best_en = sc  
            best_en_hyp = name  
    # --- динамические гипотезы ---  
    dyn_tested = 0  
    best_dyn = 0.0  
    best_dyn_hyp = ''  
    dyn_hyps = []  
    for k in range(4):  
        f_base = f_hz - k * step  
        dyn_hyps.append(('JTTY_k%d' % k,  
                         [f_base + m * step for m in range(4)]))  
    dyn_hyps.append(('RTTY_mark',  
                     [f_hz, f_hz - cfg['rtty_shift_hz']]))  
    dyn_hyps.append(('RTTY_space',  
                     [f_hz, f_hz + cfg['rtty_shift_hz']]))  
    for name, tones in dyn_hyps:  
        rate, dwell_ms, n_act, n_conf, n_stable = _tone_dynamics(  
            iwave, fs, tones, cfg)  
        if n_act < cfg['fsk_min_frames']:  
            continue  
        # измерена только при достаточных уверенных кадрах и хотя бы  
        # одной устойчивой серии — иначе unmeasured, не valid  
        if n_conf < cfg['fsk_min_conf'] or n_stable < 1:  
            continue  
        dyn_tested += 1  
        sc = float(np.clip(  
            0.6 * np.clip(rate / 15.0, 0, 1)  
            + 0.4 * np.clip(1.0 - dwell_ms / 80.0, 0, 1), 0, 1))  
        if sc > best_dyn:  
            best_dyn = sc  
            best_dyn_hyp = name  
    out['en_score'] = best_en    
    out['dyn_score'] = best_dyn    
    out['valid'] = (measured > 0) or (dyn_tested > 0)    
    if not out['valid']:    
        out['reject_reason'] = 'NO_VALID_HYPOTHESIS'    
        return out    
    # итоговый score — взвешенная сумма ИЗМЕРЕННЫХ компонентов:    
    # чисто динамический FSK может достичь fsk_veto    
    w_dyn = 0.7 if dyn_tested > 0 else 0.0    
    w_en = 0.3 if measured > 0 else 0.0    
    w_sum = w_dyn + w_en    
    out['fsk_rejection_score'] = (    
        (w_dyn * best_dyn + w_en * best_en) / w_sum    
        if w_sum > 0 else 0.0)    
    # best_hypothesis соответствует вкладу в итоговый score    
    out['best_hypothesis'] = (best_dyn_hyp    
                              if w_dyn * best_dyn >= w_en * best_en    
                              else best_en_hyp)    
    out['reject_reason'] = ''    
    return out    
  
  
# ======================================================================  
# 7. Итоговое подтверждение  
# ======================================================================  
  
def confirm_cw(iwave, fs, cand, cfg=DEF, stft=None):  
    """Полная проверка кандидата -> CwReport.  
  
    Порядок: SNR-гейт -> огибающая -> [diag_fsk: FSK] -> contrast ->  
    keying-гейты -> dit/morse -> FSK -> взвешенная оценка.  
    Обязательные гейты не обходятся quality_score.  
    """  
    rep = CwReport(freq_hz=cand.freq_hz)  
    rep.candidate_snr_db = cand.snr_db  
    rep.candidate_bw_hz = cand.bw_hz  
    if cand.snr_db < cfg['min_snr_db']:  
        rep.reject_reason = 'LOW_SNR'  
        return rep  
    # частотная поправка  
    f, off, stab_hz, iters, converged, status = refine_frequency(  
        iwave, fs, cand.freq_hz, cfg)  
    rep.freq_hz = f  
    rep.freq_offset_hz = off if off is not None else 0.0    
    rep.freq_refine_iters = iters  
    rep.freq_refine_status = status  
    rep.freq_stability_hz = stab_hz if stab_hz is not None else -1.0  
    # огибающая на уточнённой частоте  
    env, z_dec, fs_env = envelope_at(iwave, fs, f, cfg)  
    kr = count_keying(env, fs_env, cfg)  
    rep.n_pulses = kr['n_pulses']  
    rep.n_gaps = kr['n_gaps']  
    rep.n_valid_gaps = kr['n_valid_gaps']  
    rep.duty = kr['duty']  
    rep.duty_complete = kr['duty_complete']  
    rep.on_off_db = kr['on_off_db']    
    rep.agc_range_db = kr['agc_range_db']    
    # индексы начал ПОЛНЫХ импульсов в iwave (0 = начало окна) —    
    # для подсчёта новых keying-событий в cw_scan_proc    
    _dec = (fs / fs_env) if fs_env > 0 else 1.0      
    rep.pulse_starts_samples = [int(round(s * _dec))    
                                for s in kr['on_starts']]      
    # диагностический FSK до keying-гейтов  
    fr = None  
    if cfg.get('diag_fsk'):  
        fr = check_fsk_activity(iwave, fs, f, cfg, stft=stft)  
        rep.fsk_valid = fr['valid']  
        rep.fsk_score = fr['fsk_rejection_score']  
        rep.fsk_reject_reason = fr['reject_reason']  
        rep.fsk_hypothesis = fr['best_hypothesis']  
    if not kr['ok'] or kr['on_off_db'] < cfg['min_on_off_db']:  
        rep.reject_reason = 'LOW_CONTRAST'  
        return rep  
    # гейты временной структуры (только ПОЛНЫЕ сегменты)  
    valid_tones = [d for d in kr['on_ms']  
                   if cfg['tone_min_ms'] <= d <= cfg['tone_max_ms']]  
    if (len(valid_tones) < cfg['min_pulses']    
            or kr['n_valid_gaps'] < cfg['min_gaps']):    
        rep.reject_reason = 'INSUFFICIENT_KEYING'    
        return rep    
    if kr['duty_complete'] > cfg['duty_max']:    
        rep.reject_reason = 'NO_KEYING'    
        return rep    
    # морзе      
    # dit/morse — только по интервалам, прошедшим гейты длительности:    
    # выбросы не должны искажать оценку темпа    
    valid_gaps = [d for d in kr['off_ms'] if d <= cfg['gap_max_ms']]    
    rep.dit_ms, rep.dit_confidence = estimate_dit(    
        valid_tones, valid_gaps, cfg)    
    rep.morse_score = check_morse_timing(    
        valid_tones, valid_gaps, rep.dit_ms, cfg)    
    rep.grid32_score = grid32_score(kr['on_ms'], kr['off_ms'])    
    # анти-FSK (если ещё не посчитан в diag-режиме)  
    if fr is None:  
        fr = check_fsk_activity(iwave, fs, f, cfg, stft=stft)  
        rep.fsk_valid = fr['valid']  
        rep.fsk_score = fr['fsk_rejection_score']  
        rep.fsk_reject_reason = fr['reject_reason']  
        rep.fsk_hypothesis = fr['best_hypothesis']  
    if fr['valid'] and fr['fsk_rejection_score'] > cfg['fsk_veto']:  
        rep.reject_reason = 'FSK_LIKE'  
        return rep  
    # неоднозначный dit -> отказ БЕЗУСЛОВНО: CW с нечитаемым темпом    
    # не подтверждается; причина зависит от измеренности FSK    
    dit_ambiguous = (rep.dit_ms <= 0      
                     or rep.dit_confidence < cfg['dit_min_conf'])      
    if dit_ambiguous:      
        rep.reject_reason = ('FSK_UNVERIFIED_AMBIGUOUS_DIT'      
                             if not fr['valid']      
                             else 'AMBIGUOUS_DIT')      
        return rep      
    # слабая согласованность с морзе -> отказ: реальный CW имеет      
    # структуру 1:3; RTTY/шумовой keying — нет      
    if rep.morse_score < cfg['morse_min_score']:        
        rep.reject_reason = 'POOR_MORSE_TIMING'        
        return rep        
    # старты импульсов, прошедших ВСЕ гейты (keying + FSK + dit +    
    # morse) — heartbeat и MIN_HITS в cw_scan_proc считаются только    
    # по ним; у отклонённых кандидатов список пуст    
    rep.valid_keying_starts = [      
        int(round(s * _dec))      
        for s, d in zip(kr['on_starts'], kr['on_ms'])      
        if cfg['tone_min_ms'] <= d <= cfg['tone_max_ms']]      
    # взвешенная оценка (компоненты 0..1)    
    q_stab = (0.5 if stab_hz is None  
              else 1.0 / (1.0 + stab_hz / 5.0))  
    q_conv = 1.0 if converged else 0.7  
    rep.q_signal = float(np.clip(  
        (0.4 * min(1.0, cand.snr_db / 25.0)  
         + 0.4 * min(1.0, rep.on_off_db / 20.0)  
         + 0.2 * q_stab) * q_conv, 0, 1))  
    # q_timing: 0.6 за обязательный минимум + до 0.4 за избыток;  
    # duty НЕ входит в положительную оценку — только гейт выше  
    excess = (min(1.0, max(0, len(valid_tones) - cfg['min_pulses']) / 5.0)    
              + min(1.0, max(0, kr['n_valid_gaps'] - cfg['min_gaps']) / 4.0)) / 2.0    
    rep.q_timing = float(np.clip(0.6 + 0.4 * excess, 0, 1))  
    rep.q_morse = rep.morse_score  
    rep.q_fsk = float(1.0 - rep.fsk_score) if fr['valid'] else 0.5  
    rep.quality_score = float(  
        cfg['w_signal'] * rep.q_signal  
        + cfg['w_timing'] * rep.q_timing  
        + cfg['w_morse'] * rep.q_morse  
        + cfg['w_fsk'] * rep.q_fsk)  
    if rep.quality_score >= cfg['q_threshold']:  
        rep.confirmed = True  
    else:  
        rep.reject_reason = 'LOW_QUALITY'  
    return rep
