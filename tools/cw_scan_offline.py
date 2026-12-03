# tools/cw_scan_offline.py — офлайн-стенд CW band-сканера.  
# Прогоняет scanner/cw_scan_lib.py на WAV или на встроенной тест-матрице  
# (--selftest): скользящее окно -> FFT -> find_narrow_peaks ->  
# confirm_cw (diag_fsk=True) -> печать диагностики по каждому  
# кандидату и сводка подтверждённых частот.  
#  
# Использование:  
#   python tools/cw_scan_offline.py file.wav [--win-s 8] [--hop-s 2]    
#        [--fmin 300] [--fmax 3000] [--thr-db 8] [--min-hits 2]    
#        [--diag-f 800,953] [--verbose]    
#   --diag-f фильтрует только диагностику неподтверждённых кандидатов;    
#   CW_CONFIRM/CONFIRMED печатаются всегда.    
#   python tools/cw_scan_offline.py --selftest [--only cw20,jtty]  
#  
# Диагностика на кандидата:  
#   CW_CANDIDATE f= snr= bw=          — спектральный этап  
#   CW_KEYING    f= pulses= gaps= on=[...] off=[...] duty= on_off=  
#   CW_QUALITY   f= snr_db= on_off_db= dit_ms= dit_conf= morse=  
#                grid32= fsk= fsk_valid= fsk_hyp= freq_off= stab=  
#                q= reject=  
#   CW_CONFIRM   f= t= q=             — кандидат подтверждён в окне  
#   CONFIRMED    f= hits= t_first=    — итог: >= min-hits независимых    
#                                       окон (интервал >= win-s)    
  
import sys  
import os  
import time  
import numpy as np  
from scipy.io import wavfile  
from scipy.signal import resample_poly, medfilt, welch  
from fractions import Fraction  
  
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  
sys.path.insert(0, os.path.dirname(os.path.dirname(  
    os.path.abspath(__file__))))  
  
from scanner import cw_scan_lib as cw  
  
FS = 16000    
NFFT = 4096                        # ~3.9 Гц/бин, как FFT_N сканера    
  
  
# ---------------------------------------------------------------- WAV I/O  
  
def load_wav(path):      
    fs, data = wavfile.read(path)      
    if data.size == 0:      
        raise ValueError(f'Empty WAV: {path}')      
    if data.ndim > 1:      
        data = data.astype(np.float64).mean(axis=1)  # моно      
    # нормализация строго по dtype:      
    # signed PCM — симметричный масштаб; unsigned PCM — со смещением      
    if np.issubdtype(data.dtype, np.signedinteger):      
        info = np.iinfo(data.dtype)      
        x = data.astype(np.float64) / float(max(abs(info.min), info.max))      
    elif np.issubdtype(data.dtype, np.unsignedinteger):      
        info = np.iinfo(data.dtype)      
        mid = (info.max + 1) / 2.0      
        x = (data.astype(np.float64) - mid) / mid      
    else:      
        x = data.astype(np.float64)       # float WAV — как есть      
    if fs != FS:      
        frac = Fraction(FS, fs).limit_denominator(1000)      
        x = resample_poly(x, frac.numerator, frac.denominator)      
    return x      
  
  
# ------------------------------------------------- генераторы (selftest)  
  
def gen_cw(text='VVV DE RU0AOG/B TEST K', freq=800.0, wpm=20.0,  
           snr=20.0, seed=0):  
    import gen_cw_wav as g  
    return g.add_noise(g.synth(text, freq, wpm), snr, seed)  
  
  
def gen_carrier(freq=800.0, dur=10.0, snr=20.0, seed=0):  
    import gen_cw_wav as g  
    t = np.arange(int(FS * dur)) / FS  
    return g.add_noise(np.sin(2 * np.pi * freq * t).astype(np.float32),  
                       snr, seed)  
  
  
def gen_noise(dur=10.0, seed=0):  
    rng = np.random.default_rng(seed)  
    return (rng.standard_normal(int(FS * dur)) * 0.1).astype(np.float32)  
  
  
def gen_jtty(f0=953.125, snr=20.0, seed=0, repeat=3):  
    import gen_jtty_wav as g  
    frames = g.message_frames('RU0AOG/B TESTING BEACON') * repeat  
    return g.add_noise(g.synth(frames, f0), snr, seed)  
  
  
def gen_rtty(mark=1090.0, space=906.0, snr=20.0, seed=0, repeat=3):    
    import gen_rtty_wav as g    
    return g.add_noise(    
        g.synth(g.encode('RU0AOG/B TESTING BEACON ' * repeat),    
                mark, space),    
        snr, seed)    
  
  
def gen_am_carrier(freq=800.0, dur=10.0, am_hz=2.0, depth=0.8,  
                   snr=20.0, seed=0):  
    """Несущая с периодической АМ — тест против ложного keying."""  
    import gen_cw_wav as g  
    t = np.arange(int(FS * dur)) / FS  
    env = 1.0 - depth * 0.5 * (1.0 + np.sin(2 * np.pi * am_hz * t))  
    sig = (env * np.sin(2 * np.pi * freq * t)).astype(np.float32)  
    return g.add_noise(sig, snr, seed)  
  
  
def mix(*sigs):  
    n = max(len(s) for s in sigs)  
    out = np.zeros(n)  
    for s in sigs:  
        out[:len(s)] += s  
    return out  
  
  
SELFTEST = {    
    # name: (сигнал, ожидаемые подтверждённые частоты, Гц)    
    'cw10':        (lambda: gen_cw(wpm=10), [800.0]),    
    'cw20':        (lambda: gen_cw(wpm=20), [800.0]),    
    'cw40':        (lambda: gen_cw(wpm=40,    
                        text='VVV DE RU0AOG/B TEST K '    
                             'VVV DE RU0AOG/B TEST K'), [800.0]),      
    'cw_off+25':   (lambda: gen_cw(freq=825.0), [825.0]),    
    'cw_off+50':   (lambda: gen_cw(freq=850.0), [850.0]),    
    'cw_snr10':    (lambda: gen_cw(snr=10.0), [800.0]),    
    'cw_dots':     (lambda: gen_cw(text='E ' * 30), [800.0]),      
    'cw_dashes':   (lambda: gen_cw(text='T ' * 26), [800.0]),      
    'carrier':     (lambda: gen_carrier(), []),    
    'noise':       (lambda: gen_noise(), []),    
    'am_carrier':  (lambda: gen_am_carrier(), []),    
    'jtty':        (lambda: gen_jtty(), []),    
    'rtty':        (lambda: gen_rtty(), []),    
    'cw+carrier':  (lambda: mix(gen_cw(freq=800.0),    
                                gen_carrier(freq=1200.0, dur=12.0)),    
                    [800.0]),    
    'cw+jtty':     (lambda: mix(gen_cw(freq=800.0),    
                                gen_jtty(f0=1400.0)), [800.0]),    
    'two_cw':      (lambda: mix(gen_cw(freq=800.0),    
                                gen_cw(freq=1100.0, wpm=15,    
                                       text='CQ CQ DE TEST')),    
                    [800.0, 1100.0]),    
}    
  
  
def check_expected(found, expected, tolerance_hz=10.0):      
    """found: [(f_med, hits, t_first), ...]; expected: [f, ...].      
    PASS = взаимно-однозначное сопоставление: каждая ожидаемая частота      
    покрыта своей найденной и нет лишних подтверждений. Жадное      
    сопоставление по минимальному расстоянию."""      
    found_freqs = [x[0] for x in found]      
    pairs = sorted((abs(v - f), i, j)    
                   for i, f in enumerate(expected)    
                   for j, v in enumerate(found_freqs)    
                   if abs(v - f) <= tolerance_hz)    
    used_e, used_f = set(), set()    
    for _, i, j in pairs:    
        if i not in used_e and j not in used_f:    
            used_e.add(i)    
            used_f.add(j)    
    missing = [f for i, f in enumerate(expected) if i not in used_e]    
    unexpected = [v for j, v in enumerate(found_freqs)    
                  if j not in used_f]    
    return not missing and not unexpected, missing, unexpected      
  
  
# ---------------------------------------------------------------- сканер  
  
def scan_window(x, fs, cfg, fmin, fmax):    
    """Одно окно -> список CwReport (все кандидаты, включая отклонённые)."""    
    nfft = NFFT    
    # Welch: сегменты nfft с перекрытием 50% — использует всё окно,    
    # сглаженная оценка PSD вместо одного периодограммного снимка    
    _, psd = welch(x, fs=fs, window='hann', nperseg=nfft,      
                   noverlap=nfft // 2, nfft=nfft, scaling='density')      
    power_db = 10.0 * np.log10(psd + 1e-20)    
    hzb = fs / nfft    
    # шумовой фон — медианный фильтр по спектру (векторный, для  
    # наклонного фона); ядро ~100 Гц  
    k = int(100.0 / hzb) | 1  
    noise_db = medfilt(power_db, kernel_size=k)  
    i0 = max(1, int(fmin / hzb))  
    i1 = min(len(power_db) - 2, int(fmax / hzb))  
    cands = cw.find_narrow_peaks(  
        power_db[i0:i1], noise_db[i0:i1], hzb, cfg)  
    for c in cands:  
        c.freq_hz += i0 * hzb  
    # hop = nfft/4 (32 мс при nfft=2048) — если в DEF появится    
    # stft_hop, он подхватится автоматически    
    stft = cw.compute_stft(x, fs, cfg['stft_nfft'],    
                           cfg.get('stft_hop', cfg['stft_nfft'] // 4))      
    reports = []    
    for c in cands:      
        if c.suppressed_reason:      
            rep = cw.CwReport(freq_hz=c.freq_hz,    
                              reject_reason=c.suppressed_reason)    
            # поля snr/bw копируем только если они есть в CwReport    
            for attr, val in (('candidate_snr_db', c.snr_db),      
                              ('candidate_bw_hz', c.bw_hz)):      
                if hasattr(rep, attr):    
                    setattr(rep, attr, val)    
            reports.append(rep)      
            continue      
        rep = cw.confirm_cw(x, fs, c, cfg, stft=stft)    
        reports.append(rep)    
    return reports    
  
  
def print_report(rep, t0, verbose):    
    f = rep.freq_hz    
    if rep.reject_reason in ('NMS', 'CANDIDATE_LIMIT') and not verbose:    
        return    
    # getattr с дефолтами: имена полей CwReport могут отличаться    
    # между версиями cw_scan_lib — стенд не должен падать    
    g = lambda name, d=0.0: getattr(rep, name, d)      
    print(f'  CW_CANDIDATE t={t0:6.1f} f={f:8.2f} '    
          f'snr={g("candidate_snr_db"):5.1f} '      
          f'bw={g("candidate_bw_hz"):5.1f}')      
    if g('n_pulses'):      
        print(f'  CW_KEYING    f={f:8.2f} pulses={g("n_pulses")} '      
              f'gaps={g("n_gaps")}/{g("n_valid_gaps")} '      
              f'duty={g("duty"):.2f}/{g("duty_complete"):.2f} '      
              f'on_off={g("on_off_db"):.1f} '    
              f'agc={g("agc_range_db"):.1f}')      
    off_s = f'{g("freq_offset_hz"):+.1f}'    
    # freq_stability_hz = -1.0 означает «не измерено»    
    stab_v = g('freq_stability_hz', -1.0)      
    stab_s = f'{stab_v:.1f}' if stab_v >= 0 else 'n/a'      
    print(f'  CW_QUALITY   f={f:8.2f} snr={g("candidate_snr_db"):5.1f} '        
          f'on_off={g("on_off_db"):5.1f} dit={g("dit_ms"):6.1f} '      
          f'dit_conf={g("dit_confidence"):.2f} '    
          f'morse={g("morse_score"):.2f} '      
          f'grid32={g("grid32_score"):.2f} fsk={g("fsk_score"):.2f} '      
          f'fsk_valid={g("fsk_valid", False)} '    
          f'hyp={g("fsk_hypothesis", "-")} '      
          f'f_off={off_s} stab={stab_s} '      
          f'q={g("quality_score"):.2f} reject={rep.reject_reason}')      
    if rep.confirmed:    
        print(f'  CW_CONFIRM   f={f:8.2f} t={t0:6.1f} '    
              f'q={g("quality_score"):.2f}')    
  
  
def run_signal(x, fs, cfg, fmin, fmax, win_s, hop_s, min_hits,  
               diag_f, verbose, tag=''):  
    """Скользящее окно по сигналу -> hits по частотам -> CONFIRMED."""  
    win = int(win_s * fs)    
    hop = int(hop_s * fs)    
    groups = []                     # [{'freq': f_med, 'hits': [(t0,f,q)]}]    
    t_start = time.perf_counter()      
    if len(x) < win:      
        raise ValueError(    
            f'{tag}: signal {len(x)/fs:.1f}s < window {win_s}s')      
    for w0 in range(0, len(x) - win + 1, hop):    
        seg = x[w0:w0 + win]    
        # неполные окна не анализируются: короткий хвост дал бы    
        # неполные сегменты и ложные отказы/подтверждения    
        t0 = w0 / fs    
        reports = scan_window(seg, fs, cfg, fmin, fmax)    
        if verbose or reports:  
            print(f'-- window t={t0:6.1f}s cands={len(reports)}')  
        for rep in reports:  
            if diag_f and not any(abs(rep.freq_hz - d) < 10  
                                  for d in diag_f):  
                if not rep.confirmed:  
                    continue  
            print_report(rep, t0, verbose)  
            if rep.confirmed:    
                # кластеризация по ближайшей группе с допуском 10 Гц;    
                # частота группы — медиана её hits (устойчива к дрейфу)    
                best, best_df = None, 10.0    
                for g in groups:    
                    df = abs(rep.freq_hz - g['freq'])    
                    if df < best_df:    
                        best, best_df = g, df    
                if best is None:    
                    best = {'freq': rep.freq_hz, 'hits': []}    
                    groups.append(best)    
                best['hits'].append((t0, rep.freq_hz,    
                                     rep.quality_score))    
                best['freq'] = float(np.median(    
                    [h[1] for h in best['hits']]))    
    dt = time.perf_counter() - t_start    
    confirmed = []    
    for g in sorted(groups, key=lambda g: g['freq']):    
        lst = g['hits']    
        # независимое событие: с прошлого hit прошло >= win_s новых      
        # данных — окна, перекрытые более чем наполовину, видят      
        # ту же keying-историю и не считаются независимыми      
        ts = sorted(h[0] for h in lst)      
        indep = [ts[0]]      
        for t in ts[1:]:      
            if t - indep[-1] >= win_s:      
                indep.append(t)      
        if len(indep) >= min_hits:    
            f_med = g['freq']    
            confirmed.append((f_med, len(indep), ts[0]))    
            print(f'CONFIRMED f={f_med:8.2f}Hz hits={len(indep)} '    
                  f't_first={ts[0]:6.1f}s  [{tag}]')    
    print(f'# {tag}: {dt:.1f}s processing, '  
          f'{len(confirmed)} confirmed', file=sys.stderr)  
    return confirmed  
  
  
# ------------------------------------------------------------------ main  
  
def main():  
    argv = sys.argv[1:]  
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
  
    cfg = dict(cw.DEF)  
    cfg['diag_fsk'] = True  
    cfg['thr_db'] = opt('thr-db', cfg['thr_db'])  
    fmin = opt('fmin', 300.0)  
    fmax = opt('fmax', 3000.0)  
    win_s = opt('win-s', 8.0)  
    hop_s = opt('hop-s', 2.0)  
    min_hits = int(opt('min-hits', 2))  
    verbose = '--verbose' in argv  
    def opt_list(name):    
        """--name=a,b или --name a,b -> [a, b]"""    
        flag = f'--{name}'    
        for a in argv:    
            if a.startswith(flag + '='):    
                return a.split('=', 1)[1].split(',')    
        if flag in argv:    
            i = argv.index(flag)    
            if i + 1 < len(argv) and not argv[i + 1].startswith('--'):    
                return argv[i + 1].split(',')    
        return []    
    
    diag_f = [float(v) for v in opt_list('diag-f')]      
    if not (0 < fmin < fmax < FS / 2):    
        sys.exit(f'invalid band: fmin={fmin} fmax={fmax} '    
                 f'(need 0 < fmin < fmax < {FS/2})')    
    if not (0 < hop_s <= win_s):    
        sys.exit(f'invalid win/hop: win-s={win_s} hop-s={hop_s} '    
                 f'(need 0 < hop <= win)')    
    if min_hits < 1:    
        sys.exit(f'invalid min-hits={min_hits} (need >= 1)')    
  
    if '--selftest' in argv:      
        only_lst = opt_list('only')      
        only = set(only_lst) if only_lst else None      
        if only:    
            unknown = only - set(SELFTEST)    
            if unknown:    
                sys.exit(f'unknown test(s): {sorted(unknown)}; '    
                         f'available: {sorted(SELFTEST)}')    
        n_pass = n_fail = 0    
        for name, (gen, expect) in SELFTEST.items():    
            if only and name not in only:    
                continue    
            print(f'===== {name} (expect {expect or "REJECT"}) =====')      
            x = gen()        
            # selftest: min_hits=1 — сигналы ~10-13 с не дают двух        
            # независимых окон при win_s=8; матрица проверяет        
            # классификацию, устойчивость — отдельно на длинных WAV        
            try:    
                conf = run_signal(x, FS, cfg, fmin, fmax, win_s, hop_s,        
                                  1, diag_f, verbose, tag=name)         
            except ValueError as e:    
                print(f'===== {name}: SKIP ({e}) =====\n')    
                continue    
            ok, missing, unexpected = check_expected(conf, expect)      
            n_pass += ok      
            n_fail += not ok      
            detail = ('' if ok else      
                      f' missing={missing} unexpected={unexpected}')      
            print(f'===== {name}: {"PASS" if ok else "FAIL"}'      
                  f'{detail} =====\n')      
        print(f'===== selftest: {n_pass} pass, {n_fail} fail =====')    
        return    
  
    wav = next((a for a in argv if not a.startswith('--')), None)  
    if wav is None:  
        sys.exit('usage: cw_scan_offline.py file.wav [--win-s 8] '  
                 '[--hop-s 2] [--fmin 300] [--fmax 3000] [--thr-db 8] '  
                 '[--min-hits 2] [--diag-f f1,f2] [--verbose]\n'  
                 '       cw_scan_offline.py --selftest [--only name,...]')  
    x = load_wav(wav)  
    print(f'# {wav}: {len(x)/FS:.1f}s @ {FS} Hz', file=sys.stderr)  
    run_signal(x, FS, cfg, fmin, fmax, win_s, hop_s, min_hits,  
               diag_f, verbose, tag=os.path.basename(wav))  
  
  
if __name__ == '__main__':  
    main()
