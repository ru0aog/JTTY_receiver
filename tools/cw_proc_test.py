# tools/cw_proc_test.py — автономный тест scanner/cw_scan_proc.py.  
# Worker запускается в ПОТОКЕ на queue.Queue (без spawn) — проверяется  
# логика кольцевого буфера, gap-detect, дедуп импульсов и MIN_HITS,  
# а не межпроцессный транспорт.  
#  
# Сценарии:  
#   cw20      — confirmed только после 2-го окна с новыми импульсами  
#   rtty      — confirmed/visible пусты на всём прогоне  
#   carrier   — confirmed/visible пусты (нет keying)  
#   cw20+gap  — разрыв t_abs на 2 с -> сброс, повторное подтверждение  
#   two_cw    — два независимых confirmed  
#  
#   python tools/cw_proc_test.py [--only cw20,rtty] [--verbose]  
import os  
import queue  
import sys  
import threading  
import time  
  
import numpy as np  
  
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
  
from scanner.cw_scan_proc import cw_scan_proc_main  
from tools.gen_cw_wav import synth as gen_cw  
from tools.gen_rtty_wav import synth as gen_rtty  
from tools.gen_jtty_wav import synth as gen_jtty  
  
FS = 16000  
BLOCK = 1024  
  
CFG = {  
    'FS': FS,  
    'CW_SCAN_INTERVAL_S': 2.0,  
    'CW_SCAN_WIN_S': 8.0,  
    'CW_SCAN_FMIN': 300.0,  
    'CW_SCAN_FMAX': 3000.0,  
    'CW_SCAN_THR_DB': 8.0,  
    'CW_SCAN_MAX_BW_HZ': 200.0,  
    'CW_SCAN_MAX_CANDIDATES': 16,  
    'CW_SCAN_MIN_HITS': 2,  
    'CW_SCAN_DEDUP_DF': 5.0,  
    'CW_SCAN_DEDUP_DT': 0.020,  
    'CW_SCAN_LOST_S': 10.0,  
    'CW_SCAN_HITS_KEEP_S': 30.0,  
    'CW_SCAN_RING_S': 12.0,  
    'CW_SCAN_GAP_S': 0.05,  
    'CW_SCAN_MAX_STATES': 64,  
    'CW_SCAN_DIAG_FSK': True,  
    'CW_SCAN_STFT_NFFT': 2048,  
}  
  
  
def gen_carrier(freq=800.0, dur=12.0, snr=20.0, seed=1):  
    """Немодулированная несущая + шум."""  
    rng = np.random.default_rng(seed)  
    t = np.arange(int(dur * FS)) / FS  
    x = np.cos(2 * np.pi * freq * t)  
    noise = rng.standard_normal(len(x))  
    x += noise * np.std(x) / (10 ** (snr / 20))  
    return (x * 0.5 * 32767).astype(np.int16)  
  
  
def run_worker(x, gap_at=None, gap_n=0, verbose=False, timeout=60.0):  
    """Подаёт x блоками по BLOCK отсчётов; gap_at — индекс блока,  
    после которого t_abs сдвигается на gap_n отсчётов (разрыв потока).  
    Возвращает (confirmed_all, visible_all, errors, metrics)."""  
    in_q = queue.Queue(maxsize=64)  
    out_q = queue.Queue(maxsize=16)  
    th = threading.Thread(target=cw_scan_proc_main,  
                          args=(in_q, out_q, dict(CFG)), daemon=True)  
    th.start()  
  
    t_abs = 0  
    n_blocks = len(x) // BLOCK  
    for i in range(n_blocks):  
        if gap_at is not None and i == gap_at:  
            t_abs += gap_n                    # искусственный разрыв  
        blk = x[i * BLOCK:(i + 1) * BLOCK]    
        if blk.dtype != np.int16:    
            blk = np.clip(blk, -32768, 32767).astype(np.int16)    
        in_q.put({'type': 'block', 't_abs': t_abs, 'iwave': blk})    
        t_abs += BLOCK  
    in_q.put(None)                            # poison pill  
  
    confirmed_all, visible_all, errors, metrics = [], {}, [], []  
    deadline = time.monotonic() + timeout  
    while time.monotonic() < deadline:  
        try:  
            msg = out_q.get(timeout=0.5)  
        except queue.Empty:  
            if not th.is_alive():  
                break  
            continue  
        kind = msg[0]  
        if kind == 'scan_result':  
            _, confirmed, visible, last_hit = msg  
            confirmed_all.extend(confirmed)  
            visible_all.update(visible)  
            if verbose:  
                print(f'  scan_result confirmed={confirmed} '  
                      f'visible={list(visible)} last_hit={last_hit}')  
        elif kind == 'metric':  
            metrics.append(msg[1])  
            if verbose:  
                print(f'  metric {msg[1]}')  
        elif kind == 'error':  
            errors.append(msg[1])  
            print(f'  ERROR {msg[1]}')  
    th.join(timeout=5.0)  
    return confirmed_all, visible_all, errors, metrics  
  
  
# ---------------- сценарии ----------------  
  
def test_cw20(verbose):  
    x = gen_cw('CQ CQ DE RU0AOG RU0AOG K', freq=800.0, wpm=20,  
               snr=20.0, seed=1)  
    conf, vis, err, _ = run_worker(x, verbose=verbose)  
    ok = (not err and len(conf) >= 1    
          and abs(conf[0][0] - 800.0) < 10.0    
          and conf[0][1] >= 8.0)   # MIN_HITS=2: не раньше 2-го окна    
    return ok, f'confirmed={conf}'    
  
  
def test_rtty(verbose):  
    x = gen_rtty('RYRY RYRY RYRY RYRY RYRY RYRY', mark=1090.0,  
                 shift=170.0, baud=45.45, snr=20.0, seed=1)  
    conf, vis, err, _ = run_worker(x, verbose=verbose)  
    ok = not err and not conf and not vis  
    return ok, f'confirmed={conf} visible={list(vis)}'  
  
  
def test_carrier(verbose):  
    x = gen_carrier(freq=800.0, dur=12.0, snr=20.0)  
    conf, vis, err, _ = run_worker(x, verbose=verbose)  
    ok = not err and not conf and not vis  
    return ok, f'confirmed={conf} visible={list(vis)}'  

def test_jtty(verbose):    
    x = gen_jtty('RU0AOG RU0AOG', freq=953.0, snr=20.0, seed=1)    
    conf, vis, err, _ = run_worker(x, verbose=verbose)    
    ok = not err and not conf and not vis    
    return ok, f'confirmed={conf} visible={list(vis)}'    
  
def test_cw_gap(verbose):    
    """CW 20 с; разрыв 2 с посередине -> сброс, повторное подтверждение.    
    Проверяем: confirmed есть, и его t_first >= времени gap    
    (hits считались заново после сброса)."""    
    x = gen_cw('CQ CQ DE RU0AOG RU0AOG K CQ CQ DE RU0AOG K',    
               freq=800.0, wpm=20, snr=20.0, seed=1)    
    n_blocks = len(x) // BLOCK    
    gap_block = n_blocks // 2    
    gap_t = gap_block * BLOCK / FS          # момент разрыва, с    
    conf, vis, err, _ = run_worker(    
        x, gap_at=gap_block, gap_n=2 * FS, verbose=verbose)    
    ok = (not err and len(conf) >= 1    
          and abs(conf[0][0] - 800.0) < 10.0    
          and conf[0][1] >= gap_t)          # t_first после разрыва    
    return ok, f'confirmed={conf} gap_t={gap_t:.1f}'    
  
  
def test_two_cw(verbose):  
    a = gen_cw('CQ CQ DE RU0AOG RU0AOG K', freq=800.0, wpm=20,  
               snr=20.0, seed=1).astype(np.float64)  
    b = gen_cw('TEST TEST DE UA1AAA UA1AAA', freq=1100.0, wpm=15,  
               snr=20.0, seed=2).astype(np.float64)  
    n = min(len(a), len(b))  
    x = ((a[:n] + b[:n]) * 0.5).astype(np.int16)  
    conf, vis, err, _ = run_worker(x, verbose=verbose)  
    freqs = [c[0] for c in conf]  
    ok = (not err  
          and any(abs(f - 800.0) < 10.0 for f in freqs)  
          and any(abs(f - 1100.0) < 10.0 for f in freqs))  
    return ok, f'confirmed={conf}'  
  
  
TESTS = {    
    'cw20': test_cw20,    
    'rtty': test_rtty,    
    'carrier': test_carrier,    
    'jtty': test_jtty,    
    'cw_gap': test_cw_gap,    
    'two_cw': test_two_cw,    
}    
  
  
def main():  
    argv = sys.argv[1:]  
    verbose = '--verbose' in argv  
    only = None  
    for i, a in enumerate(argv):  
        if a == '--only' and i + 1 < len(argv):  
            only = set(argv[i + 1].split(','))  
        elif a.startswith('--only='):  
            only = set(a.split('=', 1)[1].split(','))  
    names = [n for n in TESTS if only is None or n in only]  
    if not names:  
        sys.exit(f'unknown tests; available: {", ".join(TESTS)}')  
  
    n_pass = n_fail = 0  
    for name in names:  
        print(f'===== {name} =====')  
        try:  
            ok, info = TESTS[name](verbose)  
        except Exception as e:  
            ok, info = False, f'EXCEPTION {e!r}'  
        print(f'  {info}')  
        print(f'===== {name}: {"PASS" if ok else "FAIL"} =====\n')  
        n_pass += ok  
        n_fail += not ok  
    print(f'===== cw_proc_test: {n_pass} pass, {n_fail} fail =====')  
  
  
if __name__ == '__main__':  
    main()
