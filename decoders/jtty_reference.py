# decoders/jtty_reference.py — бит-в-бит порт референсного JTTY-декодера  
# (refs/jtty/jtty_decode.f90 + ana64a + gen_syncwave + correlators + tbcc.f90)  
# Standalone: только numpy/scipy. Эталон для сверки с jtty_decoder.py.  
  
import numpy as np    
from fractions import Fraction    
  
try:    
    from numba import njit    
    _HAVE_NUMBA = True    
except ImportError:    
    _HAVE_NUMBA = False    
  
# --- константы протокола (jtty_mod / jtty_fec / code_profiles) --------------  
FS_REF      = 12000          # референс ждёт 12 кГц на входе  
FS6         = 6000           # после ana64a  
NSPS12      = 384            # сэмплов/символ @12 кГц  
NSS         = 192            # сэмплов/символ @6 кГц  
NFFT        = 8192           # FFT sync-поиска, df2 = 0.732 Гц  
NH2         = NFFT // 2  
N_SYNC      = 13  
N_DATA      = 46             # JTTY_TBCC_INFORMATION_BITS = 34 + 12  
PAYLOAD_BITS = 34  
CRC_BITS    = 12  
NU          = 9              # memory_nu, K=10  
NSTATES     = 1 << NU        # 512  
G0, G1      = 0o1167, 0o1545 # generator_0/1 (code_profile)  
REG_MASK    = (1 << (NU + 1)) - 1   # 0x3FF  
STATE_MASK  = NSTATES - 1           # 0x1FF  
CRC_POLY    = 0x80F          # outer_polynomial  
CRC_TOP     = 1 << (CRC_BITS - 1)   # outer_top_bit_mask 0x800  
CRC_MASK    = (1 << CRC_BITS) - 1   # outer_register_mask 0xFFF  
IS13        = [0,2,2,3,0,0,3,2,1,3,1,2,0]  
ALPHABET    = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ +-./?!\"#$%,&*()_'=[]{}<>|:;"  
NEG_INF     = -1.0e30  
  
# --- jtty_tbcc_decoder.f90 / jtty_tbcc_list_decoder.f90 ---  
COHERENT_LENGTHS   = (1, 2, 4)   # ранги лестницы  
CIRCULAR_PASSES    = 2           # wraps  
PER_STATE_WIDTH    = 4           # P4: путей на состояние  
MAX_HYPOTHESES     = 4           # H4: кандидатов на CRC  
RESERVED_BIT       = 33          # JTTY_TBCC_RESERVED_BIT (1-based)  
  
  
# --- ana64a.f90: аналитический сигнал + децимация x2 -------------------------  
def ana64a(iwave):  
    """int16 @12k -> complex @6k. nfft1 = next pow2 >= npts."""  
    npts = len(iwave)  
    # nana = 2**nint(log(nchunk)/log(2)+0.5); nint(y)=floor(y+0.5) для y>0  
    nfft1 = 2 ** int(np.floor(np.log2(npts) + 1.0))
    nfft2 = nfft1 // 2  
    fac = 2.0 / (32767.0 * nfft1)  
    c0 = np.zeros(nfft1, dtype=np.complex128)  
    c0[:npts] = fac * iwave.astype(np.float64)  
    C = np.fft.fft(c0)  
    C[nfft2 // 2 + 1:nfft2] = 0.0         # c0(nfft2/2+1:nfft2-1)=0, включительно  
    C[0] *= 0.5  
    # inverse FFT половинного размера: берём первые nfft2 бинов  
    # four2a inverse без нормировки => nfft2 * np.fft.ifft    
    return np.fft.ifft(C[:nfft2]) * nfft2    
  
  
# --- gen_syncwave.f90: CPFSK-эталон преамбулы --------------------------------  
def gen_syncwave(nss):  
    twopi = 2.0 * np.pi  
    baud = FS6 / nss                       # 31.25  
    dt = 1.0 / FS6  
    csync = np.zeros(13 * nss, dtype=np.complex128)  
    phi = 0.0  
    k = 0  
    for i in range(13):  
        dphi = twopi * IS13[i] * baud * dt  
        for _ in range(nss):  
            csync[k] = complex(np.cos(phi), np.sin(phi))  
            phi += dphi  
            k += 1  
    return csync  
  
  
def gen_ctones(nss):  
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
  
  
# --- twkfreq.f90: сдвиг частоты ----------------------------------------------  
def twkfreq(x, df_hz, fs=FS6):  
    n = np.arange(len(x))  
    return x * np.exp(2j * np.pi * df_hz * n / fs)  
  
  
def db(x):  
    return 10.0 * np.log10(x) if x > 0 else -99.0  

def nint(x):  
    """Fortran NINT: округление к ближайшему, half away from zero."""  
    return int(np.floor(x + 0.5)) if x >= 0 else -int(np.floor(-x + 0.5))  
  
# --- jtty_tbcc_list_decoder.f90 ---------------------------------------------  
def _parity(v):  
    return bin(v).count('1') & 1  
  
def tbcc_transition(state, bit):  
    """jtty_tbcc_transition: (next_state, tone)."""  
    reg = ((state << 1) | bit) & REG_MASK  
    b0 = _parity(reg & G0)  
    b1 = _parity(reg & G1)  
    return reg & STATE_MASK, 2 * b0 + (b0 ^ b1)  
  
# Таблицы переходов (plan%next_state, plan%tone)  
_NEXT = np.zeros((NSTATES, 2), dtype=np.int32)  
_TONE = np.zeros((NSTATES, 2), dtype=np.int32)  
for _s in range(NSTATES):  
    for _b in range(2):  
        _NEXT[_s, _b], _TONE[_s, _b] = tbcc_transition(_s, _b)  
  
def coherent_metric(corr, first_symbol, tones):  
    """jtty_tbcc_coherent_metric: |sum corr[tone_i, sym_i]|^2 / L.  
    corr: (4,46) complex; tones: list длины L; first_symbol 0-based."""  
    s = 0j  
    for off, t in enumerate(tones):  
        s += corr[t, first_symbol + off]  
    return (s.real * s.real + s.imag * s.imag) / len(tones)  
  
def tailbiting_state(bits):  
    """jtty_tbcc_tailbiting_state: последние NU бит -> стартовое состояние."""  
    st = 0  
    for i in range(N_DATA - NU, N_DATA):  
        st = ((st << 1) | bits[i]) & STATE_MASK  
    return st  
  
def crc_valid(bits):  
    """jtty_tbcc_crc_valid: остаток деления на 0x80F == 0."""  
    reg = 0  
    for i in range(N_DATA):  
        reg ^= bits[i] << (CRC_BITS - 1)  
        if reg & CRC_TOP:  
            reg = ((reg << 1) ^ CRC_POLY) & CRC_MASK  
        else:  
            reg = (reg << 1) & CRC_MASK  
    return reg == 0  
  
def candidate_identity(bits):  
    """jtty_tbcc_candidate_identity: 46 бит -> int64."""  
    ident = 0  
    for i in range(N_DATA):  
        if bits[i]:  
            ident |= 1 << i  
    return ident  
  
def score_candidate(corr, coherent_length, bits):  
    """jtty_tbcc_score_candidate -> (metric, closed)."""  
    start = tailbiting_state(bits)  
    end = start  
    metric = 0.0  
    for bs in range(0, N_DATA, coherent_length):  
        bl = min(coherent_length, N_DATA - bs)  
        tones = []  
        for off in range(bl):  
            end, t = _NEXT[end, bits[bs + off]], _TONE[end, bits[bs + off]]  
            tones.append(int(t))  
        metric += coherent_metric(corr, bs, tones)  
    return metric, end == start  
  
def _survivor_precedes(cand, sv, prefix_length):  
    """survivor_precedes (list_decoder.f90:1103):  
    metric desc, origin_state asc, bits(1:prefix_length) lex asc.  
    cand/sv = [valid, metric, origin_state, bits]."""  
    if cand[1] != sv[1]:  
        return cand[1] > sv[1]  
    if cand[2] != sv[2]:  
        return cand[2] < sv[2]  
    for i in range(prefix_length):  
        if cand[3][i] != sv[3][i]:  
            return cand[3][i] < sv[3][i]  
    return False  
  
  
def _insert_survivor(lst, cand, width, prefix_length):  
    """insert_survivor (list_decoder.f90:1066): дедуп по  
    (origin_state, bits[0:prefix_length]) на КАЖДОМ блоке,  
    затем вставка по survivor_precedes. lst — список survivor-ов  
    [valid, metric, origin_state, bits], длина <= width."""  
    # дедупликация: тот же origin и тот же префикс бит  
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
        # дедуп по (origin, bits[:prefix])    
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
    """jtty_tbcc_list_wava_reference — бит-в-бит (survivor_t).  
    corr: (4,46) complex. Возвращает (cands, pool_count):  
    cands = [(bits, identity, clean_metric, wava_metric, start_state, crc_ok)]  
    по candidate_precedes, максимум MAX_HYPOTHESES."""  
    block_count = (N_DATA + coherent_length - 1) // coherent_length  
  
    # Предрасчёт блоков (как в reference-ветке, строки 548-567)  
    block_starts, block_lengths = [], []  
    branch_bits = []       # [block][word] -> list бит (MSB-first)  
    branch_end = []        # [block][state][word] -> end_state  
    branch_met = []        # [block][state][word] -> metric  
    for bi in range(block_count):  
        bs = bi * coherent_length                    # 0-based block_start  
        bl = min(coherent_length, N_DATA - bs)  
        block_starts.append(bs)  
        block_lengths.append(bl)  
        bcount = 1 << bl  
        bb = [[(w >> (bl - 1 - o)) & 1 for o in range(bl)]  
              for w in range(bcount)]                # unpack_branch_word  
        be = np.zeros((NSTATES, bcount), np.int32)  
        bm = np.zeros((NSTATES, bcount))  
        for w in range(bcount):  
            ib = bb[w]  
            for s in range(NSTATES):  
                st, tones = s, []  
                for o in range(bl):  
                    tones.append(int(_TONE[st, ib[o]]))   # тон ДО перехода  
                    st = _NEXT[st, ib[o]]  
                be[s, w] = st  
                bm[s, w] = coherent_metric(corr, bs, tones)  
        branch_bits.append(bb)  
        branch_end.append(be)  
        branch_met.append(bm)  
  
    if _HAVE_NUMBA and prune_reserved_zero:    
        # numba-путь: та же решётка, survivors в массивах (state, width)    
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
        # survivors: previous[state] = [[valid, metric, origin, bits], ...]    
        previous = [[] for _ in range(NSTATES)]    
        for s in range(NSTATES):    
            previous[s] = [[True, 0.0, s, [0] * N_DATA]]    
    
        for _wrap in range(CIRCULAR_PASSES):    
            # reset_frame_identity: origin=state, bits=0 для всех valid    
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
  
    # Пул замкнувшихся кандидатов (строки 612-643)  
    pool = {}  
    for s in range(NSTATES):  
        for sv in previous[s]:  
            if not sv[0] or sv[2] != s:  
                continue  
            ident = candidate_identity(sv[3])  
            if ident in pool:  
                if sv[1] > pool[ident][3] or \
                   (sv[1] == pool[ident][3] and s < pool[ident][4]):  
                    pool[ident][3], pool[ident][4] = sv[1], s  
                continue  
            cm, closed = score_candidate(corr, coherent_length, sv[3])  
            if not closed:  
                raise RuntimeError('closed TBCC survivor failed clean scoring')  
            pool[ident] = [sv[3], ident, cm, sv[1], s, crc_valid(sv[3])]  
  
    # candidate_precedes: clean desc, identity asc, start asc, wava desc  
    cands = sorted(pool.values(),  
                   key=lambda c: (-c[2], c[1], c[4], -c[3]))  
    return cands[:MAX_HYPOTHESES], len(pool)  
  
# --- jtty_tbcc_decoder.f90: лестница -----------------------------------------  
def jtty_tbcc_decode(zsym, zhalf):  
    """decode_ladder: ранги L=1,2,4 на zsym, затем L=1 на zhalf.  
    Возвращает (payload34|None, success, result-dict)."""  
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
            if not c[5]:                       # crc_valid  
                continue  
            if all(b == 0 for b in c[0][:PAYLOAD_BITS]):  
                break                          # all-zero sentinel  
            result.update(accepted_hypothesis_rank=rank,  
                          accepted_identity=c[1],  
                          accepted_metric=c[2],  
                          evaluated_rung_count=rung)  
            return c[0][:PAYLOAD_BITS], True, result  
  
    # fallback: half-symbol, только L=1 (фаза отброшена)  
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

  
# --- jtty_correlate_payload_symbols -------------------------------------------  
def correlate_payload(c1, payload_start, nss=NSS):  
    """zsym (4,46) complex, zhalf (4,46) real — как в референсе."""  
    ref = np.exp(2j * np.pi * np.outer(np.arange(4), np.arange(nss)) / nss)  
    zsym = np.zeros((4, N_DATA), dtype=np.complex128)  
    zhalf = np.zeros((4, N_DATA))  
    half = nss // 2  
    avail = min(N_DATA, (len(c1) - payload_start) // nss)  
    for sym in range(avail):  
        first = payload_start + sym * nss  
        seg = c1[first:first + nss]  
        z = np.conj(ref) @ seg          # sum(conjg(tone)*x) — как conjg(ctones)*c1  
        zsym[:, sym] = z  
        e = np.abs(ref[:, :half] @ np.conj(seg[:half])) ** 2 + \
            np.abs(ref[:, half:] @ np.conj(seg[half:])) ** 2  
        zhalf[:, sym] = np.sqrt(e)  
    return zsym, zhalf  
  
  
# --- unpack TEXT5 (jtty_mod.unpack_jtty / append_payload_chars) ---------------  
def unpack_payload(payload34):  
    """payload34: list[34] бит MSB-first -> (text, eom, valid)."""  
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
        chars.append(ALPHABET[idx])            # source_char: пробел = ' '  
    return ''.join(chars), eom, True  
  
  
# --- jtty_decode.f90: главная процедура ----------------------------------------  
class JttyReference:  
    def __init__(self, f0=953.125, ftol=100.0, smin=3.0, input_fs=16000,      
                 strict=False, top_k=3, soft_min=0.45, verbose=False):      
        self.f0, self.ftol, self.smin = f0, ftol, smin      
        self.strict = strict      
        self.top_k = top_k    
        self.soft_min = soft_min    
        self.verbose = verbose    
        self.input_fs = input_fs  
        frac = Fraction(FS_REF / input_fs).limit_denominator(1000)  
        self._rs_up, self._rs_down = frac.numerator, frac.denominator  
        self.csync = gen_syncwave(NSS)  
        self.ctones = gen_ctones(NSS)  
        # потоковое окно  
        self.chunk_s, self.hop_s = 4.0, 1.5
        self._buf = np.zeros(0, dtype=np.float32)  
        self._buf_start = 0          # индекс первого сэмпла буфера (в ед. input_fs)  
        self._next_win = 0           # начало следующего окна  
        self._seen = []              # (sample_idx) выданных декодов — дедуп  
  
    # -- ресэмплер: любой input_fs -> int16 @12k --  
    def _to_ref(self, block):  
        from scipy.signal import resample_poly  
        x = np.asarray(block, dtype=np.float32) * 32767.0  
        if self.input_fs != FS_REF:  
            x = resample_poly(x, self._rs_up, self._rs_down)  
        return np.clip(x, -32768, 32767).astype(np.int16)  
  
    # -- один чанк int16 @12k -> dict --  
    def decode_chunk(self, iwave, f0=None, ftol=None, smin=None,      
                     strict=None, top_k=None, soft_min=None):      
        """strict=True — бит-в-бит референс: один кандидат, гейт nsync>6.      
        strict=False — топ-K кандидатов + интерполяция f + мягкий гейт.      
        None — наследовать настройки объекта."""      
        f0 = self.f0 if f0 is None else f0      
        ftol = self.ftol if ftol is None else ftol      
        smin = self.smin if smin is None else smin      
        strict = self.strict if strict is None else strict    
        top_k = self.top_k if top_k is None else top_k    
        soft_min = self.soft_min if soft_min is None else soft_min    
        res = dict(success=False, text='', xdt=0.0, f1=0.0, snr=-99.0,  
                   nsync=0, eom=False, zsym=None, zhalf=None, s0=None,  
                   tbcc=None)  
        iwave = np.asarray(iwave)  
        if np.sum(np.abs(iwave)) == 0:  
            return res  
  
        nchunk = len(iwave)  
        nchunk6 = nchunk // 2  
        nframe6 = 59 * NSS  
        dt = 1.0 / FS6  
        df2 = FS6 / NFFT  
  
        c0 = ana64a(iwave)  
        c0[nchunk6:] = 0.0  
  
        # --- sync-поиск: matched filter + FFT ---  
        ja = max(3, int((f0 - ftol) / df2))  
        jb = min(NH2 - 2, int((f0 + ftol) / df2))  
        n13 = 13 * NSS    
        # Референс ищет в первой четверти кадра (nframe6/4), т.к. чанк    
        # выровнен по слоту. У нас окно свободное — ищем по всему чанку,    
        # куда помещается полный кадр (sync + 46 символов данных).    
        i0_max = max(0, nchunk6 - nframe6)    
        # Топ-K гипотез (i0, j): strict-режим использует только лучшую.    
        # Локальный максимум: пик должен быть >= соседей по i0 (шаг 12)    
        # — иначе один кадр даст десятки дублей вокруг истинного пика.    
        cand = []                       # (spk, i0, j, s)    
        prev_spk = {}                   # sm-пики предыдущей позиции i0    
        for i0 in range(0, i0_max + 1, 12):    
            c = np.zeros(NFFT, dtype=np.complex128)    
            c[:n13] = np.conj(self.csync) * c0[i0:i0 + n13]    
            C = np.fft.fft(c)    
            s = np.abs(C[:NH2 + 1]) ** 2    
            sm = np.zeros(NH2 + 1)    
            j0, j1 = ja, jb    
            sm[j0:j1 + 1] = (s[j0-2:j1-1] + 2*s[j0-1:j1] + 3*s[j0:j1+1]    
                             + 2*s[j0+1:j1+2] + s[j0+2:j1+3])    
            j = j0 + int(np.argmax(sm[j0:j1 + 1]))    
            spk = sm[j]    
            cand.append((spk, i0, j, s))    
            prev_spk[i0] = spk    
        # оставляем локальные максимумы по времени и топ-K по высоте    
        loc = [c for c in cand    
               if c[0] >= prev_spk.get(c[1] - 12, -1)    
               and c[0] >= prev_spk.get(c[1] + 12, -1)]    
        if not loc:    
            loc = cand    
        loc.sort(key=lambda c: -c[0])    
        cand = loc[:top_k] if not strict else loc[:1]    
        res['s0'] = cand[0][3] if cand else None    
    
        # --- перебор гипотез: верификация -> коррелятор -> FEC ---    
        for spk, i0best, jbest, s in cand:    
            xdt = i0best * dt    
            f1 = jbest * df2    
            # параболическая интерполяция частоты по sm[j-1..j+1]    
            if not strict and ja < jbest < jb:    
                sm_j = (s[jbest-2] + 2*s[jbest-1] + 3*s[jbest]    
                        + 2*s[jbest+1] + s[jbest+2])    
                sm_m = (s[jbest-3] + 2*s[jbest-2] + 3*s[jbest-1]    
                        + 2*s[jbest] + s[jbest+1])    
                sm_p = (s[jbest-1] + 2*s[jbest] + 3*s[jbest+1]    
                        + 2*s[jbest+2] + s[jbest+3])    
                denom = sm_m - 2*sm_j + sm_p    
                if denom < 0:    
                    f1 += 0.5 * (sm_m - sm_p) / denom * df2    
            res['xdt'], res['f1'] = xdt, f1    
    
            c1 = twkfreq(c0[:nchunk6], -f1)    
            pt = pa = 0.0    
            irx = [-1] * 13    
            for j in range(13):    
                i0 = nint(xdt / dt) + j * NSS    
                if i0 + NSS > nchunk6:    
                    break    
                pow4 = np.abs(np.conj(self.ctones).T @ c1[i0:i0 + NSS]) ** 2    
                irx[j] = int(np.argmax(pow4))    
                pt += pow4[IS13[j]]    
                pa += pow4.sum()    
            nsync = sum(1 for j in range(13) if irx[j] == IS13[j])    
            pn = (pa - pt) / 3.0    
            ssnr = db(pt / pn) if pn > 0 else -99.0    
            res['snr'], res['nsync'] = ssnr, nsync    
    
            if strict:    
                gate = nsync > 6 and ssnr > smin    
            else:    
                # мягкий гейт: доля энергии на ожидаемых sync-тонах    
                soft = pt / pa if pa > 0 else 0.0    
                gate = (nsync > 6 and ssnr > smin) or \
                       (soft > soft_min and ssnr > smin - 3.0)    
            if not gate:    
                continue    
    
            pstart = nint(xdt / dt) + 13 * NSS    
            zsym, zhalf = correlate_payload(c1, pstart)    
            res['zsym'], res['zhalf'] = zsym, zhalf    
    
            payload, ok, tbcc_res = jtty_tbcc_decode(zsym, zhalf)    
            res['tbcc'] = tbcc_res    
            if not ok:    
                continue    
            text, eom, valid = unpack_payload(payload)    
            res['eom'] = eom    
            if valid:    
                res['success'] = True    
                res['text'] = text    
                return res    
        return res    
  
    # -- потоковый вход: скользящее окно --  
    def feed(self, block):  
        block = np.asarray(block, dtype=np.float32)  
        self._buf = np.concatenate([self._buf, block])  
        out = []  
        win = int(self.chunk_s * self.input_fs)  
        hop = int(self.hop_s * self.input_fs)  
        while self._next_win + win <= self._buf_start + len(self._buf):  
            off = self._next_win - self._buf_start  
            chunk = self._to_ref(self._buf[off:off + win])  
            r = self.decode_chunk(chunk, strict=self.strict,    
                                  top_k=self.top_k, soft_min=self.soft_min)    
            if self.verbose:    
                print(f'  win @{self._next_win/self.input_fs:6.2f}s '    
                      f'nsync={r["nsync"]} snr={r["snr"]:.1f}', flush=True)    
            if r['success']:  
                key = self._next_win + int(r['xdt'] * self.input_fs)  
                if all(abs(key - p) > self.input_fs for p in self._seen):  
                    self._seen.append(key)  
                    r['sample_index'] = key  
                    out.append(r)  
            self._next_win += hop  
        # удерживаем буфер: не более chunk+hop истории    
        keep = win + hop    
        if len(self._buf) > keep:    
            drop = len(self._buf) - keep    
            self._buf = self._buf[drop:]    
            self._buf_start += drop    
        return out    
    
    def flush(self):        
        """Докормить нулями до конца последнего окна — один вызов feed."""        
        win = int(self.chunk_s * self.input_fs)        
        tail_end = self._buf_start + len(self._buf)        
        need = self._next_win + win - tail_end        
        if need <= 0:        
            return []        
        return self.feed(np.zeros(need, dtype=np.float32))        
  
  
if __name__ == '__main__':      
    import sys      
    from scipy.io import wavfile      
    strict = '--strict' in sys.argv        
    verbose = '-v' in sys.argv or '--verbose' in sys.argv      
    top_k, f0, ftol, smin = 3, 953.125, 100.0, 3.0      
    argv = []      
    for a in sys.argv[1:]:      
        if a.startswith('--topk='):      
            top_k = int(a.split('=', 1)[1])      
        elif a.startswith('--f0='):      
            f0 = float(a.split('=', 1)[1])      
        elif a.startswith('--ftol='):      
            ftol = float(a.split('=', 1)[1])      
        elif a.startswith('--smin='):      
            smin = float(a.split('=', 1)[1])      
        elif not a.startswith('--') and a != '-v':      
            argv.append(a)      
    fs, data = wavfile.read(argv[0])      
    if data.ndim > 1:      
        data = data[:, 0]      
    x = data.astype(np.float32)      
    if data.dtype == np.int16:      
        x /= 32767.0      
    # по умолчанию — расширенный режим (top-K + мягкий гейт);      
    # --strict для сверки с чистым референсом      
    ref = JttyReference(f0=f0, ftol=ftol, smin=smin, input_fs=fs,      
                        strict=strict, top_k=top_k, verbose=verbose)          
    for i in range(0, len(x), 8192):      
        for r in ref.feed(x[i:i + 8192]):      
            print(f"t={r['sample_index']/fs:7.2f}s f1={r['f1']:8.2f}Hz "    
                  f"snr={r['snr']:5.1f}dB nsync={r['nsync']} '{r['text']}'")  
    for r in ref.flush():    
        print(f"t={r['sample_index']/fs:7.2f}s f1={r['f1']:8.2f}Hz "    
              f"snr={r['snr']:5.1f}dB nsync={r['nsync']} '{r['text']}'")  

