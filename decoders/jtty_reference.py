# decoders/jtty_reference.py — бит-в-бит порт референсного JTTY-декодера  
# (refs/jtty/jtty_decode.f90 + ana64a + gen_syncwave + correlators + tbcc.f90)  
# Standalone: только numpy/scipy. Эталон для сверки с jtty_decoder.py.  
  
import numpy as np  
from fractions import Fraction  
  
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
    nfft1 = 1 << int(np.ceil(np.log2(npts)))  
    nfft2 = nfft1 // 2  
    fac = 2.0 / (32767.0 * nfft1)  
    c0 = np.zeros(nfft1, dtype=np.complex128)  
    c0[:npts] = fac * iwave.astype(np.float64)  
    C = np.fft.fft(c0)  
    C[nfft2 // 2 + 1:nfft2 - 1] = 0.0     # обнулить отрицательные частоты  
    C[0] *= 0.5  
    # inverse FFT половинного размера: берём первые nfft2 бинов  
    out = np.fft.ifft(C[:nfft2]) * (nfft1 / nfft2) * 0.5  
    # four2a inverse без нормировки: масштаб подобран так, чтобы  
    # амплитуда соответствовала оригиналу (fac уже учитывает nfft1)  
    return out  
  
  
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
  
def _insert_survivor(lst, cand, width):  
    """insert_survivor: вставка по убыванию metric, tie -> меньший key.  
    lst — список [metric, key, bits] длины <= width."""  
    key = cand[1]  
    pos = len(lst)  
    for i, (m, k, _) in enumerate(lst):  
        if cand[0] > m or (cand[0] == m and key < k):  
            pos = i  
            break  
    if pos >= width:  
        return  
    lst.insert(pos, cand)  
    del lst[width:]  
  
def list_wava(corr, coherent_length, prune_reserved_zero=True):  
    """jtty_tbcc_list_wava_reference — неоптимизированная ветка,  
    бит-в-бит (survivor_t вместо packed_survivor_t).  
    corr: (4,46) complex. Возвращает список кандидатов  
    [(bits, identity, clean_metric, wava_metric, start_state, crc_ok)]  
    по убыванию clean_metric, максимум MAX_HYPOTHESES."""  
    block_count = (N_DATA + coherent_length - 1) // coherent_length  
    max_branch = 1 << coherent_length  
  
    # Предрасчёт блоков: branch_bits/end_states/metrics  
    block_starts, block_lengths = [], []  
    branch_bits = []       # [block][word] -> list бит  
    branch_end = []        # [block][state][word] -> end_state  
    branch_met = []        # [block][state][word] -> metric  
    for bi in range(block_count):  
        bs = bi * coherent_length  
        bl = min(coherent_length, N_DATA - bs)  
        block_starts.append(bs)  
        block_lengths.append(bl)  
        bcount = 1 << bl  
        bb, be, bm = [], np.zeros((NSTATES, bcount), np.int32), \
                     np.zeros((NSTATES, bcount))  
        for w in range(bcount):  
            ib = [(w >> (bl - 1 - o)) & 1 for o in range(bl)]  
            bb.append(ib)  
            for s in range(NSTATES):  
                st, tones = s, []  
                for o in range(bl):  
                    st, t = _NEXT[st, ib[o]], _TONE[st, ib[o]]  
                    tones.append(int(t))  
                be[s, w] = st  
                bm[s, w] = coherent_metric(corr, bs, tones)  
        branch_bits.append(bb)  
        branch_end.append(be)  
        branch_met.append(bm)  
  
    # survivors: previous[state] = список [metric, key, bits]  
    # key = (origin << N_DATA) | identity-префикс (как packed key без valid)  
    previous = [[] for _ in range(NSTATES)]  
    for s in range(NSTATES):  
        previous[s] = [[0.0, s << N_DATA, [0] * N_DATA]]  
  
    for _wrap in range(CIRCULAR_PASSES):  
        # reset_frame_identity: обнулить биты, origin = state  
        for s in range(NSTATES):  
            for sv in previous[s]:  
                sv[1] = s << N_DATA  
                sv[2] = [0] * N_DATA  
        for bi in range(block_count):  
            bs, bl = block_starts[bi], block_lengths[bi]  
            bcount = 1 << bl  
            current = [[] for _ in range(NSTATES)]  
            for s in range(NSTATES):  
                for sv in previous[s]:  
                    for w in range(bcount):  
                        if prune_reserved_zero and \
                           bs <= RESERVED_BIT - 1 < bs + bl:  
                            if branch_bits[bi][w][RESERVED_BIT - 1 - bs] != 0:  
                                continue  
                        es = branch_end[bi][s, w]  
                        ext_m = sv[0] + branch_met[bi][s, w]  
                        ext_bits = sv[2][:]  
                        ext_bits[bs:bs + bl] = branch_bits[bi][w]  
                        # key: origin-биты сохраняем, дописываем branch word  
                        ident = 0  
                        for o in range(bl):  
                            if branch_bits[bi][w][o]:  
                                ident |= 1 << (N_DATA - bs - o - 1)  
                        ext_key = sv[1] | ident  
                        _insert_survivor(current[es],  
                                         [ext_m, ext_key, ext_bits],  
                                         PER_STATE_WIDTH)  
            previous = current  
  
    # Сбор пула замкнувшихся кандидатов  
    pool = {}  
    for s in range(NSTATES):  
        for sv in previous[s]:  
            origin = sv[1] >> N_DATA  
            if origin != s:  
                continue  
            ident = sv[1] & ((1 << N_DATA) - 1)  
            if ident in pool:  
                if sv[0] > pool[ident][3] or \
                   (sv[0] == pool[ident][3] and s < pool[ident][4]):
                    pool[ident][3], pool[ident][4] = sv[0], s  
                continue  
            bits = [(ident >> i) & 1 for i in range(N_DATA)]  
            cm, closed = score_candidate(corr, coherent_length, bits)  
            if not closed:  
                raise RuntimeError('closed TBCC survivor failed clean scoring')  
            pool[ident] = [bits, ident, cm, sv[0], s,  
                           crc_valid(bits)]  
  
    cands = sorted(pool.values(), key=lambda c: -c[2])  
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
        z = ref @ np.conj(seg)          # conjg(ref)*x — как conjg(ctones)*c1  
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
    if reserved != 0 or (atom & 0x03) != 3:  
        return '', eom, False  
    packed = atom >> 2  
    chars = []  
    for i in range(4, -1, -1):  
        idx = (packed >> (6 * i)) & 0x3F  
        c = ALPHABET[idx] if idx < 64 else '?'  
        chars.append('~' if c == ' ' else c)   # '~' = маркер пробела, как в референсе  
    return ''.join(chars), eom, True  
  
  
# --- jtty_decode.f90: главная процедура ----------------------------------------  
class JttyReference:  
    def __init__(self, f0=953.125, ftol=100.0, smin=3.0, input_fs=16000):  
        self.f0, self.ftol, self.smin = f0, ftol, smin  
        self.input_fs = input_fs  
        frac = Fraction(FS_REF / input_fs).limit_denominator(1000)  
        self._rs_up, self._rs_down = frac.numerator, frac.denominator  
        self.csync = gen_syncwave(NSS)  
        self.ctones = gen_ctones(NSS)  
        # потоковое окно  
        self.chunk_s, self.hop_s = 4.0, 2.0  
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
    def decode_chunk(self, iwave, f0=None, ftol=None, smin=None):  
        f0 = self.f0 if f0 is None else f0  
        ftol = self.ftol if ftol is None else ftol  
        smin = self.smin if smin is None else smin  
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
        sbest = 0.0; fbest = 0.0; xdtbest = 0.0; s0 = None  
        n13 = 13 * NSS  
        for i0 in range(0, nframe6 // 4 + 1, 12):  
            if i0 + n13 > nchunk6:  
                break  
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
            if spk > sbest:  
                s0 = sm; sbest = spk; fbest = j * df2; xdtbest = i0 * dt  
        res['s0'] = s0  
        xdt, f1 = xdtbest, fbest  
        res['xdt'], res['f1'] = xdt, f1  
  
        # --- сдвиг на -f1, верификация sync ---  
        c1 = twkfreq(c0[:nchunk6], -f1)  
        pt = pa = 0.0  
        irx = []  
        for j in range(13):  
            i0 = int(round(xdt / dt)) + j * NSS  
            if i0 + NSS > nchunk6:  
                break  
            pow4 = np.abs(np.conj(self.ctones).T @ c1[i0:i0 + NSS]) ** 2  
            irx.append(int(np.argmax(pow4)))  
            pt += pow4[IS13[j]]  
            pa += pow4.sum()  
        pn = (pa - pt) / 3.0  
        ssnr = db(pt / pn) if pn > 0 else -99.0  
        nsync = sum(1 for j, t in enumerate(irx) if t == IS13[j])  
        res['snr'], res['nsync'] = ssnr, nsync  
        if not (nsync > 6 and ssnr > smin):  
            return res  
  
        # --- коррелятор данных ---  
        pstart = int(round(xdt / dt)) + 13 * NSS  
        zsym, zhalf = correlate_payload(c1, pstart)  
        res['zsym'], res['zhalf'] = zsym, zhalf  
  
        # --- jtty_tbcc_decode: лестница list-WAVA L=1/2/4 + half-symbol ---  
        payload, ok, tbcc_res = jtty_tbcc_decode(zsym, zhalf)  
        res['tbcc'] = tbcc_res  
        if not ok:  
            return res  
        text, eom, valid = unpack_payload(payload)  
        res['eom'] = eom  
        if valid:  
            res['success'] = True  
            res['text'] = text  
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
            r = self.decode_chunk(chunk)  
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
  
  
if __name__ == '__main__':  
    import sys  
    from scipy.io import wavfile  
    fs, data = wavfile.read(sys.argv[1])  
    if data.ndim > 1:  
        data = data[:, 0]  
    x = data.astype(np.float32)  
    if data.dtype == np.int16:  
        x /= 32767.0  
    ref = JttyReference(input_fs=fs)  
    for i in range(0, len(x) - 8192, 8192):  
        for r in ref.feed(x[i:i + 8192]):  
            print(f"t={r['sample_index']/fs:7.2f}s f1={r['f1']:8.2f}Hz "  
                  f"snr={r['snr']:5.1f}dB nsync={r['nsync']} '{r['text']}'")  

