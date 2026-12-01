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
N_DATA      = 46             # TOTAL_K  
PAYLOAD_BITS = 34  
CRC_BITS    = 12  
NU          = 9              # K=10  
NSTATES     = 1 << NU  
G0, G1      = 0o1167, 0o1545 # = 0x277, 0x365 (tbcc.f90 select_generator_polynomials)  
REG_MASK    = (1 << (NU + 1)) - 1  
CRC_POLY    = 0x80F  
CRC_TOP     = 1 << (CRC_BITS - 1)  
CRC_MASK    = (1 << CRC_BITS) - 1  
IS13        = [0,2,2,3,0,0,3,2,1,3,1,2,0]  
ALPHABET    = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ +-./?!\"#$%,&*()_'=[]{}<>|:;"  
GRAY4       = [0, 1, 3, 2]  
NEG_INF     = -1.0e30  
  
  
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
  
  
# --- tbcc.f90: build_incoming_tones + WAVA ------------------------------------  
def _parity(v):  
    return bin(v & 0xFFFFFFFF).count('1') & 1  
  
def build_incoming_tones():  
    tones = np.zeros((2, NSTATES), dtype=np.int8)  
    for s in range(NSTATES):  
        for b in range(2):  
            reg = s | (b << NU)  
            b0 = _parity(reg & G0)  
            b1 = _parity(reg & G1)  
            tones[b, s] = GRAY4[2 * b0 + b1]  
    return tones  
  
_TONES = build_incoming_tones()  
  
  
def tbcc_wava_fsk_decode(tone_energies, list_size=128, max_iters=2,  
                         reserved_zero_bit=33):  
    """Порт tbcc_wava_fsk_decode. tone_energies: (4, 46) real.  
    Возвращает (payload34 list[int] или None, success, candidates)."""  
    prev_m = np.zeros(NSTATES)  
    tb = np.zeros((NSTATES, N_DATA), dtype=np.int8)  
  
    for _ in range(max_iters):  
        for t in range(N_DATA):  
            curr_m = np.full(NSTATES, NEG_INF)  
            e = tone_energies[:, t]  
            for s in range(NSTATES):  
                p0 = (s >> 1) & (NSTATES - 1)  
                m0 = prev_m[p0] + e[_TONES[0, s]]  
                p1 = p0 | (1 << (NU - 1))  
                m1 = prev_m[p1] + e[_TONES[1, s]]  
                if m0 > m1:  
                    curr_m[s] = m0; tb[s, t] = 0  
                else:  
                    curr_m[s] = m1; tb[s, t] = 1  
            prev_m = curr_m  
    curr_m = prev_m  
  
    # traceback + tail-biting check -> sorted candidate list  
    cands = []  # (metric, bits)  
    for s in range(NSTATES):  
        cs = s  
        bits = [0] * N_DATA  
        for t in range(N_DATA - 1, -1, -1):  
            bits[t] = cs & 1  
            ps = (cs >> 1) & (NSTATES - 1)  
            if tb[cs, t] == 1:  
                ps |= 1 << (NU - 1)  
            cs = ps  
        if cs == s:  
            cands.append((curr_m[s], bits))  
    cands.sort(key=lambda c: -c[0])  
    cands = cands[:list_size]  
  
    # CRC + reserved-bit фильтр  
    for metric, bits in cands:  
        if metric <= -1.0e29:  
            continue  
        if bits[reserved_zero_bit - 1] != 0:   # 1-based, как в Fortran  
            continue  
        reg = 0  
        for i in range(N_DATA):  
            reg ^= bits[i] << (CRC_BITS - 1)  
            if reg & CRC_TOP:  
                reg = ((reg << 1) ^ CRC_POLY) & CRC_MASK  
            else:  
                reg = (reg << 1) & CRC_MASK  
        if reg == 0:  
            return bits[:PAYLOAD_BITS], True, cands  
    return None, False, cands  
  
  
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
                   candidates=None)  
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
  
        # --- WAVA: метрики = |z|^2 (энергии тонов) ---  
        tone_e = np.abs(zsym) ** 2  
        payload, ok, cands = tbcc_wava_fsk_decode(tone_e)  
        res['candidates'] = cands  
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

