# decoders/jtty_decoder.py — JTTY-декодер (4-FSK, 59 символов, TBCC K=10).  
# Порт WSJT-X refs/jtty: jtty_decode.f90 + jtty_spec.f90 + tbcc.f90.  
# Сигнал (RP2040_audio_dsp jtty_tx.h): f0=953.125 Гц, 4 тона с шагом 31.25 Гц,  
# символ 32 мс, кадр = 13 sync + 46 data, payload 34 бита + CRC-12.  
# Тракт: x -> метрики 4 тонов (Гёрцель, окно 1 символ, hop nsps/4)  
#        -> sync-поиск (>=8/13) -> 46 data-символов -> WAVA -> CRC12 -> TEXT5.  
import numpy as np  
from collections import deque  
import config  
from diagnostics import logger  
  
# --- параметры протокола -----------------------------------------------------  
TONE_STEP   = 31.25          # шаг тонов, Гц  
SYM_LEN     = 0.032          # длительность символа, с  
N_SYNC      = 13  
N_DATA      = 46  
N_SYM       = N_SYNC + N_DATA   # 59  
SYNC_MIN    = 8              # минимум совпадений sync для захвата  
  
# sync-вектор: индексы тонов 0..3 для 13 sync-символов.  
# TODO: сверить с jtty_tx.h (RP2040_audio_dsp) — взять оттуда точный вектор.  
SYNC = [0, 2, 1, 3, 0, 3, 1, 2, 3, 0, 2, 1, 3]  
  
# Gray-маппинг 2 бита -> тон (WSJT-X): 00->0, 01->1, 11->2, 10->3  
BITS2TONE = [0, 1, 3, 2]  
TONE2BITS = [0, 1, 3, 2]     # обратная: tone -> 2-бит код  
  
# TBCC: K=10, 512 состояний, генераторы из jtty_tx.h  
G0, G1 = 0o1167, 0o1545  
NSTATES  = 512  
PAYLOAD_BITS = 34  
CRC_BITS     = 12  
CRC_POLY     = 0x80F         # CRC-12  
  
# TEXT5: 34 бита -> 6 символов base-42 (алфавит JT65-подобный).  
# TODO: сверить с jtty_source_encoding.txt — порядок/алфавит.  
TEXT5_ALPHA = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ +-./?"  
TEXT5_BASE  = len(TEXT5_ALPHA)   # 42  
TEXT5_LEN   = 6  
  
  
def _parity(x):  
    return bin(x & 0x3FF).count('1') & 1  
  
  
# --- треллис TBCC (предрасчёт) ------------------------------------------------  
# state = 9 бит памяти; входной бит -> 10-битный регистр -> 2 выходных бита  
_TRE_NEXT = np.zeros((NSTATES, 2), dtype=np.int16)   # [state][bit] -> next  
_TRE_OUT  = np.zeros((NSTATES, 2), dtype=np.int8)    # [state][bit] -> 2-бит код  
for _s in range(NSTATES):  
    for _b in range(2):  
        reg = (_s << 1) | _b                          # 10 бит  
        _TRE_NEXT[_s, _b] = (reg >> 1) & 0x1FF  
        _TRE_OUT[_s, _b] = (_parity(reg & G0) << 1) | _parity(reg & G1)  
  
  
class JttyDecoder:  
    """Потоковый JTTY-декодер. process(block) -> str (может быть '')."""  
  
    def __init__(self, f0_hz=953.125, input_rate=config.FS):  
        self.fs = input_rate  
        self.f0 = f0_hz  
        self.freqs = [f0_hz + k * TONE_STEP for k in range(4)]  
        self.nsps = int(round(self.fs * SYM_LEN))     # 512 @ 16 кГц  
        self.hop = self.nsps // 4                     # 128 — шаг метрик  
  
        # окно Гёрцеля: комплексные тоны для 4 частот  
        n = np.arange(self.nsps)  
        self._tw = np.exp(-2j * np.pi *  
                          np.outer(self.freqs, n) / self.fs)   # (4, nsps)  
  
        # поток: сырой буфер + очередь символьных метрик  
        self._xbuf = np.zeros(0, dtype=np.float32)  
        self._sym_q = deque(maxlen=4 * N_SYM * 4)     # ~4 кадра метрик  
        self._sym_idx = 0                              # счётчик метрик  
        self._last_frame_end = -1                      # антидубль кадров  
  
        # состояние для отладки  
        self.sync_score = 0  
        self.snr_db = 0.0  
  
    # -- символьные метрики ---------------------------------------------------  
    def _push_metrics(self, block):  
        """Гёрцель по 4 тонам на окне nsps с шагом hop -> очередь метрик."""  
        self._xbuf = np.concatenate([self._xbuf, block])  
        while len(self._xbuf) >= self.nsps:  
            seg = self._xbuf[:self.nsps]  
            e = np.abs(self._tw @ seg) ** 2            # (4,) энергии тонов  
            self._sym_q.append(e)  
            self._sym_idx += 1  
            self._xbuf = self._xbuf[self.hop:]  
  
    # -- sync-поиск -----------------------------------------------------------  
    def _find_sync(self):  
        """Ищем кадр: позиция метрики i — старт, если >=SYNC_MIN из 13 sync  
        совпадают по argmax тона. Метрики идут с шагом hop=nsps/4,  
        поэтому символ j кадра = метрика i + 4*j."""  
        q = self._sym_q  
        need = 4 * N_SYM  
        if len(q) < need:  
            return None  
        best = None  
        # старт кадра — любая из последних позиций, где помещается кадр  
        for i in range(len(q) - need + 1):  
            score = 0  
            for j in range(N_SYNC):  
                if np.argmax(q[i + 4 * j]) == SYNC[j]:  
                    score += 1  
            if score >= SYNC_MIN:  
                if best is None or score > best[1]:  
                    best = (i, score)  
        if best is None:  
            return None  
        i, score = best  
        if i <= self._last_frame_end:  
            return None                              # кадр уже декодирован  
        self._last_frame_end = i + 4 * N_SYM  
        self.sync_score = score  
        return [q[i + 4 * j] for j in range(N_SYM)]  
  
    # -- WAVA (circular Viterbi, 2 прохода по 46 символам) ---------------------  
    def _wava(self, sym_e):  
        """sym_e: (46,4) энергии тонов. Возвращает 46 бит payload+CRC."""  
        # метрика перехода: для 2-битного выхода -> тон -> энергия  
        # met[t][code] = энергия тона, соответствующего коду  
        met = np.zeros((2 * N_DATA, 4), dtype=np.float64)  
        seq = np.concatenate([sym_e, sym_e])           # 92 символа (2 прохода)  
        for t in range(2 * N_DATA):  
            for code in range(4):  
                met[t, code] = seq[t][BITS2TONE[code]]  
  
        metric = np.full(NSTATES, -np.inf)  
        metric[0] = 0.0                                # старт: все состояния  
        # для tail-biting стартовое состояние неизвестно — инициализируем  
        # равномерно (0 для всех) — стандартный приём circular VA  
        metric[:] = 0.0  
        tb = np.zeros((2 * N_DATA, NSTATES), dtype=np.int8)  # traceback: бит  
  
        for t in range(2 * N_DATA):  
            nm = np.full(NSTATES, -np.inf)  
            for s in range(NSTATES):  
                if metric[s] == -np.inf:  
                    continue  
                for b in range(2):  
                    ns = _TRE_NEXT[s, b]  
                    m = metric[s] + met[t, _TRE_OUT[s, b]]  
                    if m > nm[ns]:  
                        nm[ns] = m  
                        tb[t, ns] = b  
            metric = nm  
  
        # traceback от лучшего конечного состояния, берём второй проход  
        s = int(np.argmax(metric))  
        bits = np.zeros(2 * N_DATA, dtype=np.int8)  
        for t in range(2 * N_DATA - 1, -1, -1):  
            b = tb[t, s]  
            bits[t] = b  
            # обратный переход: ищем предка — перебор 2 бит  
            # (state = (prev<<1|b)>>1 => prev = ((s<<1)|b) & 0x1FF с битом)  
            # проще: prev_state = ((s << 1) | b) >> 1 не однозначен;  
            # восстанавливаем: prev = (s >> 1) | (b << 8)? — нет.  
            # prev_state такое, что _TRE_NEXT[prev,b]==s:  
            # prev = ((s & 0xFF) << 1) | b  — младшие 8 бит s + входной бит  
            s = ((s & 0xFF) << 1) | b  
        return bits[N_DATA:]                           # второй проход = чистый  
  
    # -- CRC-12 ---------------------------------------------------------------  
    @staticmethod  
    def _crc12(bits):  
        """CRC-12 poly 0x80F по первым 34 битам, сравнение с последними 12."""  
        reg = 0  
        for i in range(PAYLOAD_BITS):  
            bit = int(bits[i]) ^ ((reg >> 11) & 1)  
            reg = ((reg << 1) & 0xFFF) | bit  
            if (reg >> 12) & 1 or ((reg >> 11) & 1 and False):  
                pass  
            if bit or True:  
                if (reg >> 11) & 1 and False:  
                    pass  
            # стандартный побитовый CRC  
            fb = ((reg >> 11) & 1)  
            # упрощённо: классический сдвиг  
            pass  
        # --- честная реализация ---  
        reg = 0  
        for i in range(PAYLOAD_BITS):  
            fb = ((reg >> 11) & 1) ^ int(bits[i])  
            reg = ((reg << 1) & 0xFFF)  
            if fb:  
                reg ^= CRC_POLY  
        crc = 0  
        for i in range(CRC_BITS):  
            crc = (crc << 1) | int(bits[PAYLOAD_BITS + i])  
        return reg == crc  
  
    # -- TEXT5 ----------------------------------------------------------------  
    @staticmethod  
    def _unpack_text5(bits):  
        v = 0  
        for i in range(PAYLOAD_BITS):  
            v = (v << 1) | int(bits[i])  
        chars = []  
        for _ in range(TEXT5_LEN):  
            v, r = divmod(v, TEXT5_BASE)  
            chars.append(TEXT5_ALPHA[r] if r < TEXT5_BASE else '?')  
        return ''.join(reversed(chars)).strip()  
  
    # -- основной вход ---------------------------------------------------------  
    def process(self, block):  
        block = np.asarray(block, dtype=np.float32)  
        self._push_metrics(block)  
        frame = self._find_sync()  
        if frame is None:  
            return ''  
  
        data_e = np.array(frame[N_SYNC:], dtype=np.float64)   # (46,4)  
        # SNR: пиковая тон-энергия vs медиана (как pt/pn в референсе)  
        pk = data_e.max(axis=1)  
        self.snr_db = float(10 * np.log10(  
            pk.mean() / (np.median(data_e) + 1e-12) + 1e-12))  
  
        bits = self._wava(data_e)  
        if not self._crc12(bits):  
            logger.emit("JTTY_CRC_FAIL", sync=self.sync_score,  
                        snr=f"{self.snr_db:.1f}")  
            return ''  
        text = self._unpack_text5(bits)  
        logger.emit("JTTY_DECODE", text=text, sync=self.sync_score,  
                    snr=f"{self.snr_db:.1f}")  
        return text + ' '  