# decoders/jtty_decoder.py — JTTY-декодер (4-FSK, 59 символов, TBCC K=10).  
# Порт WSJT-X refs/jtty: jtty_decode.f90 + jtty_spec.f90 + tbcc.f90.  
# Сигнал (RP2040_audio_dsp jtty_tx.h): f0=953.125 Гц, 4 тона с шагом 31.25 Гц,  
# символ 32 мс, кадр = 13 sync + 46 data, payload 34 бита + CRC-12.  
# Тракт: x -> метрики 4 тонов (Гёрцель, окно 1 символ, hop nsps/4)  
#        -> sync-поиск (>=8/13) -> 46 data-символов -> WAVA -> CRC12 -> TEXT5.  
import numpy as np  
from collections import deque  
import queue, threading  
import config  
from diagnostics import logger  
  
# --- параметры протокола -----------------------------------------------------  
TONE_STEP   = 31.25          # шаг тонов, Гц  
SYM_LEN     = 0.032          # длительность символа, с  
N_SYNC      = 13  
N_DATA      = 46  
N_SYM       = N_SYNC + N_DATA   # 59  
  
# sync-вектор: индексы тонов 0..3 для 13 sync-символов.  
SYNC = [0, 2, 2, 3, 0, 0, 3, 2, 1, 3, 1, 2, 0]   # is13 из jtty_fec.f90  
  
# Gray-маппинг 2 бита -> тон (WSJT-X): 00->0, 01->1, 11->2, 10->3  
BITS2TONE = [0, 1, 3, 2]  
TONE2BITS = [0, 1, 3, 2]     # обратная: tone -> 2-бит код  
  
# TBCC: K=10, 512 состояний, генераторы из jtty_tx.h  
G0, G1 = 0o1167, 0o1545  
NSTATES  = 512  
PAYLOAD_BITS = 34  
CRC_BITS     = 12  
CRC_POLY     = 0x80F         # CRC-12  
  
# TEXT5 (jtty_source_encoding.txt): биты 1-30 = 5 символов по 6 бит  
# в порядке передачи, биты 31-32 = '11', бит 33 = reserved 0, бит 34 = EOM.  
JTTY_ALPHABET = ("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"  
                 " +-./?!\"#$%,&*()_'=[]{}<>|:;")   # 64 символа  
TEXT5_LEN = 5  
  
  
def _parity(x):  
    return bin(x & 0x3FF).count('1') & 1  
  
  
# --- треллис TBCC (предрасчёт) ------------------------------------------------  
# state = 9 бит памяти; входной бит -> 10-битный регистр -> 2 выходных бита  
_TRE_NEXT = np.zeros((NSTATES, 2), dtype=np.int16)   # [state][bit] -> next  
_TRE_OUT  = np.zeros((NSTATES, 2), dtype=np.int8)    # [state][bit] -> 2-бит код  
for _s in range(NSTATES):  
    for _b in range(2):  
        reg = (_s << 1) | _b                          # 10 бит  
        _TRE_NEXT[_s, _b] = reg & 0x1FF  
        _TRE_OUT[_s, _b] = (_parity(reg & G0) << 1) | _parity(reg & G1)  
  
# --- обратный треллис для векторного Витерби (как tbcc.f90) -------------------  
# Для финального состояния s предки: s>>1 (dropped=0) и (s>>1)|256 (dropped=1).  
# Тон перехода считается по 10-битному регистру: состояние + dropped-бит.  
_PREV0 = np.arange(NSTATES, dtype=np.int32) >> 1          # предок, dropped=0  
_PREV1 = _PREV0 | (1 << 8)                                # предок, dropped=1  
_TONE0 = np.zeros(NSTATES, dtype=np.int8)                 # тон при dropped=0  
_TONE1 = np.zeros(NSTATES, dtype=np.int8)                 # тон при dropped=1  

for _s in range(NSTATES):  
    for _d in range(2):  
        reg = _s | (_d << 9)                              # 10-битный регистр  
        _tone = BITS2TONE[(_parity(reg & G0) << 1) | _parity(reg & G1)]  
        if _d:  
            _TONE1[_s] = _tone  
        else:  
            _TONE0[_s] = _tone  

# --- план суперпереходов для list-декодера (build_plan из референса) ---------  
# Для coherent_length L: блок из L символов = один суперпереход по L входным  
# битам. branch_end_states[s][w] — финальное состояние, branch_sequence_indices  
# [s][w] — слово из L тонов (индекс в массиве метрик блока).  
def _build_plan(L):  
    n_branch = 1 << L                       # L входных бит -> 2^L веток  
    end = np.zeros((NSTATES, n_branch), dtype=np.int16)  
    tones = np.zeros((NSTATES, n_branch), dtype=np.int16)  
    for s in range(NSTATES):  
        for w in range(n_branch):  
            st = s  
            tw = 0  
            for i in range(L):  
                b = (w >> (L - 1 - i)) & 1          # биты в порядке передачи  
                reg = (st << 1) | b  
                st = reg & 0x1FF  
                tw = (tw << 2) | BITS2TONE[  
                    (_parity(reg & G0) << 1) | _parity(reg & G1)]  
            end[s, w] = st  
            tones[s, w] = tw  
    return end, tones  
  
_PLAN4_END, _PLAN4_TONES = _build_plan(4)   # основной план L=4  
_PLAN2_END, _PLAN2_TONES = _build_plan(2)   # хвост: 46 = 11*4 + 2  
  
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
        self._frame_start = -1                         # старт текущего кадра  

        # состояние для отладки  
        self.sync_score = 0  
        self.sync_snr = -99.0  
        self.snr_db = 0.0  
  
        # WAVA в отдельном потоке: ~115 мс на кадр не должны  
        # блокировать DSP-поток (подвисания водопада)  
        self._frame_q = queue.Queue(maxsize=4)   # захваченные кадры  
        self._out = deque(maxlen=8)              # готовый текст -> process()  
        # история метрик кадров для накопления (этап 3):  
        # (frame_start, data_e) — маяк повторяет посылку каждые ~236 метрик  
        self._frame_hist = deque(maxlen=16)  
        # план суперпереходов для list-декодера (этап 4)  
        self._list_coh = getattr(config, 'JTTY_LIST_COHERENT', 4)  
        if self._list_coh == 4:  
            self._plan_end, self._plan_tones = _PLAN4_END, _PLAN4_TONES  
        else:  
            self._plan_end, self._plan_tones = _build_plan(self._list_coh)  
        # хвостовой план: 46 = 11*L + tail; для L=4 tail=2, для L=2 tail=0  
        tail = N_DATA % self._list_coh  
        if tail:  
            self._tail_end, self._tail_tones = (  
                (_PLAN2_END, _PLAN2_TONES) if tail == 2  
                else _build_plan(tail))  
        else:  
            self._tail_end = self._tail_tones = None  
        self._list_width = getattr(config, 'JTTY_LIST_WIDTH', 4)  
        self._list_hyp = getattr(config, 'JTTY_LIST_HYPOTHESES', 4)  
        self._decoder = getattr(config, 'JTTY_DECODER', 'wava')  
        # когерентная метрика: дераотация z к общей фазовой опоре (sample 0)  
        self._coh_metric = getattr(config, 'JTTY_COHERENT_METRIC', False)  
  
        self._stop = threading.Event()  
        self._worker = threading.Thread(target=self._decode_loop,  
                                        daemon=True)  
        self._worker.start()  
  
    # -- символьные метрики ---------------------------------------------------  
    def _push_metrics(self, block):  
        """Гёрцель по 4 тонам на окне nsps с шагом hop -> очередь метрик."""  
        self._xbuf = np.concatenate([self._xbuf, block])  
        while len(self._xbuf) >= self.nsps:  
            seg = self._xbuf[:self.nsps]  
            z = self._tw @ seg                         # (4,) комплексные  
            self._sym_q.append(z)                      # корреляции Гёрцеля  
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
        base = self._sym_idx - len(q)               # абсолютный индекс q[0]  
        best = None  
        best_sc = 0                                  # лучший score для дампа  
        # старт кадра — любая позиция, где помещается кадр;  
        # позиции внутри уже декодированного кадра пропускаем  
        smin = getattr(config, 'JTTY_SMIN_DB', 4.6)  
        nmin = getattr(config, 'JTTY_SYNC_MIN_HARD', 6)  
        for i in range(len(q) - need + 1):  
            if base + i < self._last_frame_end:  
                continue                             # кадр уже декодирован  
            # когерентная метрика как в jtty_decode.f90:  
            # pt = энергия ожидаемых sync-тонов, pa = полная энергия  
            score = 0  
            pt = 0.0  
            pa = 0.0  
            for j in range(N_SYNC):  
                e = np.abs(q[i + 4 * j]) ** 2          # энергии из z  
                if np.argmax(e) == SYNC[j]:  
                    score += 1  
                pt += e[SYNC[j]]  
                pa += e.sum()  
            if score > best_sc:  
                best_sc = score  
            pn = (pa - pt) / 3.0                     # шум на тон  
            ssnr = 10 * np.log10(pt / pn) if pn > 0 else -99.0  
            # референс: nsync > 6 .and. snr > smin  
            if score > nmin and ssnr > smin:  
                if best is None or pt > best[2]:     # лучший по когерентной мощности  
                    best = (i, score, pt, ssnr)  
        if best is None:  
            # раз в ~2 с логируем лучший score — видно, доходит ли до порога  
            if self._sym_idx % 256 < 4:  
                logger.emit("JTTY_SYNC_MAX", score=best_sc)  
            return None  
        i, score, pt, ssnr = best  
        # помечаем только старт — при CRC-фейле соседние позиции  
        # останутся доступны для повторной попытки  
        self._last_frame_end = base + i + 1  
        self._frame_start = base + i          # для антидубля после декода  
        self.sync_score = score  
        self.sync_snr = float(ssnr)  
        # контроль: захваченный кадр — argmax-тоны sync-символов  
        sync_tones = ''.join(str(int(np.argmax(np.abs(q[i + 4 * j]))))  
                             for j in range(N_SYNC))  
        logger.emit("JTTY_SYNC_HIT", score=score, pos=base + i,  
                    ssnr=f"{ssnr:.1f}", tones=sync_tones)  
        return [q[i + 4 * j] for j in range(N_SYM)]  
  
    # -- WAVA (circular Viterbi, порт tbcc.f90) --------------------------------  
    WAVA_STARTS = getattr(config, 'JTTY_WAVA_STARTS', 128)  # топ-N стартов  
  
    def _viterbi(self, met, metric):  
        """Один векторный прогон Витерби по 92 символам.  
        met: (92,4) энергии тонов; metric: (512,) начальные метрики.  
        Возвращает (metric, tb) — финальные метрики и traceback-предков."""  
        tb = np.zeros((2 * N_DATA, NSTATES), dtype=np.int16)  
        for t in range(2 * N_DATA):  
            e = met[t]  
            m0 = metric[_PREV0] + e[_TONE0]   # путь через dropped=0  
            m1 = metric[_PREV1] + e[_TONE1]   # путь через dropped=1  
            use1 = m1 > m0  
            metric = np.where(use1, m1, m0)  
            tb[t] = np.where(use1, _PREV1, _PREV0)  
        return metric, tb  
  
    def _wava(self, sym_z):  
        """sym_z: (46,4) комплексные корреляции тонов.  
        Как tbcc.f90: сначала общий прогон (все состояния равны) -> топ-N  
        финальных состояний как кандидаты стартов; затем per-start-state  
        прогоны с инициализацией только в s0 и проверкой замыкания.  
        Возвращает список (metric, bits) кандидатов по убыванию метрики."""  
        sym_e = np.abs(sym_z) ** 2                     # некогерентные метрики  
        seq = np.concatenate([sym_e, sym_e])           # 92 символа (2 прохода)  
  
        # проход 0: все состояния допустимы -> топ-N финалов = кандидаты s0  
        m0, _ = self._viterbi(seq, np.zeros(NSTATES))  
        starts = np.argsort(m0)[-self.WAVA_STARTS:][::-1]  
  
        candidates = []  
        for s0 in starts:  
            s0 = int(s0)  
            metric = np.full(NSTATES, -np.inf)  
            metric[s0] = 0.0  
            metric, tb = self._viterbi(seq, metric)  
  
            s = int(np.argmax(metric))  
            if s != s0:  
                continue                        # лучший путь не вернулся в s0  
            bits = np.zeros(2 * N_DATA, dtype=np.int8)  
            for t in range(2 * N_DATA - 1, -1, -1):  
                bits[t] = s & 1                 # входной бит = LSB next  
                s = int(tb[t, s])  
            if s != s0:  
                continue                        # путь не замкнулся  
            candidates.append((float(metric[s0]), bits[N_DATA:]))  
  
        candidates.sort(key=lambda c: -c[0])    # по убыванию метрики    
        return candidates    
  
    # -- list-декодер (порт jtty_tbcc_list_decoder.f90) ------------------------    
    def _list_wava(self, sym_z, df=0.0):    
        """List-WAVA по суперпереходам: P путей на состояние, когерентные    
        метрики блоков по L символов, дедупликация по ключу (биты+origin).    
        sym_z: (46,4) комплексные корреляции тонов.    
        df — смещение частоты сигнала (fpk), нужно когерентной метрике.    
        Возвращает список (metric, key) замкнутых кандидатов по убыванию.    
        key: биты 0..45 — входное слово (по L бит на блок, MSB-first),    
        биты 46..55 — origin (стартовое состояние)."""    
        L = self._list_coh    
        P = self._list_width    
        H = self._list_hyp    
        nbr = 1 << L    
        nblocks = N_DATA // L                      # 11 при L=4    
        tail = N_DATA - nblocks * L                # 2 при L=4    
        # фаза, набегающая за символ на каждом тоне (CPFSK-память):    
        # после символа тона k фаза сигнала сдвигается на w_step[k]    
        w_step = 2 * np.pi * (np.array(self.freqs) + df) * self.nsps / self.fs     
    
        # метрики блоков храним как комплексные корреляции —    
        # когерентная метрика ветки считается по её тонам    
        blk = []    
        for b in range(nblocks):    
            blk.append(sym_z[b * L:(b + 1) * L])           # (L,4) complex    
        if tail:    
            blk.append(sym_z[nblocks * L:])                # (tail,4)     
    
        # survivors[s] = список (metric, key) — до P путей на состояние    
        survivors = [[] for _ in range(NSTATES)]    
        for s in range(NSTATES):    
            survivors[s].append((0.0, s << N_DATA))  # key: origin в старших битах    
    
        # прогон по суперблокам    
        for b in range(nblocks):    
            z = blk[b]                             # (L,4) комплексные    
            new = [[] for _ in range(NSTATES)]    
            for s in range(NSTATES):    
                if not survivors[s]:    
                    continue    
                ends = self._plan_end[s]           # (nbr,) конечные состояния    
                tws = self._plan_tones[s]          # (nbr,) слова тонов    
                for w in range(nbr):    
                    tw = int(tws[w])    
                    if self._coh_metric:    
                        # когерентная метрика с фазовой памятью CPFSK:    
                        # ожидаемая фаза ветки накапливается по её тонам,    
                        # z каждого символа дераотируется своей фазой    
                        zc = 0j    
                        phi = 0.0    
                        for i in range(L):    
                            t_i = (tw >> (2 * (L - 1 - i))) & 3    
                            zc += z[i, t_i] * np.exp(-1j * phi)    
                            phi += w_step[t_i]    
                        bm = abs(zc) ** 2    
                    else:    
                        # некогерентная: сумма энергий по тонам ветки    
                        bm = 0.0    
                        for i in range(L):    
                            bm += abs(z[i, (tw >> (2 * (L - 1 - i))) & 3]) ** 2    
                    ns = int(ends[w])    
                    for m, key in survivors[s]:    
                        new[ns].append((m + bm, key | (w << (b * L))))     
            # отбор топ-P на состояние с дедупликацией по ключу    
            for s in range(NSTATES):    
                if len(new[s]) > P:    
                    new[s].sort(key=lambda c: -c[0])    
                    seen = set()    
                    keep = []    
                    for m, key in new[s]:    
                        if key in seen:    
                            continue    
                        seen.add(key)    
                        keep.append((m, key))    
                        if len(keep) == P:    
                            break    
                    new[s] = keep    
            survivors = new    
    
        # хвостовой блок (tail < L) — план _tail_*    
        if tail:    
            z = blk[nblocks]                       # (tail,4) комплексные    
            nbr_t = 1 << tail    
            new = [[] for _ in range(NSTATES)]    
            for s in range(NSTATES):    
                if not survivors[s]:    
                    continue    
                ends = self._tail_end[s]    
                tws = self._tail_tones[s]    
                for w in range(nbr_t):    
                    tw = int(tws[w])    
                    if self._coh_metric:    
                        zc = 0j    
                        phi = 0.0    
                        for i in range(tail):    
                            t_i = (tw >> (2 * (tail - 1 - i))) & 3    
                            zc += z[i, t_i] * np.exp(-1j * phi)    
                            phi += w_step[t_i]    
                        bm = abs(zc) ** 2    
                    else:    
                        bm = 0.0    
                        for i in range(tail):    
                            bm += abs(z[i, (tw >> (2 * (tail - 1 - i))) & 3]) ** 2    
                    ns = int(ends[w])    
                    ns = int(ends[w])    
                    for m, key in survivors[s]:    
                        new[ns].append((m + bm, key | (w << (nblocks * L))))    
            for s in range(NSTATES):    
                if len(new[s]) > P:    
                    new[s].sort(key=lambda c: -c[0])    
                    new[s] = new[s][:P]    
            survivors = new    
    
        # замыкание: кандидат валиден, если origin == конечное состояние    
        closed = []    
        for s in range(NSTATES):    
            for m, key in survivors[s]:    
                if (key >> N_DATA) == s:    
                    closed.append((m, key))    
        closed.sort(key=lambda c: -c[0])    
    
        # дедупликация по входным битам, топ-H уникальных кодовых слов    
        seen = set()    
        out = []    
        for m, key in closed:    
            word = key & ((1 << N_DATA) - 1)    
            if word in seen:    
                continue    
            seen.add(word)    
            out.append((m, key))    
            if len(out) == H:    
                break    
        return out    

    def _derotate(self, data_z, frame_start, df=0.0):    
        """Привести фазы z к опоре sample 0: z' = z * exp(-j*w*n0).    
        Метрика m посчитана на окне, начинающемся с сэмпла m*hop;    
        символ t кадра = метрика frame_start + 4*(N_SYNC + t).    
        df — смещение частоты сигнала (fpk из референса): тоны    
        фактически на f_k + df, дераотация по реальной частоте."""    
        idx = frame_start + 4 * (N_SYNC + np.arange(N_DATA))   # (46,)    
        n0 = idx * self.hop                                     # (46,)    
        ph = np.exp(-2j * np.pi *    
                   np.outer(n0, np.array(self.freqs) + df) / self.fs)    
        return data_z * ph    

    def _est_df(self, sync_z, frame_start):  
        """Смещение частоты по фазам sync-символов (аналог fpk из  
        sync-shifted спектра в jtty_decode.f90).  
        Дераотируем z ожидаемого тона к опоре sample 0 — остаточная фаза  
        растёт как 2*pi*df*n0; df = наклон фазы по времени."""  
        n0 = (frame_start + 4 * np.arange(N_SYNC)) * self.hop   # (13,)  
        t = np.array(SYNC)  
        f = np.array(self.freqs)[t]                              # (13,)  
        z = sync_z[np.arange(N_SYNC), t]                         # ожид. тоны  
        ph = np.angle(z * np.exp(-2j * np.pi * n0 * f / self.fs))  
        ph = np.unwrap(ph)  
        # линейная регрессия ph ~ n0 -> df (взвешенная по |z|)  
        w = np.abs(z)  
        n0c = n0 - (w * n0).sum() / w.sum()  
        phc = ph - (w * ph).sum() / w.sum()  
        slope = (w * n0c * phc).sum() / ((w * n0c ** 2).sum() + 1e-12)  
        return float(slope * self.fs / (2 * np.pi))              # Гц  

    def _list_bits(self, key):  
        """Распаковать packed-ключ в 46 бит для _crc12/_unpack_text5.  
        Ветка w блока b занимает биты b*L..b*L+L-1, внутри ветки MSB-first:  
        бит в момент i = (w >> (L-1-i)) & 1."""  
        L = self._list_coh  
        nblocks = N_DATA // L  
        tail = N_DATA % L  
        bits = np.zeros(N_DATA, dtype=np.int8)  
        for b in range(nblocks):  
            w = (key >> (b * L)) & ((1 << L) - 1)  
            for i in range(L):  
                bits[b * L + i] = (w >> (L - 1 - i)) & 1  
        if tail:  
            w = (key >> (nblocks * L)) & ((1 << tail) - 1)  
            for i in range(tail):  
                bits[nblocks * L + i] = (w >> (tail - 1 - i)) & 1  
        return bits  

    # -- поток декодирования ---------------------------------------------------    
    def _decode_loop(self):  
        """Забирает кадры из _frame_q, гоняет WAVA+CRC, текст -> _out."""  
        while not self._stop.is_set():  
            try:  
                data_e, snr_db, sync_score, frame_start, df = \
                    self._frame_q.get(timeout=0.2)    
            except queue.Empty:  
                continue  
            try:  
                text = ''  
                if self._decoder == 'list':      
                    cands_l = self._list_wava(data_e, df)    
                    list_cands = [(m, self._list_bits(k))    
                                  for m, k in cands_l]    
                    # отладка: эталон wava + сравнение метрик декодеров    
                    wava_cands = self._wava(data_e)    
                    ref = next((b for _, b in wava_cands    
                                if self._crc12(b)), None)    
                    det = {'ncand': len(list_cands)}    
                    if ref is not None:    
                        det['match'] = any(np.array_equal(b, ref)    
                                           for _, b in list_cands)    
                    if cands_l:    
                        det['m_list'] = round(cands_l[0][0], 1)    
                        det['gap'] = round(    
                            cands_l[0][0] - cands_l[1][0], 1) \
                            if len(cands_l) > 1 else None    
                    if wava_cands:    
                        det['m_wava'] = round(wava_cands[0][0], 1)    
                        det['gap_wava'] = round(    
                            wava_cands[0][0] - wava_cands[1][0], 1) \
                            if len(wava_cands) > 1 else None    
                    logger.emit("JTTY_LIST_DEBUG", **det)    
                    cands = list_cands    
                else:    
                    cands = self._wava(data_e)    
                for _, bits in cands:  
                    if self._crc12(bits):  
                        text = self._unpack_text5(bits)  
                        break  
                if not text:  
                    # CRC не сошёлся — откатываем пометку до старта кадра,  
                    # чтобы соседняя позиция sync могла повторить попытку  
                    self._last_frame_end = frame_start + 1  
                    logger.emit("JTTY_CRC_FAIL", sync=sync_score,  
                                snr=snr_db)  
                    continue  
                logger.emit("JTTY_DECODE", text=text, sync=sync_score,  
                            snr=snr_db, decoder=self._decoder)  
                self._out.append(text)  
            except Exception as e:  
                logger.emit("DECODER_ERROR", mode='JTTY', details=repr(e))  

    # -- CRC-12 ---------------------------------------------------------------  
    @staticmethod  
    def _crc12(bits):  
        """CRC-12 poly 0x80F по первым 34 битам, сравнение с последними 12."""  
        if int(bits[32]) != 0:          # JTTY_RESERVED_BIT (бит 33) должен быть 0  
            return False  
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
        if not any(int(b) for b in bits[:32]):   # нулевое слово — sentinel  
            return ''  
        if int(bits[30]) != 1 or int(bits[31]) != 1:   # биты 31-32 != '11'  
            return ''                            # не TEXT5-атом  
        n30 = 0  
        for i in range(30):  
            n30 = (n30 << 1) | int(bits[i])  
        chars = []  
        for j in range(TEXT5_LEN):               # первый символ = старшие 6 бит  
            idx = (n30 >> (6 * (TEXT5_LEN - 1 - j))) & 0x3F  
            chars.append(JTTY_ALPHABET[idx])  
        return ''.join(chars).rstrip()  
  
    # -- основной вход ---------------------------------------------------------  
    def process(self, block):  
        block = np.asarray(block, dtype=np.float32)  
        self._push_metrics(block)  
        # контроль: раз в ~2 с — энергии 4 тонов и argmax последней метрики  
        if self._sym_idx % 256 < 4 and self._sym_q:  
            e = np.abs(self._sym_q[-1])  
            logger.emit("JTTY_METRIC",  
                        e0=f"{e[0]:.3f}", e1=f"{e[1]:.3f}",  
                        e2=f"{e[2]:.3f}", e3=f"{e[3]:.3f}",  
                        tone=int(np.argmax(e)))  
        frame = self._find_sync()     
        if frame is None:    
            return self._pop_out()     # слить готовый текст из worker'а  
  
        data_z = np.array(frame[N_SYNC:])               # (46,4) комплексные    
        data_e = np.abs(data_z) ** 2                    # энергии для SNR/argmax    
        # смещение частоты по фазам sync (fpk из референса) —    
        # нужно когерентной метрике: без учёта df фаза убегает на df*Т    
        df = self._est_df(np.array(frame[:N_SYNC]), self._frame_start) \
            if self._coh_metric else 0.0    
        # SNR: пиковая тон-энергия vs медиана (как pt/pn в референсе)  
        pk = data_e.max(axis=1)  
        self.snr_db = float(10 * np.log10(  
            pk.mean() / (np.median(data_e) + 1e-12) + 1e-12))  
        # контроль: argmax-тоны всех 46 data-символов до WAVA  
        logger.emit("JTTY_FRAME", snr=self.snr_db, df=round(df, 2),    
                    tones=''.join(str(int(t)) for t in data_e.argmax(axis=1)))    
  
        # SNR-гейт: не гонять WAVA на заведомом мусоре.  
        if self.snr_db < getattr(config, 'JTTY_SNR_GATE_DB', 3.0):  
            self._last_frame_end = self._frame_start + 4 * N_SYM  
            return self._pop_out()  
  
        # накопление: если кадр с такой же позицией (mod период 4*N_SYM)  
        # уже был — усредняем метрики, SNR растёт ~на 3 дБ на кадр  
        period = 4 * N_SYM  
        max_k = getattr(config, 'JTTY_ACCUM_MAX_K', 3)  
        tol = getattr(config, 'JTTY_ACCUM_TOL', 8)  
        for k in range(1, max_k + 1):  
            target = self._frame_start - k * period  
            for h_start, h_z in self._frame_hist:  
                if abs(h_start - target) <= tol:  
                    match = float(np.mean(  
                        data_e.argmax(axis=1) == np.abs(h_z).argmax(axis=1)))  
                    if match < 0.8:  
                        continue  
                    # когерентное усреднение комплексных корреляций —  
                    # фазы сигнала складываются, шум усредняется к нулю  
                    data_z = (data_z + h_z) / 2.0  
                    logger.emit("JTTY_ACCUM", k=k, match=f"{match:.2f}",  
                                delta=self._frame_start - h_start)  
                    break  
            else:  
                continue  
            break  
        self._frame_hist.append((self._frame_start, data_z))  
  
        # кадр -> worker; при переполнении очереди кадр отбрасывается,  
        # а не копит отставание от реального времени  
        try:  
            self._frame_q.put_nowait(    
                (data_z, self.snr_db, self.sync_score, self._frame_start, df))    
            # помечаем весь кадр СРАЗУ — иначе sync на соседних позициях  
            # (3-4 хита на кадр) поставит дубли в очередь до того, как  
            # worker успеет декодировать и пометить _last_frame_end  
            self._last_frame_end = self._frame_start + 4 * N_SYM  
        except queue.Full:  
            logger.emit("JTTY_QUEUE_FULL", sync=self.sync_score)  
        return self._pop_out()  
  
    def _pop_out(self):  
        """Готовый текст из worker'а (может быть '')."""  
        return self._out.popleft() if self._out else ''  
  
    def close(self):  
        """Остановить worker-поток (вызывать при выходе из приложения)."""  
        self._stop.set()  
        self._worker.join(timeout=1.0)  