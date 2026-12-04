# decoders/jtty_decoder.py — JTTY-декодер (4-FSK, 59 символов, TBCC K=10).  
# Порт WSJT-X refs/jtty: jtty_decode.f90 + jtty_spec.f90 + tbcc.f90.  
# Сигнал (RP2040_audio_dsp jtty_tx.h): f0=953.125 Гц, 4 тона с шагом 31.25 Гц,  
# символ 32 мс, кадр = 13 sync + 46 data, payload 34 бита + CRC-12.  
# Тракт: x -> метрики 4 тонов (Гёрцель, окно 1 символ, hop nsps/4)    
#        -> sync-поиск (score>6, ssnr>smin) -> 46 data-символов    
#        -> WAVA или list-WAVA (JTTY_DECODER) -> CRC12 -> TEXT5.    
import numpy as np  
from collections import deque  
import queue, threading, time  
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
_PLAN1_END, _PLAN1_TONES = _build_plan(1)   # ранг 1 лестницы    
    
# лестница рангов как в референсе: L=1 -> L=2 -> L=4 -> half-symbol    
COHERENT_LENGTHS = (1, 2, 4)    
CIRCULAR_PASSES = 2                          # wrap-проходы list_wava    
  
class JttyDecoder:  
    """Потоковый JTTY-декодер. process(block) -> str (может быть '')."""  
  
    def __init__(self, f0_hz=953.125, input_rate=config.FS,    
                 probe_only=False):    
        self.fs = input_rate    
        self.f0 = f0_hz    
        self._probe_only = bool(probe_only)    
        self._probe_last_end = -1   # антидубль sync в probe-режиме    
        self.freqs = [f0_hz + k * TONE_STEP for k in range(4)]  
        self.nsps = int(round(self.fs * SYM_LEN))     # 512 @ 16 кГц  
        self.hop = self.nsps // 4                     # 128 — шаг метрик  
  
        # окно Гёрцеля: комплексные тоны для 4 частот.    
        # JTTY_WINDOW: 'rect' — ортогональные тоны (нуль на соседнем тоне,    
        # но провал -3.9 дБ при расстройке ±15.6 Гц и нуль при ±31.25);    
        # 'hann' — главный лепесток вдвое шире: соседний тон пролезает    
        # на -6 дБ, зато нет нулей между бинами — sync живёт при ±25 Гц    
        n = np.arange(self.nsps)    
        win = getattr(config, 'JTTY_WINDOW', 'hann')    
        w = (np.hanning(self.nsps) if win == 'hann'    
             else np.ones(self.nsps))    
        self._tw = np.exp(-2j * np.pi *    
                          np.outer(self.freqs, n) / self.fs) * w  # (4, nsps)    
  
        # поток: сырой буфер + очередь символьных метрик    
        self._xbuf = np.zeros(0, dtype=np.float32)    
        self._sym_q = deque(maxlen=6 * N_SYM * 4)     # ~6 кадров метрик:      
                                                      # запас под retry —      
                                                      # позиция должна      
                                                      # пережить ложный кадр      
                                                      # + время декода      
        self._sym_idx = 0                              # счётчик метрик    
  
        # кольцевой буфер сырых сэмплов для пересчёта метрик      
        # при частотной расстройке (offset-компенсация по sync).      
        # Размер: 3 кадра + запас на hop-сдвиг sync-позиции —      
        # retry после CRC-фейла должен достать сэмплы позиции,      
        # накрытой окном ложного кадра (ложный кадр + настоящий      
        # рядом = до 2 кадров назад от текущего фронта)      
        self._raw = np.zeros(3 * N_SYM * self.nsps + 2 * config.BLOCK,        
                             dtype=np.float32)        
        # диагностика offset-компенсации: пара (nominal, shifted) метрик    
        # сохраняется только при JTTY_OFFSET_DEBUG=True в config    
        self._offset_debug = None    
        self._offset_debug_on = getattr(config, 'JTTY_OFFSET_DEBUG', False)    
        self._sample_idx = 0    # абсолютный индекс следующего сэмпла    
        self._raw_begin = 0     # абсолютный индекс _raw[0]    
        self._last_frame_end = -1                      # антидубль кадров    
        self._frame_start = -1                         # старт текущего кадра    
        self._tried = set()                            # позиции, уже ушедшие        
                                                     # на декод (антидубль        
                                                     # без блокировки соседей)        
        self._cand_logged = set()                      # позиции JTTY_SYNC_CAND,      
                                                     # уже залогированные —      
                                                     # кандидат живёт в окне      
                                                     # ~2 с и переоценивается      
                                                     # каждый блок; без дедупа      
                                                     # лог раздувается в 10-20x    
        self._retry_pos = None                         # абс. позиция второго          
                                                     # sync-кандидата: при        
                                                     # CRC-фейле пробуем её        
                                                     # до общего поиска        
        # замер стоимости process() на блок — диагностика перегрузки        
        # worker'а (JTTY_DEC_DROP при qsize 64). Эмит раз в ~5 с:        
        # avg — фоновая стоимость, max — всплески на кадрах        
        self._proc_ms_sum = 0.0          
        self._proc_ms_n = 0          
        self._proc_ms_max = 0.0          
        self._proc_ms_t0 = time.monotonic()          
        # раздельные таймеры этапов process(): где уходят 340-500 мс    
        # на блок во время шторма — sync-скан, offset-оценки или метрики    
        self._ms_metrics = 0.0      # _push_metrics (Гёрцель на блок)      
        self._ms_sync = 0.0         # _find_sync (скан окна ~1400 поз.)      
        self._ms_offset = 0.0       # _est_offset + _refine_start      
        self._offset_calls = 0      # сколько раз дошли до offset-этапа      
        self._frame_q_full = 0      # сколько раз _frame_q была полна      
        # инкрементальный sync-поиск: курсор в абсолютных индексах      
        # метрик — позиции < _sync_next уже оценены и не пересчитываются.      
        # Убирает положительную обратную связь шторма: раньше каждый      
        # блок пересчитывал всё окно (~1400 поз. x 13 символов),      
        # и чем больше backlog — тем дороже следующий блок      
        self._sync_next = 0      
        self._sync_scan_new = 0     # позиций оценено за интервал      
        self._sync_scan_skip = 0    # позиций пропущено курсором      

        # состояние для отладки    
        self.sync_score = 0    
        self.sync_snr = -99.0    
        self.snr_db = 0.0    
        self.last_snr = None      # SNR последнего декодированного кадра    
                                  # (для отображения в lane; None —    
                                  # декодов ещё не было)    
  
        # WAVA в отдельном потоке: ~115 мс на кадр не должны  
        # блокировать DSP-поток (подвисания водопада)  
        self._frame_q = queue.Queue(maxsize=4)   # захваченные кадры    
        self._out = deque()                      # готовый текст -> process():    
                                                 # без maxlen — потерянный    
                                                 # None (CRC-фейл) не даст    
                                                 # откатить watermark    
        # история метрик кадров для накопления (этап 3):    
        # (frame_start, data_z, applied_offset, offset_valid) —    
        # маяк повторяет посылку каждые ~236 метрик; offset-поля нужны,    
        # чтобы не усреднять метрики, посчитанные на разных частотных сетках    
        self._frame_hist = deque(maxlen=16)    
        # планы суперпереходов для всех рангов лестницы    
        self._plans = {1: (_PLAN1_END, _PLAN1_TONES),    
                       2: (_PLAN2_END, _PLAN2_TONES),    
                       4: (_PLAN4_END, _PLAN4_TONES)}    
        self._tail_plans = {}                 # tail -> (end, tones)    
        for L in COHERENT_LENGTHS:    
            tail = N_DATA % L    
            if tail and tail not in self._tail_plans:    
                self._tail_plans[tail] = (    
                    (_PLAN2_END, _PLAN2_TONES) if tail == 2    
                    else (_PLAN1_END, _PLAN1_TONES) if tail == 1    
                    else _build_plan(tail))    
        self._list_width = getattr(config, 'JTTY_LIST_WIDTH', 4)    
        self._list_hyp = getattr(config, 'JTTY_LIST_HYPOTHESES', 4)    
        self._list_coh = getattr(config, 'JTTY_LIST_COHERENT', 4)  # legacy    
        self._decoder = getattr(config, 'JTTY_DECODER', 'wava')  
        # когерентная метрика: дераотация z к общей фазовой опоре (sample 0)  
        self._coh_metric = getattr(config, 'JTTY_COHERENT_METRIC', False)  
  
        self._stop = threading.Event()    
        if not self._probe_only:    
            self._worker = threading.Thread(target=self._decode_loop,    
                                            daemon=True)    
            self._worker.start()    
        else:    
            self._worker = None    
  
    # -- символьные метрики ---------------------------------------------------  
    def _push_metrics(self, block):    
        """Гёрцель по 4 тонам на окне nsps с шагом hop -> очередь метрик.    
        Параллельно пишет сэмплы в _raw (кольцевой, абсолютная нумерация)."""    
        # запись в кольцевой буфер с учётом wrap-around.        
        # ВАЖНО: обрезка только для _raw — в _xbuf идёт ПОЛНЫЙ блок,        
        # иначе метрики теряют начало блока, а _sym_idx*hop        
        # рассинхронизируется с абсолютной шкалой _raw.        
        n = len(block)          
        size = len(self._raw)          
        raw_blk = block          
        if n > size:          
            # блок больше буфера — в кольце сохраняем только хвост,          
            # но _sample_idx инкрементируем на ПОЛНУЮ длину:          
            # абсолютная нумерация соответствует реальному потоку          
            skipped = n - size          
            raw_blk = block[skipped:]          
            self._sample_idx += skipped          
            n = size          
        pos = self._sample_idx % size          
        first = min(n, size - pos)          
        self._raw[pos:pos + first] = raw_blk[:first]          
        if first < n:          
            self._raw[:n - first] = raw_blk[first:]          
        self._sample_idx += n          
        self._raw_begin = max(0, self._sample_idx - size)          
    
        self._xbuf = np.concatenate([self._xbuf, block])   # полный блок      
        while len(self._xbuf) >= self.nsps:    
            seg = self._xbuf[:self.nsps]    
            z = self._tw @ seg                         # (4,) комплексные    
            self._sym_q.append(z)                      # корреляции Гёрцеля    
            self._sym_idx += 1    
            self._xbuf = self._xbuf[self.hop:]    
  
    def _raw_copy(self, start, count):    
        """Копия count сэмплов из _raw начиная с абсолютного индекса start.    
        None — если диапазон недоступен (перезаписан или ещё не поступил)."""    
        if start < self._raw_begin or start + count > self._sample_idx:    
            return None    
        size = len(self._raw)    
        pos = start % size    
        first = min(count, size - pos)    
        out = np.empty(count, dtype=np.float32)    
        out[:first] = self._raw[pos:pos + first]    
        if first < count:    
            out[first:] = self._raw[:count - first]    
        return out    
  
    # -- sync-поиск -----------------------------------------------------------  
    def _find_sync(self):  
        """Ищем кадр: позиция метрики i — старт, если >=SYNC_MIN из 13 sync  
        совпадают по argmax тона. Метрики идут с шагом hop=nsps/4,  
        поэтому символ j кадра = метрика i + 4*j."""  
        q = self._sym_q    
        # кадр = 59 символов по 4 hop: последний символ начинается    
        # на 4*(N_SYM-1) — достаточно 4*(N_SYM-1)+1 метрик, не 4*N_SYM    
        need = 4 * (N_SYM - 1) + 1    
        if len(q) < need:    
            return None    
        base = self._sym_idx - len(q)               # абсолютный индекс q[0]    
        # ограничение поиска диапазоном, доступным в _raw: кадр,    
        # чьи сэмплы уже перезаписаны, всё равно не получит коррекцию —    
        # не тратим на него sync-поиск и не ставим ложный RAW_MISS    
        raw_hi = self._raw_begin // self.hop        # метрика, чьё окно    
                                                  # ещё в пределах _raw    
        # lookahead: позицию i оцениваем, только когда в очереди уже есть    
        # i+1..i+LOOK — иначе захватим ранний склон sync-пика    
        LOOK = 8                                     # 2 символа    
        # retry: после CRC-фейла watermark откатан — сначала пробуем        
        # запасную позицию, сохранённую при захвате кадра        
        if self._retry_pos is not None:          
            rp = self._retry_pos          
            i = rp - base          
            if (0 <= i <= len(q) - need - LOOK          
                    and rp >= raw_hi          
                    and rp >= self._last_frame_end        
                    and rp not in self._tried):        
                self._retry_pos = None      # позиция взята — снимаем        
                score = 0        
                pt = 0.0        
                pa = 0.0        
                for j in range(N_SYNC):        
                    e = np.abs(q[i + 4 * j]) ** 2        
                    if np.argmax(e) == SYNC[j]:        
                        score += 1        
                    pt += e[SYNC[j]]        
                    pa += e.sum()        
                pn = (pa - pt) / 3.0        
                ssnr = 10 * np.log10(pt / pn) if pn > 0 else -99.0        
                self._tried.add(rp)        
                self._frame_start = rp        
                self.sync_score = score        
                self.sync_snr = float(ssnr)        
                logger.emit("JTTY_SYNC_RETRY", pos=rp, score=score,        
                            ssnr=f"{ssnr:.1f}")        
                return [q[i + 4 * j] for j in range(N_SYM)]        
            elif rp < base:          
                # позиция ушла за левый край окна метрик —          
                # вернуться не сможет, уничтожаем.          
                # Иначе НЕ трогаем: временная блокировка          
                # (watermark/_tried) снимется откатом,          
                # позиция будет взята следующим вызовом.          
                self._retry_pos = None          
      
        best = None          
        best2 = None                                 # запасной кандидат        
        best_sc = 0                                  # лучший score для дампа        
        cand = []                                    # позиции score>=4        
        # старт кадра — любая позиция, где помещается кадр;      
        # позиции внутри уже декодированного кадра пропускаем      
        smin = getattr(config, 'JTTY_SMIN_DB', 4.6)        
        nmin = getattr(config, 'JTTY_SYNC_MIN_HARD', 6)        
        # инкрементальный скан: оцениваем только позиции >= _sync_next.      
        # Позиции, отсечённые по raw_hi/_last_frame_end/_tried, курсор      
        # тоже проходит — они и так были бы пропущены на каждом блоке.      
        # Стоимость падает с O(окно) на блок до O(новые метрики).      
        hi = len(q) - need + 1 - LOOK                # exclusive, в индексах q      
        lo = max(0, raw_hi - base,      
                 self._last_frame_end - base,      
                 self._sync_next - base)      
        self._sync_scan_new += max(0, hi - lo)        
        self._sync_scan_skip += max(0, lo - max(0, raw_hi - base,        
                                                self._last_frame_end - base))        
        # чистка множеств по левому краю окна: позиции < base        
        # физически не вернутся (метрики вытеснены из _sym_q).        
        # Без этого на шуме (нет декодов — чистка в _pop_out        
        # не срабатывает) множества растут бесконечно.        
        if self._tried:        
            self._tried = {t for t in self._tried if t >= base}        
        if self._cand_logged:        
            self._cand_logged = {p for p in self._cand_logged if p >= base}        
        for i in range(lo, hi):              
            if base + i in self._tried:      
                continue                             # позиция уже на декоде      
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
            if score >= 4:                       # маргинальный кандидат    
                cand.append(i)                   # для offgrid-fallback    
            pn = (pa - pt) / 3.0                     # шум на тон    
            ssnr = 10 * np.log10(pt / pn) if pn > 0 else -99.0    
            # диагностика: все кандидаты выше score-порога, включая      
            # отсеянных по ssnr — для калибровки гейта peak_ratio.      
            # Дедуп по pos: кандидат переоценивается каждый блок,      
            # пока живёт в окне метрик — логируем один раз      
            if score > nmin and (base + i) not in self._cand_logged:      
                self._cand_logged.add(base + i)      
                logger.emit("JTTY_SYNC_CAND", pos=base + i,      
                            score=score, ssnr=f"{ssnr:.1f}",      
                            ssnr_ok=bool(ssnr > smin))      
            # референс: nsync > 6 .and. snr > smin    
            if score > nmin and ssnr > smin:      
                if best is None or pt > best[2]:     # лучший по когерентной мощности    
                    best2 = best                     # прежний лучший -> запасной    
                    best = (i, score, pt, ssnr)    
                elif best2 is None or pt > best2[2]:      
                    best2 = (i, score, pt, ssnr)      
        if best is None:          
            # кандидата нет — весь диапазон оценён и мёртв:        
            # курсор за него, повторно не сканируем        
            self._sync_next = max(self._sync_next, base + hi)        
            # fallback: sync не найден на номинальной сетке — возможно,      
            # тон в провале между бинами Гёрцеля (расстройка ±15..45 Гц).      
            # Пересчёт sync-энергии из _raw на сдвинутых сетках df      
            # только для позиций с score>=4 (маргинальные кандидаты).      
            best = self._find_sync_offgrid(q, base, cand, nmin, smin)      
            if best is None:    
                # раз в ~2 с логируем лучший score    
                if self._sym_idx % 256 < 4:    
                    logger.emit("JTTY_SYNC_MAX", score=best_sc)    
                return None    
        i, score, pt, ssnr = best          
        # курсор только за выбранным кандидатом: позиции ПОСЛЕ него        
        # (следующие настоящие кадры в том же диапазоне) остаются        
        # неоценёнными и будут найдены следующими вызовами.        
        # Позиции ДО best мертвы (оценены, не выбраны) — их тоже        
        # проходим: курсор = best+1, а не lo.        
        self._sync_next = max(self._sync_next, base + i + 1)        
        # запасной кандидат — на случай CRC-фейла основного:        
        # _pop_out откатит watermark, и следующий _find_sync      
        # возьмёт эту позицию через retry-ветку выше      
        self._retry_pos = (base + best2[0]) if best2 is not None else None      
        if best2 is not None:      
            logger.emit("JTTY_SYNC_ALT", pos=base + best2[0],      
                        score=best2[1], pt=f"{best2[2]:.1f}")      
        # позиция уходит на декод — в _tried, а watermark НЕ двигаем:      
        # при CRC-фейле соседние позиции (настоящий sync в ±1-2 hop)      
        # останутся доступны для повторной попытки      
        self._tried.add(base + i)      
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

    # сетки расстройки для fallback sync-поиска: четверть шага тона    
    _OFFGRID_DF = (-23.4, -7.8, 7.8, 23.4)    
    
    def _find_sync_offgrid(self, q, base, cand, nmin, smin):      
        """Fallback sync-поиск на сдвинутых частотных сетках.      
        Для каждой позиции-кандидата (score>=4 на номинальной сетке)      
        считает sync-энергию из _raw на сетках freqs+df.      
        Возвращает (i, score, pt, ssnr) как основной цикл или None."""      
        n = np.arange(self.nsps)      
        t = np.array(SYNC)      
        best = None      
        for i in cand:      
            start = (base + i) * self.hop    
            raw = self._raw_copy(start, N_SYNC * self.nsps)    
            if raw is None:    
                continue    
            segs = raw[:N_SYNC * self.nsps].reshape(N_SYNC, self.nsps)    
            for df in self._OFFGRID_DF:    
                tw = np.exp(-2j * np.pi *    
                            (np.array(self.freqs)[t] + df)[:, None]    
                            * n[None, :] / self.fs)      # (13, nsps)    
                # score: argmax по 4 тонам на сетке freqs+df      
                tw4 = np.exp(-2j * np.pi *    
                             (np.array(self.freqs) + df)[:, None]    
                             * n[None, :] / self.fs)     # (4, nsps)    
                z4 = segs @ tw4.conj().T                 # (13,4)    
                e = np.abs(z4) ** 2    
                score = int(np.sum(np.argmax(e, axis=1) == t))    
                pt = float(e[np.arange(N_SYNC), t].sum())    
                pa = float(e.sum())    
                pn = (pa - pt) / 3.0    
                ssnr = 10 * np.log10(pt / pn) if pn > 0 else -99.0    
                if score > nmin and ssnr > smin:    
                    if best is None or pt > best[2]:    
                        best = (i, score, pt, ssnr)    
        return best    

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
    def _list_wava(self, sym_z, df=0.0, L=None):    
        """List-WAVA по суперпереходам (векторизованная версия).    
        L — coherent_block_length ранга (1/2/4); None — legacy JTTY_LIST_COHERENT.    
        Два circular-прохода: после первого прогона identity сбрасывается    
        (origin=state, биты=0), метрики сохраняются — как reset_frame_identity    
        в референсе."""    
        if L is None:    
            L = self._list_coh    
        plan_end, plan_tones = self._plans[L]    
        tail = N_DATA % L    
        tail_end, tail_tones = self._tail_plans.get(tail, (None, None))    
        P = self._list_width    
        H = self._list_hyp    
        nbr = 1 << L  
        nblocks = N_DATA // L                      # 11 при L=4  
        tail = N_DATA - nblocks * L                # 2 при L=4  
        # фаза, набегающая за символ на каждом тоне (CPFSK-память)  
        w_step = 2 * np.pi * (np.array(self.freqs) + df) * self.nsps / self.fs  
  
        # survivors как массивы: metric (512,P), key (512,P) int64.  
        # Пустые слоты: metric=-inf, key=-1 (проигрывают отбор и дедуп).  
        metric = np.full((NSTATES, P), -np.inf)  
        key = np.full((NSTATES, P), -1, dtype=np.int64)  
        metric[:, 0] = 0.0  
        key[:, 0] = np.arange(NSTATES, dtype=np.int64) << N_DATA  
  
        def block_metrics(z, tones, Ll):  
            """Метрики всех ветвей блока: (512, 2^Ll).  
            z: (Ll,4) комплексные корреляции; tones: (512,2^Ll) packed-слова."""  
            nb = 1 << Ll  
            # тон ветки в момент i: T_i[s,w] = (tw >> 2*(Ll-1-i)) & 3  
            T = [(tones >> (2 * (Ll - 1 - i))) & 3 for i in range(Ll)]  
            if self._coh_metric:  
                # когерентная метрика с фазовой памятью CPFSK:  
                # phi_i = сумма w_step по тонам ветки до момента i  
                zc = np.zeros((NSTATES, nb), dtype=np.complex128)  
                phi = np.zeros((NSTATES, nb))  
                for i in range(Ll):  
                    zc += z[i][T[i]] * np.exp(-1j * phi)  
                    phi += w_step[T[i]]  
                return np.abs(zc) ** 2  
            # некогерентная: сумма энергий по тонам ветки  
            bm = np.zeros((NSTATES, nb))  
            for i in range(Ll):  
                bm += np.abs(z[i][T[i]]) ** 2  
            return bm  
  
        def run_block(z, end, tones, Ll, b, metric, key):  
            """Один суперблок: расширение путей -> отбор топ-P с дедупом.  
            b — номер блока (ветка w пишется в биты b*L ключа)."""  
            nb = 1 << Ll  
            bm = block_metrics(z, tones, Ll)              # (512,nb)  
            # кандидаты: (s,w,p) -> ns=end[s,w], m=metric[s,p]+bm[s,w],  
            # key=key[s,p] | (w << b*L)  
            m_new = metric[:, None, :] + bm[:, :, None]   # (512,nb,P)  
            ns = np.broadcast_to(end[:, :, None],  
                                 (NSTATES, nb, P)).ravel()  
            mf = m_new.ravel()  
            # смещение в ключе — по ОСНОВНОЙ длине блока L, а не Ll:    
            # хвостовой блок (b=nblocks, Ll=tail) пишется в биты nblocks*L    
            kf = (np.broadcast_to(key[:, None, :], (NSTATES, nb, P))    
                  | (np.arange(nb, dtype=np.int64)[None, :, None]    
                     << (b * L))).ravel()    
            # сортировка по (ns, key, -m): группы по целевому состоянию,    
            # внутри группы одинаковые ключи идут подряд, первым —    
            # кандидат с максимальной метрикой (дедуп оставляет лучший)    
            order = np.lexsort((-mf, kf, ns))    
            ns_s, mf_s, kf_s = ns[order], mf[order], kf[order]    
            # первый элемент каждой группы (ns, key) — лучший по метрике    
            keep = np.r_[True,    
                         (ns_s[1:] != ns_s[:-1]) | (kf_s[1:] != kf_s[:-1])]    
            ns_u, mf_u, kf_u = ns_s[keep], mf_s[keep], kf_s[keep]    
            # топ-P на состояние: кандидаты уже отсортированы по (ns, -m    
            # внутри ключа) — но между разными ключами порядок по m не    
            # гарантирован, поэтому берём первые P вхождений каждого ns    
            # после сортировки по -m внутри группы ns    
            order2 = np.lexsort((-mf_u, ns_u))    
            ns2, mf2, kf2 = ns_u[order2], mf_u[order2], kf_u[order2]    
            # порядковый номер внутри группы ns    
            first = np.r_[True, ns2[1:] != ns2[:-1]]    
            rank = np.arange(len(ns2)) - np.maximum.accumulate(    
                np.where(first, np.arange(len(ns2)), 0))    
            take = rank < P    
            new_m = np.full((NSTATES, P), -np.inf)    
            new_k = np.full((NSTATES, P), -1, dtype=np.int64)    
            new_m[ns2[take], rank[take]] = mf2[take]    
            new_k[ns2[take], rank[take]] = kf2[take]    
            return new_m, new_k    
  
        # circular-проходы: после первого прогона сбрасываем identity    
        # (origin=state, data-биты=0), метрики survivors сохраняем —    
        # второй прогон даёт путям замкнуться на своё истинное s0    
        for _wrap in range(CIRCULAR_PASSES):    
            if _wrap:    
                # reset_frame_identity: ключ = origin только, биты чистые    
                valid = np.isfinite(metric)    
                key = np.where(valid,    
                               (np.arange(NSTATES, dtype=np.int64)[:, None]    
                                << N_DATA), -1)    
            for b in range(nblocks):    
                metric, key = run_block(    
                    sym_z[b * L:(b + 1) * L],    
                    plan_end, plan_tones, L, b, metric, key)    
            if tail:    
                metric, key = run_block(    
                    sym_z[nblocks * L:],    
                    tail_end, tail_tones, tail, nblocks, metric, key)    
  
        # замыкание: кандидат валиден, если origin == конечное состояние  
        closed = []  
        for s in range(NSTATES):  
            for p in range(P):  
                if np.isfinite(metric[s, p]) and \
                        (key[s, p] >> N_DATA) == s:  
                    closed.append((float(metric[s, p]), int(key[s, p])))  
        closed.sort(key=lambda c: -c[0])  
  
        # дедупликация по входным битам, топ-H уникальных кодовых слов  
        seen = set()  
        out = []  
        for m, k in closed:  
            word = k & ((1 << N_DATA) - 1)  
            if word in seen:  
                continue  
            seen.add(word)  
            out.append((m, k))  
            if len(out) == H:  
                break  
        return out  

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

    def _est_offset(self, frame_raw):    
        """Постоянная расстройка по известному sync-шаблону CPFSK.    
        Для каждой гипотезы delta: S(delta) = сумма |Z_j(f_SYNC[j]+delta)|^2    
        по 13 sync-символам. Фаза между символами не используется —    
        оценка устойчива к CPFSK-памяти, в отличие от _est_df.    
        Двухэтапный поиск: грубая сетка 2.5 Гц -> параболическая      
        интерполяция по трём точкам вокруг пика.      
        Возвращает (offset, ok, boundary, peak_ratio):      
        ok=False — оценка ненадёжна (пик < 1.5× медианы вне ±5 Гц        
        или максимум на краю диапазона), boundary — максимум      
        на крайней точке сетки (оценка за пределами поиска)."""      
        n = np.arange(self.nsps)      
        t = np.array(SYNC)      
        # окна sync-символов: символ j начинается с j*nsps      
        segs = [frame_raw[j * self.nsps:(j + 1) * self.nsps]      
                for j in range(N_SYNC)]      
        # нормировка на энергию кадра — защита от масштаба сигнала.        
        # NaN/Inf в сэмплах (клипы, сбой источника) делают score мусором —        
        # отклоняем кадр до поиска, иначе ложная коррекция хуже её отсутствия        
        energy = float(sum(np.sum(s * s) for s in segs))        
        if not np.isfinite(energy) or energy < 1e-12:        
            return 0.0, False, False, 0.0        
    
        def score(delta):      
            tw = np.exp(-2j * np.pi *    
                        (np.array(self.freqs)[t] + delta)[:, None]    
                        * n[None, :] / self.fs)        # (13, nsps)    
            s = 0.0      
            for j in range(N_SYNC):      
                s += abs(tw[j] @ segs[j]) ** 2      
            return s / energy      
  
        # этап 1: грубая сетка ±2*TONE_STEP с шагом 2.5 Гц —    
        # покрывает расстройку до ±62.5 Гц (sync с df-сканом    
        # захватывает кадр, offset дотягивает точную частоту)    
        grid = np.arange(-2 * TONE_STEP, 2 * TONE_STEP + 0.1, 2.5)    
        vals = np.array([score(d) for d in grid])      
        i = int(np.argmax(vals))      
        boundary = (i == 0 or i == len(grid) - 1)      
        if boundary:      
            return float(grid[i]), False, True, 0.0      
    
        # этап 2: параболическая интерполяция по трём точкам вокруг пика.        
        # s_peak — значение в ВЕРШИНЕ параболы, не y1: при смещённом        
        # пике y1 занижает оценку и ratio.        
        y0, y1, y2 = vals[i - 1], vals[i], vals[i + 1]          
        denom = y0 - 2 * y1 + y2          
        raw_shift = (0.5 * (y0 - y2) / denom          
                     if abs(denom) > 1e-12 else 0.0)          
        # вершина дальше половины шага от центра — локальная парабола      
        # не описывает пик (асимметрия/шум): оценку отклоняем,      
        # а не клиппим — клиппинг дал бы систематически смещённый offset      
        if abs(raw_shift) > 0.5:      
            return float(grid[i]), False, False, 0.0      
        shift = float(raw_shift)      
        offset = float(grid[i] + shift * 2.5)          
        s_peak = y1 - 0.25 * (y0 - y2) * shift     # вершина параболы          
      
        # достоверность: пик vs МЕДИАНА вне окрестности ±5 Гц            
        # (±2 точки сетки при шаге 2.5 Гц).            
        # Исключение по ИНДЕКСАМ сетки (±2 точки при шаге 2.5 Гц),          
        # не по значениям — при дублях/краях значения ненадёжны.          
        # Максимум нельзя — на шуме это второй пик, завышает s_ref          
        # и режет валидные оценки.          
        lo, hi = max(0, i - 2), min(len(vals), i + 3)          
        far = np.r_[vals[:lo], vals[hi:]]          
        s_ref = float(np.median(far)) if len(far) else 0.0          
        ratio = s_peak / s_ref if s_ref > 0 else np.inf          
        ok = np.isfinite(ratio) and ratio > 1.5          
        return offset, ok, False, float(ratio)             
  
    def _retune_data_z(self, frame_raw, offset):    
        """Пересчёт метрик 46 data-символов на сетке freqs+offset.    
        Индексация по nsps (структура кадра), не по hop."""    
        n = np.arange(self.nsps)    
        tw = np.exp(-2j * np.pi *    
                    (np.array(self.freqs) + offset)[:, None]    
                    * n[None, :] / self.fs)            # (4, nsps)    
        z = np.empty((N_DATA, 4), dtype=np.complex128)    
        base = N_SYNC * self.nsps    
        for j in range(N_DATA):    
            seg = frame_raw[base + j * self.nsps:    
                            base + (j + 1) * self.nsps]    
            z[j] = tw @ seg    
        return z    

    def _retune_data_zhalf(self, frame_raw, offset):    
        """Полусимвольные энергии (46,4): |z_1st_half|^2 + |z_2nd_half|^2    
        на сетке freqs+offset — аналог zhalf в референсе."""    
        half = self.nsps // 2    
        n = np.arange(half)    
        tw = np.exp(-2j * np.pi *    
                    (np.array(self.freqs) + offset)[:, None]    
                    * n[None, :] / self.fs)            # (4, nsps/2)    
        zh = np.empty((N_DATA, 4))    
        base = N_SYNC * self.nsps    
        for j in range(N_DATA):    
            seg = frame_raw[base + j * self.nsps:    
                            base + (j + 1) * self.nsps]    
            zh[j] = (np.abs(tw @ seg[:half]) ** 2 +      
                     np.abs(tw @ seg[half:]) ** 2)      
        # _list_wava ожидает комплексные z и сам берёт |z|^2 —      
        # отдаём sqrt(энергии), чтобы после abs^2 вышло ровно zh      
        return np.sqrt(zh)      

    def _refine_start(self, start_smp, offset=0.0):    
        """Подстройка старта кадра с шагом 8 сэмплов в пределах ±hop    
        по энергии sync-шаблона (13 символов, ожидаемые тоны).    
        Возвращает (start_smp, frame_raw, clipped): clipped=True —    
        максимум на краю диапазона, истинный сдвиг за его пределами."""    
        n = np.arange(self.nsps)    
        t = np.array(SYNC)    
        tw = np.exp(-2j * np.pi *    
                    (np.array(self.freqs)[t] + offset)[:, None]    
                    * n[None, :] / self.fs)               # (13, nsps)    
        lim = self.hop                                  # ±128 сэмплов    
        best_s, best_e, best_raw = start_smp, -1.0, None    
        best_d = 0    
        for d in range(-lim, lim + 1, 8):    
            raw = self._raw_copy(start_smp + d, N_SYM * self.nsps)    
            if raw is None:    
                continue    
            segs = raw[:N_SYNC * self.nsps].reshape(N_SYNC, self.nsps)    
            e = float(np.sum(np.abs(np.einsum('jn,jn->j', tw, segs)) ** 2))    
            if e > best_e:    
                best_s, best_e, best_raw = start_smp + d, e, raw    
                best_d = d    
        clipped = abs(best_d) == lim    
        return best_s, best_raw, clipped    

    # -- probe-режим (автодетектор): sync + offset без WAVA/CRC --------------    
    def probe(self, block):    
        """Проба: есть ли JTTY-сигнал на f0. Тот же DSP-тракт, что    
        process (_push_metrics + _find_sync + _est_offset), но без    
        WAVA/CRC/TEXT5 и без worker-потока.    
        Возвращает dict:    
          sync        — найден sync-паттерн на этом блоке    
          score, ssnr — метрики sync    
          offset      — оценка расстройства по sync-шаблону, Гц    
                        (None — кадр недоступен в _raw)    
          offset_ok   — оценка прошла проверку достоверности    
          frame_start — абсолютный индекс метрики старта кадра    
        Антидубль: один кадр отдаётся один раз — повторные sync    
        внутри помеченного диапазона возвращают sync=False."""    
        block = np.asarray(block, dtype=np.float32)      
        _tm = time.monotonic()    
        self._push_metrics(block)      
        self._ms_metrics += (time.monotonic() - _tm) * 1000    
        frame = self._find_sync()    
        if frame is None:    
            return {'sync': False, 'score': self.sync_score,    
                    'ssnr': self.sync_snr, 'offset': None,    
                    'offset_ok': False, 'frame_start': -1}    
    
        # антидубль как в process: помечаем весь кадр сразу,    
        # иначе sync на соседних позициях даст дубли hits    
        if self._frame_start < self._probe_last_end:    
            return {'sync': False, 'score': self.sync_score,    
                    'ssnr': self.sync_snr, 'offset': None,    
                    'offset_ok': False, 'frame_start': -1}    
        self._probe_last_end = self._frame_start + 4 * N_SYM    
    
        # оценка offset по sync-шаблону — тот же путь, что в process    
        offset, ok = None, False    
        frame_raw = self._raw_copy(self._frame_start * self.hop,    
                                   N_SYM * self.nsps)    
        if frame_raw is None:    
            logger.emit("JTTY_RAW_MISS", pos=self._frame_start)    
        else:    
            offset, ok, boundary, ratio = self._est_offset(frame_raw)    
            logger.emit("JTTY_OFFSET", offset=round(offset, 2),    
                        ok=bool(ok), boundary=bool(boundary),    
                        peak_ratio=round(ratio, 2),    
                        pos=self._frame_start)    
        return {'sync': True, 'score': self.sync_score,    
                'ssnr': self.sync_snr, 'offset': offset,    
                'offset_ok': bool(ok),    
                'frame_start': self._frame_start}    

    def _list_bits(self, key, L=None): 
        """Распаковать packed-ключ в 46 бит для _crc12/_unpack_text5.  
        Ветка w блока b занимает биты b*L..b*L+L-1, внутри ветки MSB-first:  
        бит в момент i = (w >> (L-1-i)) & 1."""  
        if L is None:    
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
                item = self._frame_q.get(timeout=0.2)      
            except queue.Empty:    
                continue    
            self._decode_frame(item)    
  
    def _decode_frame(self, item):      
        """Декодировать один захваченный кадр (WAVA/list + CRC -> _out).      
        Вызывается из worker-потока; при переполнении _frame_q —      
        синхронно из process() (офлайн-режим, кадры не теряются)."""      
        data_e, snr_db, sync_score, frame_start, df, zhalf = item        
        t0 = time.monotonic()          # замер стоимости декода кадра    
        try:        
            text = ''        
            rung = 0      
            if self._decoder == 'list':    
                # лестница как в референсе: L=1 -> L=2 -> L=4 -> half.    
                # CRC проверяется на каждом ранге — первый успех стопит.    
                for rung, L in enumerate(COHERENT_LENGTHS, start=1):    
                    cands = [(m, self._list_bits(k, L))    
                             for m, k in self._list_wava(data_e, df, L)]    
                    for _, bits in cands:    
                        if self._crc12(bits):    
                            text = self._unpack_text5(bits)    
                            break    
                    if text:    
                        break    
                if not text and zhalf is not None:    
                    # fallback: полусимвольные энергии, L=1    
                    rung = 4    
                    cands = [(m, self._list_bits(k, 1))    
                             for m, k in self._list_wava(zhalf, df, 1)]    
                    for _, bits in cands:    
                        if self._crc12(bits):    
                            text = self._unpack_text5(bits)    
                            break    
            else:          
                cands = self._wava(data_e)          
                for _, bits in cands:      
                    if self._crc12(bits):      
                        text = self._unpack_text5(bits)      
                        break      
            if not text:          
                # CRC не сошёлся — просим process откатить пометку до          
                # старта кадра (границу меняет только DSP-поток,          
                # иначе гонка: worker откатывает после того, как          
                # process уже пропустил соседние позиции)          
                self._out.append((None, frame_start))          
                logger.emit("JTTY_CRC_FAIL", sync=sync_score,          
                            snr=snr_db, rung=rung,          
                            ms=round((time.monotonic() - t0) * 1000))          
                return          
            logger.emit("JTTY_DECODE", text=text, sync=sync_score,            
                        snr=snr_db, decoder=self._decoder,          
                        rung=rung, half=(rung == 4),          
                        ms=round((time.monotonic() - t0) * 1000))             
            self.last_snr = float(snr_db)   # для lane: уровень          
                                            # последнего декода          
            self._out.append((text, frame_start))        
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
        # пробелы на краях атома НЕ режем: атомы склеиваются вплотную,    
        # и пробел на стыке — единственный разделитель слов    
        # ("G/B T"+"EST  "+"RU0AO" -> "G/B TEST  RU0AO").    
        # Хвостовые пробелы всего сообщения — забота места склейки    
        # (self.text += txt в JTTY_receiver.py), не атома.    
        return ''.join(chars)    
  
    # -- основной вход ---------------------------------------------------------  
    def process(self, block):    
        _pt0 = time.monotonic()    
        block = np.asarray(block, dtype=np.float32)    
        self._push_metrics(block)    
        # контроль: раз в ~2 с — энергии 4 тонов и argmax последней метрики  
        if self._sym_idx % 256 < 4 and self._sym_q:  
            e = np.abs(self._sym_q[-1])  
            logger.emit("JTTY_METRIC",  
                        e0=f"{e[0]:.3f}", e1=f"{e[1]:.3f}",  
                        e2=f"{e[2]:.3f}", e3=f"{e[3]:.3f}",  
                        tone=int(np.argmax(e)))  
        _tm = time.monotonic()    
        frame = self._find_sync()           
        self._ms_sync += (time.monotonic() - _tm) * 1000    
        if frame is None:          
            self._proc_ms_acc(_pt0)    
            return self._pop_out()     # слить готовый текст из worker'а      
    
        # пред-гейт ложных sync ДО _est_offset/_refine_start:        
        # по логам все настоящие кадры имеют score >= 11, все ложные —        
        # score 7-9. Кандидат со слабым score И слабым ssnr отсекаем        
        # до дорогого offset-поиска (~50 оценок score(delta) по 13        
        # символам) и постановки в _frame_q — это снимает перегрузку        
        # worker'а, а не только отсев перед декодом.        
        # ИЛИ-условие: слабый score компенсируется сильным ssnr        
        # (настоящий кадр на слабом SNR может дать score < 10,        
        # но ssnr останется высоким).        
        sc_min = getattr(config, 'JTTY_GATE_SCORE_MIN', 10)        
        ssnr_pass = getattr(config, 'JTTY_GATE_SSNR_PASS', 15.0)        
        if self.sync_score < sc_min and self.sync_snr < ssnr_pass:        
            logger.emit("JTTY_SYNC_REJECT", pos=self._frame_start,        
                        stage='pre_offset',        
                        score=self.sync_score,        
                        ssnr=round(self.sync_snr, 1))        
            # откат watermark как при CRC-фейле: соседняя позиция          
            # (настоящий sync в ±1-2 hop) остаётся доступной          
            if self._last_frame_end <= self._frame_start + 4 * N_SYM:          
                self._last_frame_end = self._frame_start + 1          
            # курсор назад за откаченный watermark: освобождённые        
            # позиции должны быть переоценены, а не пропущены навсегда        
            self._sync_next = min(self._sync_next, self._last_frame_end)        
            self._proc_ms_acc(_pt0)      
            return self._pop_out()          
        
        data_z = np.array(frame[N_SYNC:])                 # (46,4) комплексные               
        # смещение частоты по фазам sync — только для логирования          
        # и w_step когерентной метрики (оценка грубая, для коррекции          
        # используется _est_offset по sync-шаблону).          
        df = self._est_df(np.array(frame[:N_SYNC]), self._frame_start)          
        df = float(np.clip(df, -20.0, 20.0))    
  
        # --- offset-компенсация: пересчёт data-метрик на сдвинутой сетке ---    
        # Кадр копируется из _raw только при ПОЛНОМ поступлении —    
        # иначе прежний путь (data_z из _sym_q) без коррекции.    
        self._offset_debug = None   # сброс — пара только для текущего кадра        
        applied_offset = 0.0        # фактически применённая коррекция        
        offset_valid = False        # оценка прошла проверку достоверности        
        self._offset_calls += 1    
        _tm = time.monotonic()    
        frame_start_smp = self._frame_start * self.hop            
        frame_raw = self._raw_copy(frame_start_smp, N_SYM * self.nsps)            
        if frame_raw is None:        
            logger.emit("JTTY_RAW_MISS", pos=self._frame_start)        
        else:          
            offset, ok, boundary, ratio = self._est_offset(frame_raw)          
            offset_valid = bool(ok)        
            use_off = offset if (ok and abs(offset) > 1.5) else 0.0    
            # точный старт по сэмплам (после оценки частоты)    
            fine_smp, fine_raw, clipped = self._refine_start(    
                frame_start_smp, use_off)    
            if fine_raw is not None:    
                frame_raw = fine_raw    
                # повторная оценка offset на выровненном кадре    
                offset, ok, boundary, ratio = self._est_offset(frame_raw)    
                offset_valid = bool(ok)    
                use_off = offset if (ok and abs(offset) > 1.5) else 0.0    
            logger.emit("JTTY_OFFSET", offset=round(offset, 2),            
                        ok=bool(ok), boundary=bool(boundary),            
                        peak_ratio=round(ratio, 2),            
                        pos=self._frame_start,    
                        fine=fine_smp - frame_start_smp,    
                        fine_clipped=bool(clipped))            
            # data-метрики ВСЕГДА из raw от уточнённого старта:  
            # q[i+4j] привязаны к сетке hop и сдвинуты до ±hop/2  
            data_z_new = self._retune_data_z(frame_raw, use_off)            
            if self._offset_debug_on:            
                self._offset_debug = (data_z, data_z_new)  # nominal/shifted            
            data_z = data_z_new            
            if use_off:      
                applied_offset = use_off            
                df = use_off          # точная оценка заменяет грубую                
            self._ms_offset += (time.monotonic() - _tm) * 1000    
    
            # гейт ложных sync: у настоящих кадров peak_ratio 23-28,        
            # у ложных 1.8-21 (по логам JTTY_OFFSET). Двойное условие —        
            # слабый peak_ratio не отбрасывает кандидата с сильным        
            # sync_score (защита настоящих кадров на низком SNR).        
            # Плавный порог по ssnr: линейная интерполяция между        
            # (ssnr_lo -> pr_lo, консервативно) и (ssnr_hi -> pr_hi,        
            # агрессивно). Диапазон 5..12 дБ: ложные живут в ssnr 7-10,        
            # там порог ~21+; на -5 дБ настоящие с ssnr < 5 получают 12.        
            ssnr_lo = getattr(config, 'JTTY_GATE_SSNR_LO', 5.0)        
            ssnr_hi = getattr(config, 'JTTY_GATE_SSNR_HI', 12.0)        
            pr_lo = getattr(config, 'JTTY_PEAK_RATIO_MIN', 12.0)        
            pr_hi = getattr(config, 'JTTY_PEAK_RATIO_MIN_HI', 25.0)        
            t = (self.sync_snr - ssnr_lo) / max(ssnr_hi - ssnr_lo, 1e-9)        
            t = min(max(t, 0.0), 1.0)        
            pr_min = pr_lo + t * (pr_hi - pr_lo)        
            sc_min = getattr(config, 'JTTY_GATE_SCORE_MIN', 10)        
            if ratio < pr_min and self.sync_score < sc_min:        
                logger.emit("JTTY_SYNC_REJECT", pos=self._frame_start,        
                            score=self.sync_score,        
                            ssnr=round(self.sync_snr, 1),        
                            peak_ratio=round(ratio, 2),        
                            pr_min=round(pr_min, 1))        
                # откат watermark как при CRC-фейле: соседняя позиция        
                # (настоящий sync в ±1-2 hop) остаётся доступной        
                if self._last_frame_end <= self._frame_start + 4 * N_SYM:          
                    self._last_frame_end = self._frame_start + 1          
                # курсор назад за откаченный watermark        
                self._sync_next = min(self._sync_next,        
                                      self._last_frame_end)        
                self._proc_ms_acc(_pt0)      
                return self._pop_out()          
        
        data_e = np.abs(data_z) ** 2                     # энергии для SNR/argmax     
        # SNR: пиковая тон-энергия vs медиана (как pt/pn в референсе)  
        pk = data_e.max(axis=1)  
        self.snr_db = float(10 * np.log10(  
            pk.mean() / (np.median(data_e) + 1e-12) + 1e-12))  
        # контроль: argmax-тоны всех 46 data-символов до WAVA  
        logger.emit("JTTY_FRAME", snr=self.snr_db, df=round(df, 2),    
                    tones=''.join(str(int(t)) for t in data_e.argmax(axis=1)))    
  
        # накопление: если кадр с такой же позицией (mod период 4*N_SYM)    
        # уже был — усредняем метрики, SNR растёт ~на 3 дБ на кадр.    
        # Гейт ПОСЛЕ накопления: слабый кадр, усреднённый с прошлыми    
        # повторами маяка, может подняться выше порога.    
        period = 4 * N_SYM        
        max_k = getattr(config, 'JTTY_ACCUM_MAX_K', 3)        
        for k in range(1, max_k + 1):          
            target = self._frame_start - k * period          
            for h_start, h_z, h_off, h_ok in self._frame_hist:             
                # накопление только при точном совпадении позиции:          
                # любое смещение — усреднение разных символов кадра          
                if h_start != target:          
                    continue          
                # метрики на разных частотных сетках усреднять нельзя:      
                # кадр с коррекцией — только с кадром той же коррекции      
                # (±1 Гц допуск на шум оценки), кадр без валидной      
                # оценки — только с таким же нескорректированным      
                if h_ok != offset_valid:      
                    continue      
                if offset_valid and abs(h_off - applied_offset) > 1.0:      
                    continue      
                match = float(np.mean(        
                    data_e.argmax(axis=1) == np.abs(h_z).argmax(axis=1)))        
                if match < 0.8:            
                    continue         
                # фазовая коррекция: кадры на расстоянии k*period имеют        
                # разную фазовую опору — без выравнивания (z1+z2)/2        
                # может вычитать сигнал. Оцениваем поворот по тонам,        
                # где argmax совпал: ph = angle(Σ z_cur·conj(z_hist))        
                t_cur = data_e.argmax(axis=1)        
                t_h = np.abs(h_z).argmax(axis=1)        
                m = t_cur == t_h        
                if m.sum() >= 8:        
                    zc = data_z[m, t_cur[m]]        
                    zh = h_z[m, t_h[m]]        
                    ph = np.angle((zc * np.conj(zh)).sum())        
                    h_z = h_z * np.exp(1j * ph)        
                # когерентное усреднение комплексных корреляций —        
                # фазы сигнала складываются, шум усредняется к нулю        
                data_z = (data_z + h_z) / 2.0        
                data_e = np.abs(data_z) ** 2   # энергии после усреднения        
                logger.emit("JTTY_ACCUM", k=k, match=f"{match:.2f}",      
                            delta=self._frame_start - h_start)      
                break      
            else:    
                continue    
            break    
        self._frame_hist.append(      
            (self._frame_start, data_z, applied_offset, offset_valid))  
      
        # SNR-гейт: не гонять WAVA на заведомом мусоре.      
        # После накопления — пересчитываем snr_db по усреднённым      
        # энергиям: слабый кадр, поднятый повторами маяка, должен      
        # пройти гейт.      
        pk = data_e.max(axis=1)      
        self.snr_db = float(10 * np.log10(      
            pk.mean() / (np.median(data_e) + 1e-12) + 1e-12))      
        if self.snr_db < getattr(config, 'JTTY_SNR_GATE_DB', 3.0):        
            # НЕ закрываем кадр: позиция ушла в _tried, но соседняя        
            # sync-позиция (настоящий старт в ±1-2 hop) может дать        
            # метрики лучше — откатываем watermark как при CRC-фейле        
            if self._last_frame_end <= self._frame_start + 4 * N_SYM:          
                self._last_frame_end = self._frame_start + 1          
            # курсор назад за откаченный watermark        
            self._sync_next = min(self._sync_next, self._last_frame_end)        
            self._proc_ms_acc(_pt0)      
            return self._pop_out()          
    
        # кадр -> worker; при переполнении очереди кадр отбрасывается,  
        # а не копит отставание от реального времени  
        try:  
            # полусимвольные метрики для fallback-ранга — только если    
            # есть выровненный frame_raw (иначе None, fallback пропустится)    
            zhalf = (self._retune_data_zhalf(frame_raw, use_off)    
                     if frame_raw is not None else None)    
            self._frame_q.put_nowait(          
                (data_z, self.snr_db, self.sync_score,          
                 self._frame_start, df, zhalf))   
            # помечаем весь кадр СРАЗУ — иначе sync на соседних позициях  
            # (3-4 хита на кадр) поставит дубли в очередь до того, как  
            # worker успеет декодировать и пометить _last_frame_end  
            self._last_frame_end = self._frame_start + 4 * N_SYM  
        except queue.Full:          
            self._frame_q_full += 1    
            # очередь переполнена: кадр ОТБРАСЫВАЕМ, а не декодируем        
            # синхронно — _decode_frame ~500 мс в worker-потоке      
            # превращает каждый блок в полсекунды работы, _in_q      
            # переполняется и начинается шторм JTTY_DEC_DROP.      
            # Потерянный кадр остаётся в _frame_hist — retry      
            # подхватит позицию, если она в _tried.      
            self._last_frame_end = self._frame_start + 4 * N_SYM        
            logger.emit("JTTY_FRAME_DROP", pos=self._frame_start,      
                        score=self.sync_score,      
                        snr=round(self.snr_db, 1),      
                        qsize=self._frame_q.qsize())        
        self._proc_ms_acc(_pt0)    
        return self._pop_out()    
  
    def _proc_ms_acc(self, t0):    
        """Накопить замер process(); раз в ~5 с эмитить avg/max."""    
        ms = (time.monotonic() - t0) * 1000    
        self._proc_ms_sum += ms    
        self._proc_ms_n += 1    
        if ms > self._proc_ms_max:    
            self._proc_ms_max = ms    
        if time.monotonic() - self._proc_ms_t0 > 5.0:      
            n = max(self._proc_ms_n, 1)    
            logger.emit("JTTY_PROC_MS", f0=round(self.f0, 1),      
                        n=self._proc_ms_n,      
                        avg=round(self._proc_ms_sum / n, 2),      
                        max=round(self._proc_ms_max, 2),      
                        ms_metrics=round(self._ms_metrics / n, 2),    
                        ms_sync=round(self._ms_sync / n, 2),    
                        ms_offset=round(self._ms_offset / n, 2),    
                        offset_calls=self._offset_calls,      
                        frame_q_full=self._frame_q_full,      
                        sync_scan_new=self._sync_scan_new,      
                        sync_scan_skip=self._sync_scan_skip)      
            self._proc_ms_sum = self._proc_ms_max = 0.0        
            self._proc_ms_n = 0        
            self._proc_ms_t0 = time.monotonic()      
            self._ms_metrics = self._ms_sync = self._ms_offset = 0.0      
            self._offset_calls = self._frame_q_full = 0      
            self._sync_scan_new = self._sync_scan_skip = 0      
    
    def _pop_out(self):        
        """Готовый текст из worker'а (может быть '').      
        Элементы _out: (text, frame_start); text=None — CRC-фейл,      
        откатываем антидубль до старта кадра для повторной попытки.      
        Дренируем ВСЕ события за вызов: при backlog несколько CRC-фейлов      
        подряд должны откатить watermark каждый, а не по одному на блок.      
        Возвращаем первый непустой текст — остальные остаются в очереди."""      
        while self._out:      
            text, frame_start = self._out.popleft()          
            if text is None:              
                # CRC-фейл: откатываем watermark до старта кадра —          
                # соседние кандидаты освобождаются для retry.          
                # Повтор той же позиции не пройдёт: она в _tried.          
                if self._last_frame_end <= frame_start + 4 * N_SYM:              
                    self._last_frame_end = frame_start + 1              
                    # курсор назад за откаченный watermark          
                    self._sync_next = min(self._sync_next,          
                                          self._last_frame_end)          
                    logger.emit("JTTY_RETRY_ARM", pos=frame_start)          
                continue            # следующее событие — может быть текст      
            # успешный декод: кадр закрыт, чистим _tried от старых позиций        
            self._tried = {t for t in self._tried        
                           if t > self._last_frame_end - 4 * N_SYM}        
            # и _cand_logged: позиции старше 4 кадров назад не вернутся        
            cutoff = self._last_frame_end - 4 * N_SYM        
            self._cand_logged = {p for p in self._cand_logged if p > cutoff}        
            return text          
        return ''          

    def reset_after_discontinuity(self):      
        """Сброс состояния после разрыва потока (_GAP из JttyAsyncDecoder).      
        Позиции до разрыва недействительны: метрики, курсор, watermark,      
        множества — всё начинается заново. Без этого курсор _sync_next      
        указывает на позиции, которых больше нет в _sym_q."""      
        self._sym_q.clear()      
        self._xbuf = np.zeros(0, dtype=np.float32)      
        self._frame_hist.clear()      
        self._tried.clear()      
        self._cand_logged.clear()      
        self._retry_pos = None      
        self._last_frame_end = -1      
        self._frame_start = -1      
        self._sync_next = 0      
        # _sym_idx и _sample_idx НЕ сбрасываем — абсолютная нумерация      
        # должна остаться монотонной (base = _sym_idx - len(_sym_q)      
        # корректно отразит разрыв)      
        logger.emit("JTTY_RESET", f0=round(self.f0, 1))      

    def close(self):    
        """Остановить worker-поток (вызывать при выходе из приложения)."""    
        self._stop.set()    
        if self._worker is not None:    
            self._worker.join(timeout=1.0)
