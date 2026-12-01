# DEV.MD — заметки для разработчиков
новые блоки добавляются в конец файлов, без правки существующих разделов
  
## Архитектура  

audio producer -> queue -> DspWorker -> UI event queue -> Tkinter

  
- `JTTY_receiver.py` — точка входа, `DspWorker` (DSP-поток), `WaterfallUI`.  
- `scanner/` — FFT-сканер, `get_spectrum()` возвращает **power_db**  
  (уже в дБ — не логарифмировать повторно!).  
- `tracking/` — `SignalManager`, треки, классификация CW/RTTY.  
- `decoders/` — `CwDecoder`, `RttyDecoder`, `baudot.py` (таблицы ITA-2/МТК-2).  
- `audio/audio_source.py` — `AudioSource` (live/WAV через `--wav`),  
  `read(timeout)`.  
- `diagnostics.py` — `logger` на `QueueListener`, события в `jtty_rx.log`.  
  
## RttyDecoder — порт rtty_rx.cpp (FLDigi)  
  
Тракт: `x -> mix(mark) -> boxcar(Tбит) -> env_m`  
          `-> mix(space) -> boxcar(Tбит) -> env_s -> clipped ATC v3 -> бит-автомат`  
  
Ключевые механизмы, которые важно не сломать:  
  
- **`_bbuf` — кольцевой буфер решений длиной `bit_len`** (~352 отсчёта).  
  `_bbuf_i` — позиция записи = самый старый элемент окна.  
  Вытесняемое значение снимать **до** записи.  
- **Детект старт-бита:** `oldest==1 and newest==0` (фронт mark→space внутри  
  окна) + `correction = _bcount` (счёт mark-отсчётов), валидно при  
  `|bl/2 − correction| < 6`. Строб через `correction` отсчётов — середина  
  старт-бита от **измеренной** позиции фронта.  
- **Стробы:** `sbit` — решение из середины окна  
  (`(bbuf_i + blen//2) % blen`), не новейший отсчёт. `_strobe_in += bl`  
  — дробный остаток сохраняется, иначе дрейф ~0.1% на посылке.  
- **Автомат работает всегда**, вывод в `_drop` при закрытом сквелче —  
  `bit_buf` должен видеть каждый отсчёт (FLDigi не прерывает поток).  
- **Сквелч по отношению:** `snr = max(env)/noise_floor`, гистерезис  
  `1+9·lvl` / `1+4·lvl` — мгновенный, без таймеров. При закрытии —  
  полный сброс состояния (окно, `_shift=LTRS`, AFC, фаза).  
- **Shift-коды ITA-2:** `LTRS=0x1F (31)`, `FIGS=0x1B (27)` — не путать!  
- **AFC:** `dphi` между валидными символами (cross-product фазы mark-суммы),  
  `freq_offset = dphi·fs/(2π·sym_len)`, `sym_len = 7.5·bit_len`.  
  Петля: `_afc_hz += 0.1·freq_offset`, клип ±30 Гц, ротатор на оба миксера.  
- **`reverse=True`** — инверсия mark/space (LSB-приём).  
  
## Отладочные приёмы  
  
- **Дамп сырых кодов:** `logger.emit("RTTY_CODE", code=f"{code:05b}", dec=code)`  
  в `_decode_char` — отделяет ошибки битов от ошибок раскладки.  
- **Отладка каналов в lane:** `m={mark_env} s={space_env} nf={noise_floor}  
  sq={squelch_open} afc={_afc_hz}` — на живом FSK огибающие в противофазе.  
- **Метки пиков на спектроскопе** — два сильнейших пика в полосе, проверка  
  фактических тонов против `FIXED_MARK`/`FIXED_SPACE`.  
- **Эталон:** FLDigi на том же сигнале — снимает вопрос «сигнал или декодер».  
- **WAV-прогон:** `python JTTY_receiver.py --wav signal.wav` —  
  воспроизводимая отладка без живого эфира.  
  
## Известные особенности входа  
  
- «Переназначение звуковых устройств» (маппер Windows) даёт широкий горб  
  вместо двух тонов — AGC/обработка. Для чистого сигнала — реальное  
  устройство или VB-Cable.  
- Тоны передатчика гуляют ±10–15 Гц (измерено 906–914 / 1078–1090) —  
  `FIXED_MARK`/`FIXED_SPACE` в `config.py` под фактические значения.  
  
## Сборка exe  
  
`build.bat` — PyInstaller onefile/windowed, `--collect-all sounddevice  
soundfile`. Лог пишется в cwd — для exe рядом с файлом использовать  
`os.path.dirname(sys.executable)` при `sys.frozen`. 

---  
  
## JTTY-декодер (`decoders/jtty_decoder.py`)  
  
Порт WSJT-X `refs/jtty` (`jtty_decode.f90` + `jtty_spec.f90` + `tbcc.f90`).  
Сигнал (RP2040_audio_dsp `jtty_tx.h`): 4-FSK, f0=953.125 Гц, шаг тонов  
31.25 Гц, символ 32 мс, кадр = 13 sync + 46 data, payload 34 бита + CRC-12,  
tail-biting CC K=10 (512 состояний), G0=0o1167, G1=0o1545, Gray {0,1,3,2}.  
  
### Тракт  

x -> метрики 4 тонов (Гёрцель, окно nsps=512, hop=nsps/4)
-> sync-поиск (argmax по 13 позициям, >=8/13 совпадений с is13)
-> 46 data-символов -> WAVA (2 прохода, перебор 512 стартов, замыкание)
-> CRC-12 (poly 0x80F, MSB-first) + reserved-бит 33 == 0
-> TEXT5 (биты 1-30 = 5×6 бит, биты 31-32 = '11')

  
### Ключевые решения  
- **Гёрцель вместо FFT** — шаг 31.25 Гц не кратен бину FFT на 16 кГц;  
  Гёрцель считает корреляцию на произвольной частоте.  
- **WAVA**: метрика `tone_energies[profile_tones(dropped_bit, s), t]`,  
  `profile_tones` предвычислена из `state | (dropped_bit << nu)` через  
  паритеты G0/G1 и Gray. Traceback хранит предка `tb[t, ns] = s`;  
  бит = LSB следующего состояния (`next = (s<<1|b) & 0x1FF`).  
- **Антидубль**: `_last_frame_end` — при CRC-фейле помечается только  
  старт (соседние позиции доступны для retry), при успехе — весь кадр  
  (sync срабатывает на 3–4 соседних позиции).  
- **TEXT5**: `n30` = биты 1–30 MSB-first, первый символ = старшие 6 бит;  
  алфавит 64 символа из `jtty_source_encoding.txt`; бит 33 = reserved 0,  
  бит 34 = EOM.  
  
### Отладочные события (в логе)  
`JTTY_METRIC` (энергии 4 тонов, ~раз в 2 с) -> `JTTY_SYNC_MAX` (лучший  
score при промахе) -> `JTTY_SYNC_HIT` (score+tones при захвате) ->  
`JTTY_FRAME` (46 argmax-тонов до WAVA) -> `JTTY_DECODE` / `JTTY_CRC_FAIL`.  
Цепочка событий локализует обрыв за один прогон.  
  
### Эталон  
WSJT-X 3.3 декодирует посылку панели как `VVV RUOAOG/B RUOAOG/B TESTING  
BEACON K` — наш вывод совпадает. `RUOAOG` — буква O, не ноль (см. BUGS.MD,  
ложные следы).  

---  
  
## Этап 3: WAVA по референсу, производительность, цветной водопад  
  
### WAVA — точный порт tbcc.f90  
- Per-start-state Viterbi: для каждого `s0` метрика инициализируется  
  только в нём (`metric[s0]=0`, остальные `-inf`), прогон 92 шага  
  (2×46), traceback с проверкой замыкания `s == s0`.  
- Кандидаты сортируются по убыванию метрики; `process` перебирает  
  список до первого прошедшего CRC-12 — как `list_wava` при  
  `list_size = NSTATES`.  
- Векторизация: предрасчёт `_PREV0/_PREV1` (предки) и `_TONE0/_TONE1`  
  (тон перехода через `BITS2TONE`); шаг Витерби — две numpy-операции  
  `m0/m1` + `np.where` для traceback-таблицы.  
- Топ-N стартов (`WAVA_STARTS = 64`): общий прогон с нулевой метрикой,  
  `argpartition` 64 лучших финалов — аналог `list_wava_optimized`.  
  Итог ~55 мс/кадр против ~20 с на Python-циклах.  
  
### Гейты перед WAVA  
- `SYNC_MIN = 10` (было 8): реальные кадры дают 13/13, ложные хиты  
  на шуме — 8–9.  
- SNR-гейт `snr_db < 6.0` после `JTTY_FRAME`, до WAVA: отсекает  
  мусор без запуска треллиса. Побочный эффект: `JTTY_FRAME` в логе  
  без последующего `CRC_FAIL`/`DECODE` — это норма, не баг.  
  
### Водопад — PPM и палитра  
- Рендер: `np.stack`/LUT + `tobytes()` -> `tk.PhotoImage(data=P6...)`  
  -> `itemconfig`. Старый `PhotoImage` забирает GC.  
- Палитра `config.WF_PALETTE`: точки (порог, RGB), `np.interp` по  
  каналам -> LUT 256×3. Смена палитры = правка конфига + пересборка.  
- `WF_RENDER_EVERY` — рендер каждый N-й кадр (1 = каждый).  
- `WF_FLOOR_DB`/`WF_RANGE_DB` — стартовые значения слайдеров;  
  дальше слайдеры управляют `DoubleVar` напрямую.  
  
### Подтверждение на сигнале  
- 8 кадров подряд score=13, snr 10–20 дБ, ~55 мс/кадр, ноль  
  AUDIO_DROP, текст `VVV RUOAOG/B RUOAOG/B TESTING BEACON K`  
  совпал с эталонным декодом WSJT-X.  


---  
  
## JTTY-декодер — асинхронная архитектура (этап 4)  
  
### Потоки  
- **DSP-поток** (`process`): метрики тонов -> sync-поиск -> SNR-гейт  
  -> адаптивный sync-гейт -> `put_nowait` в `_frame_q` -> `_pop_out`.  
  Никогда не блокируется на WAVA.  
- **Worker-поток** (`_decode_loop`): `_frame_q.get` -> `_wava` ->  
  CRC-12 -> TEXT5 -> `_out.append(text)`. При CRC-фейле откатывает  
  `_last_frame_end` до `frame_start + 1`.  
- **`close()`** — `_stop.set()` + `join(timeout=1.0)`; вызывается из  
  `finally` главного цикла с `hasattr`-защитой (CW/RTTY без потоков).  
  
### Дедупликация кадров  
- `_last_frame_end = frame_start + 4*N_SYM` ставится в `process`  
  СРАЗУ после `put_nowait` — дубли с соседних sync-позиций  
  отсекаются в `_find_sync` до очереди.  
- Откат при CRC-фейле сохраняет повторные попытки на соседних  
  позициях (смещение окна ±64 отсчётов при hop=nsps/4).  
- Гонка на `_last_frame_end` безопасна: запись int атомарна в  
  CPython, худший случай — одна лишняя попытка на границе.  
  
### Адаптивный sync-гейт  
- `need = JTTY_SYNC_MIN_STRONG (10)` при `snr >= JTTY_SYNC_SNR_SPLIT (10 дБ)`,  
  иначе `JTTY_SYNC_MIN_WEAK (8)`.  
- Отсечённые гейтом хиты помечают весь кадр — без повторных  
  `JTTY_FRAME` на соседних позициях.  
- В логе: `JTTY_FRAME` без `CRC_FAIL`/`DECODE` = отсечено гейтом  
  (норма); `JTTY_FRAME` + `CRC_FAIL` = дошло до WAVA, не сошёлся CRC.  
  
### Подтверждение  
- 8 кадров score=13, snr 8.3–10.7 дБ, ~115 мс/кадр в worker'е,  
  ноль AUDIO_DROP, текст без дублей: `VVV RUOAOG/B RUOAOG/B  
  TESTING BEACON K`. Ложные хиты на шуме (score 8–9, snr < 10)  
  корректно отбраковываются CRC.  

### Sync-детект (порт jtty_decode.f90)  
- Для каждой позиции i: по 13 sync-символам суммируются  
  `pt += E[i+4j, is13[j]]` и `pa += sum(E[i+4j, :])`.  
- `pn = (pa-pt)/3` — оценка шума; `ssnr = 10*log10(pt/pn)`.  
- Гейт: `score > 6 и ssnr > JTTY_SMIN_DB` (референс: `nsync > 6  
  .and. snr > smin`, smin=4.6 в rjtty.f90).  
- Лучшая позиция выбирается по `pt`, не по счёту совпадений.  
- `JTTY_SYNC_HIT` теперь несёт поле `ssnr` — качество sync  
  независимо от data-SNR.  
  
### Накопление метрик (ACCUM)  
- История `_frame_hist` (deque, 16): (frame_start, data_e).  
- Повтор ищется на `k*4*N_SYM ± JTTY_ACCUM_TOL` для k=1..MAX_K.  
- Match-гейт: `mean(argmax(data_e)==argmax(h_e)) >= 0.8` —  
  отсекает соседние разные кадры (match ~0.25) и шум.  
- Усреднение каскадное: в историю кладётся усреднённая data_e.  
- Для маяка повтор того же кадра — delta=1888 (8 кадров x 236).  
  
### Подтверждение  
- 8/8 кадров, ssnr 37.7–39.9 дБ, ~115 мс/кадр в worker'е,  
  ноль AUDIO_DROP, текст без дублей и пропусков.  


## Этап 4: JTTY list-декодер (завершён, коммит 8cea02b)  
  
Порт `jtty_tbcc_list_decoder.f90` в `decoders/jtty_decoder.py`:  
  
- `_list_wava` — Витерби по суперпереходам (L=4 символа/блок, 16 веток),  
  P=`JTTY_LIST_WIDTH` путей на состояние, packed_survivor (метрика + 46 бит +  
  origin в int64), дедупликация по ключу, замыкание TBCC (origin == конечное  
  состояние), топ-`JTTY_LIST_HYPOTHESES` кандидатов → CRC-12 → TEXT5.  
- План треллиса `_build_plan(L)`: `branch_end_states`/`branch_sequence_indices`  
  для L=4 (основной) и L=2 (хвост, 46 = 11×4 + 2).  
- Когерентная метрика ветки `|Σ z·exp(-j·phi)|²` с per-branch фазой  
  (`phi += ω_tone·nsps`) и df-коррекцией (`_est_df` по sync-символам).  
  Под флагом `JTTY_COHERENT_METRIC` (True). Некогерентный fallback `Σ|z|²`.  
- Комплексные метрики: `_push_metrics` возвращает `z` Гёрцеля; `_wava` берёт  
  `|z|²` внутри (поведение не изменилось). ACCUM — когерентное усреднение z.  
- Конфиг: `JTTY_DECODER` ('wava'/'list'), `JTTY_LIST_COHERENT` (4),  
  `JTTY_LIST_WIDTH` (4), `JTTY_LIST_HYPOTHESES` (4), `JTTY_COHERENT_METRIC`.  
- Поле `decoder=` и `df=` в логах `JTTY_DECODE`/`JTTY_FRAME`.  
  
Статус: 8/8 кадров на сигнале маяка, ~425 мс/кадр, паритет с wava подтверждён.  
Тест на слабом сигнале отложен (см. TODO).  

## Этап 4: list-декодер JTTY — ЗАВЕРШЁН (63b3baa)  
  
Порт `jtty_tbcc_list_decoder.f90` (WSJT-X): суперпереходы по L=4 символа  
(16 ветвей), P=4 пути на состояние, H=4 гипотезы в CRC, замыкание TBCC  
по origin state.  
  
Реализация:  
- `_build_plan` — план переходов (end/tones 512×16 + хвост 512×4);  
- `_list_wava` — векторизован (numpy): метрики ветвей матрицей 512×16,  
  дедуп по (ns,key) через lexsort, топ-P на состояние; ~70 мс/кадр  
  (было ~425 мс в Python-версии);  
- `_list_bits` — распаковка packed key (46 бит + origin);  
- `_est_df` — оценка расстройства по фазовому наклону sync-символов;  
- когерентная метрика `|Σ z·e^{-jφ}|²` с per-branch фазой CPFSK  
  (`phi += ω_tone·nsps`), под флагом `JTTY_COHERENT_METRIC`;  
  некогерентная `Σ|z|²` — fallback.  
  
Конфиг: `JTTY_DECODER='list'`, `JTTY_LIST_COHERENT=4`, `JTTY_LIST_WIDTH=4`,  
`JTTY_LIST_HYPOTHESES=4`, `JTTY_COHERENT_METRIC=True`.  
  
Проверено на посылке маяка: 8/8 кадров, тексты совпадают с wava,  
df ~1 Гц стабильно, залипаний спектра нет.  
Тест на слабом сигнале отложен (см. TODO).


### Этап 4 — завершён (847e241)  
  
List-WAVA декодер: P=4 пути/состояние, H=4 гипотез в CRC, суперпереходы L=4,  
когерентная метрика |Σ z·e^{-jφ}|² с per-branch фазой CPFSK и df из _est_df.  
Векторизация: метрики ветвей матрицей 512×16, дедуп по (ns,key) через  
lexsort, топ-P на состояние — ~70 мс/кадр (было ~425 мс Python-версия).  
  
Накопление повторов: фазовая коррекция h_z по совпавшим тонам, накопление  
только при точном совпадении позиции (h_start == frame_start − k·period).  
Антидубль: _last_frame_end пишется только в process; worker возвращает  
(text, frame_start), откат при CRC-фейле — в _pop_out.  
  
Проверено на посылке маяка: 8/8 кадров, df ~1 Гц стабильно, залипаний  
спектра нет. Тест на слабом сигнале отложен до WAV-стенда.  





## Как работает декодер JTTY  
  
Потоковый декодер протокола JTTY: 4-FSK, кадр 59 символов (13 sync + 46 data),  
TBCC K=10, payload 34 бита + CRC-12, текст — TEXT5.  
  
### Конвейер  
  
**`process(block)`** — точка входа (DSP-поток). Принимает аудиоблок, прогоняет  
его через `_push_metrics` для получения метрик, затем ищет кадр через  
`_find_sync`.  
  
**`_push_metrics`** — метрики Гёрцеля (комплексные корреляции с 4 тонами JTTY)  
на окне `nsps` (512 сэмплов) с шагом `hop` (128 сэмплов). Результат — в очередь  
`_sym_q`.  
  
**`_find_sync`** — сканирует очередь метрик. Для каждой позиции считает, сколько  
из 13 sync-символов совпали с вектором `SYNC` (score), и проверяет отношение  
сигнал/шум (`ssnr`) к порогу. При успехе извлекает 59 комплексных метрик кадра.  
  
**`process` (продолжение)** — при найденном sync извлекает 46 data-символов,  
проверяет SNR-гейт и пытается накопить повторы (`_frame_hist`). Кадр ставится  
в `_frame_q` для worker-потока.  
  
**`_decode_loop` (worker)** — берёт кадр из `_frame_q`, вызывает `_wava` или  
`_list_wava` (по `JTTY_DECODER`), проверяет CRC-12, распаковывает текст через  
`_unpack_text5`. Результат — в `_out`.  
  
**`_wava`** — классический WAVA-декодер: использует циклическую последовательность 
из 92 символов (46 data + повтор 46 data), перебирает стартовые состояния 
(JTTY_WAVA_STARTS), выполняет Витерби и проверяет замыкание пути. 
Возвращает отсортированных кандидатов.
  
**`_list_wava`** — list-декодер на суперпереходах: хранит P лучших путей на 
состояние, расширяет их блоками по L символов и отбирает H уникальных гипотез 
для проверки CRC. Учитывает замыкание пути. Поддерживает когерентную метрику 
для каждой ветви фазой CPFSK и df-коррекцией из _est_df (под флагом JTTY_COHERENT_METRIC).
  
**`_crc12`** — проверка CRC-12 по полиному JTTY. Прохождение CRC — критерий  
принятия кандидата, а не математическая гарантия правильности сообщения.  
  
**`_unpack_text5`** — распаковка 34-битного payload в текст (5 бит/символ).  
  
### Сильные стороны  
  
- **Асинхронность** — декодирование в отдельном потоке (`_decode_loop`),  
  DSP/UI не блокируются.  
- **Накопление кадров** — когерентное усреднение комплексных корреляций  
  повторов с фазовой коррекцией (`h_z *= exp(j·ph)`). При когерентном  
  усреднении двух повторов в идеальных условиях выигрыш по SNR составляет  
  около 3 дБ (не гарантированное улучшение чувствительности всего декодера);
  реальный выигрыш зависит от стабильности частоты, фазы и уровня сигнала.  
- **Гибкость** — параметры в `config.py` (`JTTY_DECODER`, `JTTY_LIST_COHERENT`,  
  `JTTY_LIST_WIDTH`, `JTTY_COHERENT_METRIC` и др.) позволяют экспериментировать.  
- **Когерентная метрика** — экспериментальный режим List-WAVA с учётом  
  фазовой памяти CPFSK. Предназначен для повышения эффективности  
  декодирования на слабых сигналах.  
- **Разделение ответственности между потоками** — `_last_frame_end`  
  изменяется в DSP-потоке, worker передаёт результат через `_out`,  
  откат границы выполняет `_pop_out`. Это исключает непосредственную  
  конкурентную модификацию маркера worker-потоком.  


  ### RTTY-декодер: состояние после ec5d9ac  
  
- МТК-2: три регистра (LTRS/FIGS/RUS), blank-код → RUS, сброс в LTRS  
  на framing error. Флаг `config.RTTY_RUS` проброшен в оба места  
  создания декодера.  
- AFC: эталонная схема (dphi между стоп-битами, `freqerr = dphi·fs/  
  (2π·n)`, n — сэмплы между символами ≈ 7.5 бит). Гейт открытым  
  сквелчем, `_afc_hz` сохраняется между посылками. Известное  
  ограничение эталона: алиасинг ±~3 Гц/символ.  
- Сквелч: `noise_floor = 1e-3` стартовое, сброс автомата на обеих  
  границах (closed→open и open→closed).  
- Reverse: перестановка тонов в `__init__`, корректен по построению  
  (на эфире не проверен — нужен LSB-сигнал или синтетика).  
  
Осознанные отклонения от референса: метрика v3 упрощённая  
(`(env_m−env_s)/span` + IIR вместо квадратичной формулы FLDigi) —  
выравнивание отложено до WAV-стенда.  


### JTTY: карта чувствительности (WAV-стенд, tools/gen_jtty_wav.py)  
  
Прогоны синтетических WAV через полный тракт (AudioSource → JttyDecoder,  
list-WAVA). SNR генератора — по полной полосе 0–8 кГц; ssnr в логе —  
по полосе сигнала (~94 Гц), выше на ~19 дБ.  
  
| --snr | ssnr в логе | декодировано | итог |  
|-------|-------------|--------------|------|  
| 0     | ~20 дБ      | 7/7          | чисто |  
| -5    | ~17–18 дБ   | 7/7          | чисто |  
| -10   | ~13–14 дБ   | 6/7          | полный текст, артефакт склейки accum |  
| -15   | ~8–10 дБ    | 5/7          | полный текст через accum |  
| -17   | ~6.5–8.4 дБ | 2/7          | обрывки, accum не собирает |  
| -20   | ~5–6 дБ     | 1/7          | срыв |  
  
Выводы:  
  
- Стабильный декод: ssnr ≳ 13 дБ (gen-SNR ≳ −10).  
- Зона деградации: ssnr 6–10 дБ — CRC-кадры проходят частично,  
  accum закрывает дыры до ~5/7.  
- Граница детекта: ssnr ~5–6 дБ (gen-SNR ~−20) — sync ещё ловится  
  (score 8–12), но CRC почти не проходит.  
- Ложные sync (score 8–10, ssnr 5–9) встречаются на всех уровнях,  
  включая −5 дБ — это паттерн-коллизии в data-области, а не шум.  
  Отсекаются CRC. Подтверждением сигнала может служить только  
  CRC-валидный кадр, не sync-hit.  
- df оценивается корректно на всём диапазоне (±3.6 Гц при −20 дБ).  
  
Для автодетектора (план V5): PROBE_JTTY_SCORE=10 — порог входа  
в sync-пробу; подтверждение — один CRC-валидный кадр;  
PROBE_JTTY_CONFIRM_SEC=8 с достаточно (кадр ~2.5 с).  



### JTTY: компенсация частотной расстройки (коммит f58968d)  
  
Декодер устойчив к постоянной расстройке ±15–20 Гц (ранее ~±5 Гц).  
Механизм:  
  
- `_raw` — кольцевой буфер сырых сэмплов (N_SYM*nsps + 2*BLOCK),  
  абсолютная нумерация через `_sample_idx`/`_raw_begin`. Заполняется  
  в `_push_metrics` ДО расчёта метрик. При блоке больше буфера в кольцо  
  пишется хвост, но `_sample_idx` инкрементируется на полную длину,  
  а в `_xbuf` идёт полный блок — иначе `_sym_idx*hop` рассинхронизируется  
  со шкалой `_raw`.  
- `_est_offset(frame_raw)` — оценка расстройки по 13 sync-символам:  
  S(δ)=Σ|Z_j(f_SYNC[j]+δ)|², грубая сетка ±31.25 Гц шаг 2.5 Гц,  
  параболическая интерполяция. Достоверность: пик > 1.5× медианы  
  вне ±5 Гц (исключение по индексам сетки); вершина параболы дальше  
  полушага — оценка отклоняется; максимум на краю сетки — boundary,  
  коррекция не применяется.  
- `_retune_data_z` — пересчёт Гёрцеля 46 data-символов на сетке  
  freqs+offset. Применяется при ok и |offset|>1.5 Гц.  
- Fallback: если кадр не полностью в `_raw` — прежний путь  
  (data_z из `_sym_q`) + событие JTTY_RAW_MISS.  
- Накопление `_frame_hist` хранит (start, data_z, applied_offset,  
  offset_valid): метрики на разных частотных сетках не усредняются  
  (допуск ±1 Гц на шум оценки).  
- SNR-гейт перенесён ПОСЛЕ накопления: snr_db пересчитывается по  
  усреднённым энергиям — слабый кадр, поднятый повторами маяка,  
  проходит гейт.  
  
События лога: JTTY_OFFSET (offset, ok, boundary, peak_ratio, pos),  
JTTY_RAW_MISS, JTTY_ACCUM. Диагностика `_offset_debug` (пара  
nominal/shifted метрик) — только при JTTY_OFFSET_DEBUG=True в config.  
  
Известные ограничения:  
- offset >±31.25 Гц — boundary, коррекция не применяется (sync при  
  полушаге тона сам ловится плохо — предел архитектуры).  
- `_est_df` (фазовая регрессия по sync) остаётся только для w_step  
  когерентной метрики — для CPFSK это приближение, требует отдельной  
  проверки при JTTY_COHERENT_METRIC=True.  
  
Стенд: tools/gen_jtty_wav.py (--offset Гц — постоянное смещение,  
--df Гц/с — дрейф), tools/run_offline.py. Карта чувствительности  
(--seed 0): snr-15 → 7/7 кадров; offset +5/+15 при snr-10 → 5/7;  
offset +30 → boundary, без коррекции.  


### JTTY: режим пробы probe() (коммит 5122d3d)  
  
Лёгкий режим детекции «есть ли JTTY на данной f0» без полного  
декода — основа автодетектора (скан сетки частот с пробой на  
каждой точке).  
  
- `JttyDecoder(f0_hz=..., probe_only=True)` — worker-поток и  
  очередь кадров не создаются; `process()` в этом режиме не  
  вызывать.  
- `probe(block)` — подаёт блок в тот же тракт (`_push_metrics` +  
  `_find_sync` + `_est_offset`), но обрывает обработку до  
  WAVA/CRC/TEXT5. Возвращает dict:  
  `{'sync', 'score', 'ssnr', 'offset', 'offset_ok', 'frame_start'}`.  
- Антидубль: `_probe_last_end` — кадр выдаётся один раз;  
  `probe_hits` = числу кадров, а не блоков с sync=True.  
- `first_probe_s` считается по абсолютной позиции кадра  
  `frame_start * hop / fs`, а не по времени вызова probe().  
- `offsets` в отчёте — только оценки с `offset_ok=True`  
  (ненадёжные/boundary отбрасываются).  
  
Интеграция: `tools/run_offline.py --mode jtty --probe` →  
метрики `probe_hits`, `first_probe_s`, `offsets`.  
  
Проверено на стенде:  
- jtty_snr-15.wav → 7 hits, offsets ≈ 0 (совпадает с полным декодом)  
- jtty_off15.wav → 5 hits, offsets ≈ +14.5 (как JTTY_OFFSET)  
- rtty.wav, cw.wav, jtty на f0=1000 → 0 hits (изоляция чистая)  


### JTTY: офлайн-сканер сетки f0 (коммиты 45b2603, 607a7d4)  
  
tools/scan_jtty_grid.py — прогон WAV через сетку независимых  
пробников JttyDecoder(probe_only=True) вокруг базовой f0.  
  
- Сетка: config.PROBE_JTTY_F0_STEPS = [-16,-8,0,8,16] Гц,  
  порог точки PROBE_JTTY_MIN_HITS = 1.  
- group_candidates(grid, step, min_hits, f0_base) — чистая  
  функция: фильтр -> сортировка по f0 -> слияние соседних  
  активных точек (разрыв <= step) -> победитель в группе по  
  детерминированному rank: max hits -> min |offset_med|  
  (None = inf) -> ближе к f0_base -> меньший f0.  
  Hits НЕ суммируются (один кадр виден нескольким пробникам).  
- Кандидат: f0 (точка-победитель), probe_hits, offset_med  
  (медиана offsets только этой точки), f0_est = f0+offset_med  
  (null при отсутствии достоверных offsets), group_f0s.  
- JSON: {file, f0_base, grid, detected}. Полный декод не  
  запускается — это инструментальный слой перед живым  
  автодетектором.  
  
Результаты стенда: snr-15 -> f0_est 952.4 (истина 953.1);  
off15 -> f0_est 969.3 (истина 968.1); f0-1000 при базе 1000 ->  
f0_est 999.8; RTTY/CW -> пусто.  
  
Известное ограничение: одиночные probe-hits не являются  
подтверждением сигнала — jtty_f0-1000.wav при базе 953.125 дал  
ложные кандидаты (4 hits на 937.125, 2 на 969.125). Природа  
не установлена (шумовые sync / частичное совпадение паттерна /  
артефакт файла). Разбор и процедура подтверждения — коммит 5.  
Unit-тест группировки: tools/test_scan_grid.py.  


### JTTY: confirm-ступень сканера (коммит 2565bb2)  
  
tools/scan_jtty_grid.py — после группировки кандидатов каждый  
проходит статистическое подтверждение по hits_detail победившей  
точки (не объединённой группы).  
  
Критерии confirm_candidate (детерминированный приоритет отказа):  
1. insufficient_hits — уникальных времён < CONFIRM_JTTY_MIN_HITS (3).  
   Дедупликация unique_hit_times: hits ближе 0.5·BEACON_PERIOD  
   сливаются как повторная детекция одного кадра.  
2. timing_fail — интервалы между уникальными hits должны быть  
   кратны CONFIRM_JTTY_BEACON_PERIOD (2.496 с) ± TIMING_TOL (0.25).  
   Порог экспериментальный: запас на матрице 0.032.  
3. offset_fail — MAD остатков offsets после линейного детренда  
   по времени > CONFIRM_JTTY_OFFSET_RESIDUAL_MAD (2.0 Гц).  
   Пропуск при <4 точек (insufficient_data, не отказ).  
   Детренд допускает линейный дрейф частоты (drift05/drift10 PASS).  
  
Диагностика в JSON на кандидата: confirmed, reject_reason,  
confirm_n_hits, confirm_n_unique, confirm_dts (полный список  
интервалов независимо от причины отказа), confirm_timing_max_err,  
confirm_offset_n/mad/slope, confirm_offsets, confirm_score_med/min,  
confirm_ssnr_med/min.  
  
СЕМАНТИКА: confirmed=true = «статистически подтверждённая  
последовательность sync с согласованной частотой (включая линейный  
дрейф)», НЕ «достоверный JTTY». Protocol confirmation (полный кадр  
+ CRC-12 на f0_est) — следующий коммит.  
  
Матрица приёмки: snr-15/off15/off-15/off10/drift05/drift10/  
f0-1000@1000 → confirmed=true; noise/noise_s1/noise_s2/  
f0-1000@953 → confirmed=false.  


### JTTY: protocol confirmation (коммит d6f0d90)  
  
Двухступенчатое подтверждение кандидата в scan_jtty_grid.py:  
  
1. sync_confirmed — статистическая ступень (коммит 2565bb2):  
   периодичность sync + согласованность offset с детрендом.  
2. protocol_confirmed — полный декод JttyDecoder(f0_hz=f0_initial)  
   только для sync-подтверждённых кандидатов. CRC-12 как финальный  
   критерий: >=2 независимых CRC-кадра (дедупликация по frame_start).  
  
Per-frame CRC без изменения декодера: runtime-обёртка dec._pop_out —  
фиксирует (text, frame_start) в момент извлечения; CRC-fail кадры  
(text=None) не теряются, штатная логика _last_frame_end сохранена.  
Дренаж worker: нулевой блок -> _frame_q.empty() -> process() до  
пустого выхода (паттерн run_offline.py). Контракт проверен  
tools/test_decode_api.py: crc_ok совпадает с frames_decoded из лога.  
  
Частоты кандидата (абсолютная модель offset(t) = intercept + slope*t):  
- f0_initial = f_grid + intercept          — offset при t=0  
- f0_start   = f_grid + intercept + slope*t_min  
- f0_end     = f_grid + intercept + slope*t_max  
Декод запускается на f0_initial (запись с t=0).  
  
Маппинг protocol: crc_ok>=2 -> protocol_confirmed=true;  
crc_ok==1 -> protocol_weak; decoded>0 без CRC -> protocol_fail;  
0 кадров -> no_frames; исключение -> decoder_error.  
Кандидаты с sync_confirmed=false не декодируются (protocol_*=null).  
  
Матрица: snr-15/off15/off-15/f0-1000@1000/drift05/drift10 ->  
protocol_confirmed=true (crc_ok 3-6, текст декодирован);  
f0-1000@953, noise*, rtty, cw -> отклонены на sync-ступени.  
При дрейфе 1.0 Гц/с победителем стала соседняя точка сетки  
(961.125) — f0_initial скорректировал стартовую частоту.  
  
Семантика: protocol_confirmed=true = достоверный JTTY  
(>=2 независимых CRC-кадра). sync_confirmed=true = периодичность  
sync, не достоверность сообщения.  


### JTTY FEC: лестница list-WAVA (490d203)  
  
_decode_frame при JTTY_DECODER='list' прогоняет ранги  
COHERENT_LENGTHS=(1,2,4), затем fallback на полусимвольных  
энергиях (rung=4, half=true в JTTY_DECODE). Каждый ранг —  
_list_wava(sym_z, df, L) с двумя circular-проходами  
(CIRCULAR_PASSES=2): после первого прогона ключи survivors  
сбрасываются до origin=state (reset_frame_identity  
референса), метрики сохраняются. CRC-12 проверяется на  
каждом ранге, первый успех останавливает лестницу.  
  
zhalf считается в process() по выровненному frame_raw  
(_retune_data_zhalf: |z_1st_half|^2+|z_2nd_half|^2 на  
сетке freqs+offset) и передаётся в worker через _frame_q;  
если frame_raw нет — fallback пропускается.  
  
Эталон для сверки: decoders/jtty_reference.py  
(--strict = бит-в-бит референс; по умолчанию top-K  
кандидатов + soft-гейт). Сравнение: tools/compare_ref.py.  


## JTTY: два движка декодера (bc6ea73)  
  
JTTY_ENGINE выбирает тракт:  
- 'fft' (дефолт): JttyStreamDecoder → JttyReference. Когерентный  
  matched-filter sync (conjg(csync)·seg + FFT 8192, df2=0.732 Гц),  
  частота и позиция из пика, list-WAVA лестница L=1/2/4 + half-symbol.  
  numba-ускорение решётки (_nb_trellis) — realtime 4–7x.  
- 'goertzel' (legacy): JttyDecoder — Гёрцель-метрики, score/ssnr-гейт,  
  offgrid-сетки _OFFGRID_DF, _est_offset/_refine_start. Быстрый, но  
  теряет кадры при расстройке >±15 Гц и на SNR < −18 дБ.  
  
A/B-сверка: tools/run_offline.py --engine {goertzel,fft}.


goertzel-движок заморожен в состоянии bc6ea73, баги не исправляются, удаление — отдельным решением



Контракт асинхронного JttyStreamDecoder:  
- process()/probe() неблокирующие; результаты — в _out/_probe_q;  
- вызывающий обязан добирать хвост: flush() (барьер worker'а) +  
  drain_probe() для hits;  
- probe-экземпляры создавать с lossless=True — дроп блоков ломает  
  привязку frame_start к origin_sample;  
- close() идемпотентен, блокирует до завершения worker'а.  

Контракт завершения WAV: AudioSource кладёт AUDIO_EOF в очередь  
после последнего блока; потребитель обязан выйти по sentinel'у,  
а не по timeout. Перед выходом — flush() декодера (барьер  
worker'а), иначе хвостовые декоды теряются.  
  
FIXED_MODE=True: probe_mgr=None, сканер только для отображения,  
один fixed_dec на FIXED_JTTY_F0. Autodetect-ветка (SignalManager  
+ JttyProbeManager) сохранена, но на слабом CPU с fft-движком  
не вытягивает — возврат через FIXED_MODE=False.  

