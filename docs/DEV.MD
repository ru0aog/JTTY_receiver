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


