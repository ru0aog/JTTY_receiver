# DEV.MD — заметки для разработчиков  
  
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

