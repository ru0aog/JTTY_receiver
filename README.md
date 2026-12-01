# JTTY_receiver  
  
Многоканальный аудиоприёмник/декодер любительских цифровых видов связи  
(CW, RTTY, JTTY) с графическим интерфейсом на Tkinter.

![JTTY_receiver](docs/JTTY_receiver_01.png)
  
## Возможности  
  
- Мониторинг аудиополосы 300–3000 Гц (вход 16 кГц, моно)  
- Спектральный сканер: FFT 4096 (~3.9 Гц/бин), следящая оценка шума,  
  детект пиков по SNR  
- Трекинг сигналов: рождение/слияние/смерть треков по частоте и SNR  
- Классификация: CW / RTTY / JTTY по ширине полосы трека  
- Декодеры: `CwDecoder`, `RttyDecoder`, `JttyDecoder` (по одному экземпляру  
  на трек)  
- UI: водопад + текстовые дорожки декодированного текста на каждый трек  
- Режим фиксированного канала (`FIXED_MODE`) для отладки декодеров  
- Структурированный лог событий (`jtty_rx.log`, JSON-строки)  
  
## Зависимости  
  
- Python 3  
- `numpy`  
- `sounddevice` — захват со звуковой карты  
- `soundfile` — воспроизведение WAV-файлов (режим `--wav`)  
- `tkinter` — интерфейс (обычно входит в состав Python)  
  
```bash  
pip install numpy sounddevice soundfile  
```  
  
## Запуск  
  
Со звуковой карты:  
  
```bash  
python JTTY_receiver.py  
python JTTY_receiver.py --device 2   # выбор аудиоустройства  
```  
  
Из WAV-файла (16 кГц, моно, int16) — для отладки:  
  
```bash  
python JTTY_receiver.py --wav test.wav  
```  
  
Сборка standalone-бинарника (PyInstaller):  
  
```bash  
pyinstaller --onefile JTTY_receiver.py   # exe в dist/, лог рядом с ним  
```  
  
## Архитектура  
  
```  
AudioSource (sounddevice / wav)  
    -> Scanner: FFT -> пики в 300..3000 Гц -> Track (частота, SNR)  
    -> classify(): CW / RTTY / JTTY  
    -> make_decoder(): декодер на каждый трек  
    -> WaterfallUI (tkinter): водопад + дорожки текста  
```  
  
Потоки: audio producer -> queue -> DSP Worker -> UI event queue -> Tkinter.  
Основные параметры — в `config.py` (`FS`, `BLOCK`, `FFT_N`, `BAND_LO/HI`,  
`FIXED_MODE`, `FIXED_FREQ`, `FIXED_DECODE`, пороги классификации).  
  
## Декодеры  
  
- **CW** — тон-огибающая, автоматический темп (dit/dah), WPM-трекинг.  
- **RTTY** — порт FLDigi : 45.45 Бод, сдвиг 170 Гц, ITA-2 + МТК-2, бит-автомат  
  с кольцевым окном `bit_len`, сквелч по отношению, AFC.  
- **JTTY** — порт WSJT-X: 4-FSK, шаг тонов 31.25 Гц, символ  
  32 мс, кадр 59 символов (13 sync `is13` + 46 data), tail-biting  
  свёрточный код K=10 (WAVA с проверкой замыкания), CRC-12, атомы TEXT5.
  FEC: лестница list-WAVA L=1/2/4 + half-symbol fallback  
  (как в референсе WSJT-X), два circular-прохода.  
  Компенсация частотной расстройки ±15–20 Гц: оценка offset по  
  sync-шаблону + пересчёт метрик на сдвинутой сетке тонов.  
  Режим пробы probe_only=True: sync-детекция + оценка offset  
  без WAVA/CRC — для сканера частот автодетектора.  
  
## Документация  
  
- `BUGS.MD` — журнал выявленных и исправленных багов  
- `DEV.MD` — заметки для разработчиков (архитектура, отладка, сборка)  
- `TODO.MD` — планы развития  

## Офлайн-инструменты
  tools/scan_jtty_grid.py WAV --f0 F — сканер сетки f0:  
  проба на каждой точке PROBE_JTTY_F0_STEPS, группировка,  
  sync-confirm (периодичность + offset-детренд), protocol-  
  confirm (полный декод + CRC-12 на f0_initial). JSON:  
  sync_confirmed, protocol_confirmed, crc_ok, text, f0_*  
  оценки. --diag добавляет hits_detail в grid.  
  
  tools/test_decode_api.py WAV --f0 F — изолированный тест  
  API полного декодера: обёртка _pop_out, per-frame CRC,  
  сверка с log-счётчиками run_offline.  

## Использованные порты и лицензии  
  
- **WSJT-X** (Joe Taylor K1JT, Steve Franke K9AN и команда WSJT) —  
  эталон JTTY-декодера: sync `is13`, TBCC K=10 (WAVA), CRC-12, TEXT5.  
  GPLv3. https://wsjt.sourceforge.io / https://sourceforge.net/projects/wsjt/  
- **FLDigi** (David Freese W1HKJ и команда) — эталон RTTY-декодера  
  (`rtty.cxx`): бит-автомат, ATC, сквелч по отношению.  
  GPLv3. https://www.w1hkj.org / https://sourceforge.net/projects/fldigi/  
- **RP2040_audio_dsp** — прошивка-источник портов `rtty_rx.cpp` и  
  `jtty_tx.cpp` (параметры сигнала JTTY: тоны, кадр, CRC, Gray).  
  https://github.com/ru0aog/RP2040_audio_dsp  
- **RP2040_radiomodem** — C++-порты приёмников (`rtty_rx.cpp`, `jtty_rx.cpp`).  
  https://github.com/ru0aog/RP2040_radiomodem  
  
## Лицензия  
  
AGPLv3 — см. `LICENSE`. Портированные компоненты наследуют лицензии  
исходных проектов (GPLv3 для кода WSJT-X и FLDigi).  

