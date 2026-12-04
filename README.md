# JTTY_receiver  
  
Многоканальный аудиоприёмник/декодер любительских цифровых видов связи  
(CW, RTTY, JTTY) с графическим интерфейсом на Tkinter.  
  
![JTTY_receiver](docs/JTTY_receiver_01.png)  
  
## Возможности  
  
- Мониторинг аудиополосы 300–3000 Гц (вход 16 кГц, моно; WAV других  
  частот дискретизации ресемплируется автоматически)  
- Спектральный сканер: FFT 4096 (~3.9 Гц/бин), следящая оценка шума,  
  детект пиков по SNR  
- Трекинг сигналов: рождение/слияние/смерть треков по частоте и SNR  
- Классификация: CW / RTTY / JTTY по ширине полосы трека  
- **JTTY band-сканер** в отдельном процессе (`scanner/jtty_scan_proc.py`):    
  потоковая подача блоков, `scan_chunk` по кольцу 12 с @12 кГц,    
  `confirm_periodic` (периодичность hits + pk_span) → автозапуск декодера;    
  одиночные hits (pk ≥ 25 дБ) запускают декодер без периодичности —    
  приём непериодических и непрерывных сигналов    
- Декодеры: `CwDecoder`, `RttyDecoder`, `JttyDecoder` /  
  `JttyAsyncDecoder` (декод в worker-потоке, DSP не блокируется)  
- **Ручной запуск JTTY-декодера кликом** по спектроскопу или водопаду —  
  декодер создаётся на частоте клика (нижний тон = клик − 1.5·31.25 Гц)  
- Кнопка **ОТКРЫТЬ** — загрузка WAV-файла на проигрывание и декод  
  без перезапуска приложения  
- UI: водопад + спектроскоп + текстовые дорожки декодированного текста  
  на каждый трек; фиксированный размер окна  
- Режим фиксированного канала (`FIXED_MODE`) для отладки декодеров  
- Структурированный лог событий (`jtty_rx.log`, JSON-строки)  

## Статус проекта  
  
Рабочее состояние: приёмник декодирует CW, RTTY и JTTY в реальном  
времени; JTTY-автодетект принимает любой эфирный JTTY-сигнал —  
периодический маяк (confirm_periodic), одиночную посылку и  
непрерывный поток (single-hit декодеры), ручной запуск кликом —  
ниже порога автодетекта.  
  
Проверено на синтетической сетке WAV (tools/, команды — `_test.txt`):  
  
- одиночная посылка, непрерывный поток, плотные кадры — декодируются;  
- чувствительность автодетекта ~−10 дБ SNR; на −15 дБ — декод по клику;  
- частотная расстройка ±25 Гц и дрейф до 5 Гц/с — принимаются;  
- два одновременных JTTY и смесь CW+JTTY — оба сигнала декодируются;  
- чистый шум — ложных запусков декодеров нет;  
- шторм переполнения очереди декодера (JTTY_DEC_DROP) устранён:  
  инкрементальный sync-поиск, гейты кандидатов, cap на hits.  
  
Известные открытые пункты — в `docs/TODO.MD` (churn на пустых  
декодерах, veto singles против активных декодеров, CW lost-churn). 

## Зависимости  
  
- Python 3.10+  
- `numpy`, `scipy`  
- `numba` — JIT для NMS в JTTY-сканере (ускорение; без неё — fallback)  
- `sounddevice` — захват со звуковой карты  
- `soundfile` — чтение WAV-файлов  
- `tkinter` — интерфейс (обычно входит в состав Python)  
  
```bash  
pip install -r requirements.txt  
```  
  
## Запуск  
  
Со звуковой карты:  
  
```bash  
python JTTY_receiver.py  
python JTTY_receiver.py --device 2   # выбор аудиоустройства  
```  
  
Из WAV-файла — для отладки (любая частота дискретизации, ресемплинг
в 16 кГц автоматический):
  
```bash  
python JTTY_receiver.py --wav test.wav  
```
В работающем приложении WAV можно открыть кнопкой ОТКРЫТЬ (рядом
со списком устройств) — по окончании файла приёмник ждёт следующего
файла или выбора устройства.
  
Сборка Windows exe
Локально:
  
```bash  
pyinstaller --noconfirm --onefile --windowed --name JTTY_receiver ^  
  --collect-all sounddevice --collect-all soundfile ^  
  --collect-all numba --exclude-module numba.tests JTTY_receiver.py  
```  
CI: GitHub Actions (.github/workflows/build-exe.yml) собирает exe
по тегу v* или вручную (workflow_dispatch) и прикрепляет его
к релизу.

## Архитектура  
  
```  
AudioSource (sounddevice / wav, ресемплинг -> 16 кГц)  
    -> очередь блоков -> DSP Worker:  
         -> Scanner: FFT -> пики -> Track -> classify() -> декодер на трек  
         -> JttyScanProc (отдельный процесс): scan_chunk -> confirm_periodic    
            + single-hits -> JttyAsyncDecoder (с backlog ~4 с из кольца    
            DSP — кадр, ушедший до старта декодера, не теряется)    
         -> клик по спектроскопу/водопаду -> JttyAsyncDecoder (manual)  
    -> UI event queue -> Tkinter (водопад, спектроскоп, lanes)  
```  
  
Потоки: audio producer -> queue -> DSP Worker -> UI event queue ->
Tkinter; JTTY-сканер — отдельный процесс (multiprocessing, spawn).
Основные параметры — в config.py (FS, BLOCK, FFT_N,
BAND_LO/HI, SCAN_INTERVAL_S, SCAN_LOST_S, FIXED_MODE и др.).
  
## Декодеры  
  
- **CW** — тон-огибающая, автоматический темп (dit/dah), WPM-трекинг.  
- **RTTY** — порт FLDigi : 45.45 Бод, сдвиг 170 Гц, ITA-2 + МТК-2, бит-автомат  
  с кольцевым окном `bit_len`, сквелч по отношению, AFC.  
- **JTTY** — порт WSJT-X: 4-FSK, шаг тонов 31.25 Гц, символ 32 мс,
кадр 59 символов (13 sync is13 + 46 data), tail-biting свёрточный
код K=10 (WAVA с проверкой замыкания), CRC-12, атомы TEXT5.
FEC: лестница list-WAVA L=1/2/4 + half-symbol fallback,
два circular-прохода. Компенсация частотной расстройки ±15–20 Гц:
оценка offset по sync-шаблону + пересчёт метрик на сдвинутой сетке
тонов. JttyAsyncDecoder — асинхронная обёртка: process() только
ставит блок в очередь, декод идёт в worker-потоке.

## Офлайн-инструменты (tools/)

- `gen_jtty_wav.py` — генератор тестовых JTTY WAV: --text, --f0,
--snr, --repeat, --seed, offset/drift.
- `mix_wav.py` — сложение двух WAV с задержкой и усилением.
- `jtty_sync_scan.py` — офлайн-прогон FFT-сканера по WAV
(CONFIRMED-отчёт по частотам).
- `scan_jtty_grid.py` — сканер сетки f0: sync-confirm + protocol-confirm
(полный декод + CRC-12), JSON-отчёт.
- `test_decode_api.py` — изолированный тест API декодера.

## Документация  
  
- `BUGS.MD` — журнал выявленных и исправленных багов  
- `DEV.MD` — заметки для разработчиков (архитектура, отладка, сборка)  
- `TODO.MD` — планы развития  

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

