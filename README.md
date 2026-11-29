# JTTY_receiver  
  
Многоканальный аудиоприёмник/декодер любительских цифровых видов связи  
(CW, RTTY, JTTY) с графическим интерфейсом на Tkinter.  
Прототип на Python; эталонная реализация протокола JTTY (Fortran/C++)  
находится в `refs/jtty/`.  
  
## Возможности  
  
- Мониторинг аудиополосы 300–3000 Гц (вход 16 кГц, моно)  
- Спектральный сканер: FFT 4096 (~3.9 Гц/бин), следящая оценка шума,  
  детект пиков по SNR  
- Трекинг сигналов: рождение/слияние/смерть треков по частоте и SNR  
- Классификация: CW (один тон) vs FSK (RTTY/JTTY, два тона со сдвигом  
  100–1000 Гц)  
- Декодеры: `CwDecoder`, `RttyDecoder`, `JttyDecoder` (по одному экземпляру  
  на трек)  
- UI: водопад + текстовые дорожки декодированного текста на каждый трек  
  
## Зависимости  
  
- Python 3  
- `numpy`  
- `sounddevice` — захват со звуковой карты  
- `soundfile` — воспроизведение WAV-файлов (режим `--wav`)  
- `tkinter` — интерфейс (обычно входит в состав Python)  
  
```bash  
pip install numpy sounddevice soundfile  
Запуск
Со звуковой карты:

python JTTY_receiver.py  
python JTTY_receiver.py --device 2   # выбор аудиоустройства  
Из WAV-файла (16 кГц, mono, int16) — для отладки:

python JTTY_receiver.py --wav test.wav  
## Архитектура
AudioSource (sounddevice / wav)  
    -> Scanner: FFT -> пики в 300..3000 Гц -> Track (частота, SNR)  
    -> classify(): CW / RTTY / JTTY  
    -> make_decoder(): декодер на каждый трек  
    -> WaterfallUI (tkinter): водопад + дорожки текста  
Основные параметры — константы в начале JTTY_receiver.py:
FS, BLOCK, FFT_N, BAND_LO/HI, DETECT_SNR, TRACK_HOLD,
MERGE_HZ, FSK_MIN_SH/MAX_SH.
```

## Статус
Проект в разработке. Сканер, трекер и UI работают; classify() и тела
декодеров — заглушки (см. TODO в коде). Планируется портирование
декодеров из прошивки (cw_dec.cpp, rtty_rx.cpp, jtty_rx.cpp).

## refs/jtty
Эталонная реализация протокола JTTY: кодирование источника, FEC (TBCC),
формирование 4-GFSK сигнала, генераторы тестовых волн, спецификации
(jtty_design.md, jtty_gui.md и др.).

## Лицензия
AGPLv3 — см. LICENSE.
