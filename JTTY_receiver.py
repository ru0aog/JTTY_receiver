#!/usr/bin/env python3  
# JTTY_receiver.py — захват аудио и приём CW / RTTY / JTTY (скелет)  
#  
# Зависимости: pip install sounddevice numpy  
# Запуск:      python rx_modes.py --mode cw --f0 700  
#              python rx_modes.py --mode rtty --shift 170 --baud 45.45  
#              python rx_modes.py --mode jtty  
  
import argparse  
import queue  
import sys  
import numpy as np  
  
try:  
    import sounddevice as sd  
except ImportError:  
    sys.exit("pip install sounddevice")  
  
FS = 8000            # частота дискретизации входа, Гц  
BLOCK = 512          # размер аудиоблока  
  
  
# ---------------------------------------------------------------------------  
# Фильтрация  
# ---------------------------------------------------------------------------  
def bandpass(sig, lo, hi, fs):  
    """Простой FIR bandpass (окно Хэмминга). Заменить на scipy при желании."""  
    n = 257  
    w = np.hamming(n)  
    k = np.arange(n) - n // 2  
    h = (np.sinc(2 * hi / fs * k) * 2 * hi / fs  
         - np.sinc(2 * lo / fs * k) * 2 * lo / fs) * w  
    return np.convolve(sig, h, mode="same")  
  
  
def goertzel(x, f, fs):  
    """Амплитуда на частоте f для блока x."""  
    n = len(x)  
    k = int(0.5 + n * f / fs)  
    w = 2 * np.pi * k / n  
    cw = np.cos(w)  
    coeff = 2 * cw  
    s0 = s1 = s2 = 0.0  
    for v in x:  
        s0 = v + coeff * s1 - s2  
        s2 = s1  
        s1 = s0  
    return np.sqrt(s1 * s1 + s2 * s2 - coeff * s1 * s2)  
  
  
# ---------------------------------------------------------------------------  
# Декодеры — каркасы, наполнение портировать из src/modes/*.cpp  
# ---------------------------------------------------------------------------  
class CwDecoder:  
    """CW: огибающая -> порог -> тайминги точек/тире -> азбука Морзе.  
    Порт: src/modes/cw_dec.cpp (cwdec_*)."""  
  
    MORSE = {".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E",  
             "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J",  
             "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O",  
             ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T",  
             "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y",  
             "--..": "Z", "-----": "0", ".----": "1", "..---": "2",  
             "...--": "3", "....-": "4", ".....": "5", "-....": "6",  
             "--...": "7", "---..": "8", "----.": "9"}  
  
    def __init__(self, f0=700, wpm=20):  
        self.f0 = f0  
        self.dot_ms = 1200.0 / wpm      # длительность точки, мс  
        self.env = 0.0                  # огибающая  
        self.thresh = 0.0               # адаптивный порог  
        self.key_down = False  
        self.t_change = 0               # момент последнего фронта, мс  
        self.pattern = ""               # накопленные точки/тире  
        self.t_ms = 0  
  
    def process(self, block, fs):  
        # TODO: огибающая через Goertzel на f0 или abs+LPF  
        # TODO: адаптивный порог (следящий за пиками/шумом)  
        # TODO: измерить длительности key-down/key-up, классифицировать  
        #       dot/dash и межсимвольные/межсловные паузы по self.dot_ms  
        # TODO: self.pattern -> MORSE -> emit(text)  
        pass  
  
  
class RttyDecoder:  
    """RTTY: два Goertzel (mark/space) -> битовый поток -> Baudot -> текст.  
    Порт: src/modes/rtty_rx.cpp."""  
  
    BAUDOT_LTRS = {0b00011: "A", 0b11001: "B", 0b01110: "C", 0b01001: "D",  
                   0b00001: "E", 0b01101: "F", 0b11010: "G", 0b10100: "H",  
                   0b00110: "I", 0b01011: "J", 0b01111: "K", 0b10010: "L",  
                   0b11100: "M", 0b01100: "N", 0b11000: "O", 0b10110: "P",  
                   0b10111: "Q", 0b01010: "R", 0b00101: "S", 0b10000: "T",  
                   0b00111: "U", 0b11110: "V", 0b10011: "W", 0b11101: "X",  
                   0b10101: "Y", 0b10001: "Z", 0b11111: "LTRS", 0b11011: "FIGS",  
                   0b00010: "\r", 0b01000: "\n", 0b00100: " "}  
    BAUDOT_FIGS = {}  # TODO: таблица цифр/знаков  
  
    def __init__(self, mark=2125, shift=170, baud=45.45, reverse=False):  
        self.mark = mark  
        self.space = mark - shift if not reverse else mark + shift  
        self.baud = baud  
        self.figs = False  
        # TODO: состояние ФАПЧ/битового сэмплера, старт/стоп-биты  
  
    def process(self, block, fs):  
        # TODO: goertzel(mark) vs goertzel(space) -> бит  
        # TODO: сэмплирование в середине бита (1/baud), поиск старт-бита  
        # TODO: сборка 5 бит -> Baudot (LTRS/FIGS переключение) -> emit(text)  
        pass  
  
  
class JttyDecoder:  
    """JTTY: RTTY с Джибути-кодом (varicode) вместо Baudot.  
    Порт: src/modes/jtty_rx.cpp — та же FSK-демодуляция, другая таблица."""  
  
    def __init__(self, mark=2125, shift=170, baud=45.45):  
        self.rtty = RttyDecoder(mark, shift, baud)  
        # TODO: таблица Джибути (переменная длина кода), состояние разбора  
  
    def process(self, block, fs):  
        # TODO: переиспользовать FSK-демодулятор RttyDecoder,  
        #       битовый поток -> varicode -> emit(text)  
        pass  
  
  
# ---------------------------------------------------------------------------  
# Захват и главный цикл  
# ---------------------------------------------------------------------------  
def main():  
    ap = argparse.ArgumentParser(description="CW/RTTY/JTTY receiver")  
    ap.add_argument("--mode", choices=["cw", "rtty", "jtty"], default="cw")  
    ap.add_argument("--f0", type=int, default=700, help="тон CW, Гц")  
    ap.add_argument("--mark", type=int, default=2125, help="mark RTTY, Гц")  
    ap.add_argument("--shift", type=int, default=170, help="сдвиг FSK, Гц")  
    ap.add_argument("--baud", type=float, default=45.45, help="скорость, бод")  
    ap.add_argument("--rev", action="store_true", help="инверсия mark/space")  
    ap.add_argument("--dev", type=int, default=None, help="индекс аудиоустройства")  
    ap.add_argument("--list", action="store_true", help="список устройств")  
    args = ap.parse_args()  
  
    if args.list:  
        print(sd.query_devices())  
        return  
  
    if args.mode == "cw":  
        dec = CwDecoder(f0=args.f0)  
        lo, hi = args.f0 - 75, args.f0 + 75  
    elif args.mode == "rtty":  
        dec = RttyDecoder(args.mark, args.shift, args.baud, args.rev)  
        lo, hi = args.mark - args.shift - 100, args.mark + 100  
    else:  
        dec = JttyDecoder(args.mark, args.shift, args.baud)  
        lo, hi = args.mark - args.shift - 100, args.mark + 100  
  
    q = queue.Queue()  
  
    def cb(indata, frames, time_info, status):  
        q.put(indata[:, 0].copy())  
  
    print(f"# mode={args.mode} fs={FS} band={lo}-{hi} Hz — Ctrl+C для выхода")  
    with sd.InputStream(device=args.dev, samplerate=FS, channels=1,  
                        blocksize=BLOCK, callback=cb):  
        try:  
            while True:  
                block = q.get()  
                sig = bandpass(block, lo, hi, FS)  
                dec.process(sig, FS)  
        except KeyboardInterrupt:  
            pass  
  
  
if __name__ == "__main__":  
    main()  
