#!/usr/bin/env python3  
# JTTY_receiver.py — мониторинг 300–3000 Гц: детект, классификация, декод CW/RTTY/JTTY  
#  
# Архитектура:  
#   AudioSource (sounddevice/wav) -> блоки int16  
#   Scanner: FFT -> поиск пиков в 300..3000 Гц -> SignalTrack (частота, ширина, SNR)  
#   Classifier: по спектру трека решает CW (1 тон) / RTTY-JTTY (2 тона, shift)  
#   DecoderPool: на каждый трек — экземпляр декодера; треки живут/умирают по SNR  
#   UI (tkinter): водопад (FFT-строки) + дорожки декодированного текста на треки  
#  
# Зависимости: numpy, sounddevice (или soundfile для --wav)  
  
import numpy as np  
import queue, threading, time, argparse  
import tkinter as tk  
  
FS          = 16000          # частота дискретизации входа  
BLOCK       = 1024           # блок захвата (~64 мс)  
FFT_N       = 4096           # разрешение сканера ~3.9 Гц/бин  
BAND_LO     = 300            # мониторируемая полоса, Гц  
BAND_HI     = 3000  
DETECT_SNR  = 8.0            # порог детекта пика над шумом, дБ  
TRACK_HOLD  = 1.5            # сколько секунд держать трек без сигнала  
MERGE_HZ    = 40             # пики ближе — один трек  
FSK_MIN_SH  = 100            # минимальный FSK-сдвиг для RTTY/JTTY, Гц  
FSK_MAX_SH  = 1000  
  
# ---------------------------------------------------------------------------  
# Источник аудио  
# ---------------------------------------------------------------------------  
  
class AudioSource:  
    """Блоки int16 из звуковой карты или wav-файла (--wav для отладки)."""  
    def __init__(self, wav=None, device=None):  
        self.wav, self.device = wav, device  
        self.q = queue.Queue(maxsize=32)  
  
    def start(self):  
        if self.wav:  
            threading.Thread(target=self._wav_loop, daemon=True).start()  
        else:  
            import sounddevice as sd  
            self.stream = sd.InputStream(samplerate=FS, channels=1,  
                                         dtype='int16', blocksize=BLOCK,  
                                         device=self.device,  
                                         callback=self._cb)  
            self.stream.start()  
  
    def _cb(self, indata, frames, t, status):  
        try: self.q.put_nowait(indata[:, 0].copy())  
        except queue.Full: pass  
  
    def _wav_loop(self):  
        import soundfile as sf  
        data, fs = sf.read(self.wav, dtype='int16')  
        assert fs == FS, "wav должен быть 16 кГц"  
        for i in range(0, len(data) - BLOCK, BLOCK):  
            self.q.put(data[i:i + BLOCK])  
            time.sleep(BLOCK / FS)          # реальное время  
  
    def read(self, timeout=0.2):  
        try: return self.q.get(timeout=timeout)  
        except queue.Empty: return None  
  
# ---------------------------------------------------------------------------  
# Сканер: FFT -> треки сигналов  
# ---------------------------------------------------------------------------  
  
class Track:  
    """Обнаруженный сигнал: частота(ы), SNR, тип, состояние декодера."""  
    _id = 0  
    def __init__(self, freqs, snr):  
        Track._id += 1  
        self.id       = Track._id  
        self.freqs    = freqs        # [f0] для CW, [mark, space] для FSK  
        self.snr      = snr  
        self.mode     = None         # 'CW' | 'RTTY' | 'JTTY' | None (ещё не решено)  
        self.decoder  = None  
        self.last_seen = time.time()  
        self.text     = ""  
        self.born     = time.time()  
  
    @property  
    def center(self): return sum(self.freqs) / len(self.freqs)  
  
class Scanner:  
    """FFT по скользящему буферу; выдаёт список пиков (freq, snr)."""  
    def __init__(self):  
        self.buf   = np.zeros(FFT_N, dtype=np.float32)  
        self.win   = np.hanning(FFT_N).astype(np.float32)  
        self.noise = np.full(FFT_N // 2, -60.0)   # следящий шум, дБ  
  
    def feed(self, block):  
        self.buf = np.roll(self.buf, -len(block))  
        self.buf[-len(block):] = block.astype(np.float32) / 32768.0  
  
    def spectrum(self):  
        """Мощность в дБ, половина спектра."""  
        sp = np.abs(np.fft.rfft(self.buf * self.win)) ** 2  
        return 10.0 * np.log10(sp + 1e-12)  
  
    def update_noise(self, sp):  
        # Медленная EMA шума по всем бинам — опорный уровень для SNR  
        self.noise = np.maximum(self.noise, 0.98 * self.noise + 0.02 * sp)  
  
    def peaks(self, sp):  
        """Пики в 300..3000 Гц выше шума на DETECT_SNR."""  
        hz_per_bin = FS / FFT_N  
        i0, i1 = int(BAND_LO / hz_per_bin), int(BAND_HI / hz_per_bin)  
        out = []  
        for i in range(i0 + 1, i1 - 1):  
            if sp[i] > sp[i-1] and sp[i] >= sp[i+1]:  
                snr = sp[i] - self.noise[i]  
                if snr > DETECT_SNR:  
                    out.append((i * hz_per_bin, snr))  
        return out  
  
# ---------------------------------------------------------------------------  
# Классификатор: CW vs FSK (RTTY/JTTY)  
# ---------------------------------------------------------------------------  
  
def classify(track, sp):  
    """  
    По спектру решает тип сигнала:  
      - два устойчивых пика со сдвигом FSK_MIN..MAX -> FSK (RTTY/JTTY,  
        различение по бодовой структуре — позже, в декодере)  
      - один пик -> CW  
    Вызывается периодически, пока track.mode is None.  
    """  
    # TODO: искать второй пик в окрестности track.center ± FSK_MAX_SH  
    # TODO: накопить статистику переключений тонов (FSK) vs ключевания (CW)  
    pass  
  
# ---------------------------------------------------------------------------  
# Декодеры (заглушки — наполнение по src/modes/ прошивки)  
# ---------------------------------------------------------------------------  
  
class CwDecoder:  
    """Один тон: огибающая -> длительности -> Морзе -> текст."""  
    def __init__(self, f0):  
        self.f0 = f0  
        self.wpm = 20  
        # TODO: Goertzel на f0, следящий порог, таймеры тон/пауза,  
        #       дерево Морзе, адаптация wpm (порт cw_dec.cpp)  
  
    def process(self, block):  
        return ""   # новые символы  
  
class RttyDecoder:  
    """Два тона: mark/space -> биты -> старт/стоп -> Бодо -> текст."""  
    def __init__(self, mark, space):  
        self.mark, self.space = mark, space  
        self.baud = 45.45  
        # TODO: два Goertzel, сэмплер битов с ресинхроном по старт-биту,  
        #       таблица Бодо LTRS/FIGS (порт rtty_rx.cpp)  
  
    def process(self, block):  
        return ""  
  
class JttyDecoder(RttyDecoder):  
    """Тот же FSK, другая таблица кодов (порт jtty_rx.cpp)."""  
    pass  
  
def make_decoder(track):  
    if track.mode == 'CW':  
        return CwDecoder(track.freqs[0])  
    if track.mode in ('RTTY', 'JTTY'):  
        f = sorted(track.freqs)  
        cls = JttyDecoder if track.mode == 'JTTY' else RttyDecoder  
        return cls(f[1], f[0])          # mark = верхний тон  
    return None  
  
# ---------------------------------------------------------------------------  
# Пул треков: рождение/слияние/смерть  
# ---------------------------------------------------------------------------  
  
class Tracker:  
    def __init__(self):  
        self.tracks = []  
  
    def update(self, peaks, sp):  
        now = time.time()  
        for f, snr in peaks:  
            t = self._find(f)  
            if t:  
                t.last_seen, t.snr = now, snr  
                if f not in t.freqs: t.freqs.append(f)  
            else:  
                self.tracks.append(Track([f], snr))  
        # смерть по таймауту  
        self.tracks = [t for t in self.tracks  
                       if now - t.last_seen < TRACK_HOLD]  
        # классификация и запуск декодеров  
        for t in self.tracks:  
            if t.mode is None:  
                classify(t, sp)  
                if t.mode: t.decoder = make_decoder(t)  
        return self.tracks  
  
    def _find(self, f):  
        for t in self.tracks:  
            if any(abs(f - tf) < MERGE_HZ for tf in t.freqs):  
                return t  
        return None  
  
# ---------------------------------------------------------------------------  
# UI: водопад + текстовые дорожки  
# ---------------------------------------------------------------------------  
  
class WaterfallUI:  
    """  
    tkinter: верх — водопад (спектр во времени), низ — дорожки.  
    Каждый трек = строка: [id] [mode] [freq] [декодированный текст].  
    """  
    WF_W, WF_H = 900, 300  
    LANE_H     = 22  
    MAX_LANES  = 12  
  
    def __init__(self):  
        self.root = tk.Tk()  
        self.root.title("RX monitor 300–3000 Hz")  
        self.wf = tk.Canvas(self.root, width=self.WF_W, height=self.WF_H,  
                            bg='black')  
        self.wf.pack()  
        self.lanes = tk.Text(self.root, width=110,  
                             height=self.MAX_LANES * 1,  
                             bg='black', fg='lightgreen',  
                             font=('Consolas', 10))  
        self.lanes.pack()  
        self.wf_img = tk.PhotoImage(width=self.WF_W, height=self.WF_H)  
        self.wf.create_image(0, 0, image=self.wf_img, anchor='nw')  
        self.wf_data = np.zeros((self.WF_H, self.WF_W), dtype=np.uint8)  
  
    def push_spectrum(self, sp, tracks):  
        """Новая строка водопада: полоса 300..3000 -> WF_W пикселей."""  
        hz_per_bin = FS / FFT_N  
        i0, i1 = int(BAND_LO / hz_per_bin), int(BAND_HI / hz_per_bin)  
        row = sp[i0:i1]  
        row = np.clip((row + 90) * 2.5, 0, 255).astype(np.uint8)  
        row = np.interp(np.linspace(0, len(row) - 1, self.WF_W),  
                        np.arange(len(row)), row).astype(np.uint8)  
        self.wf_data = np.roll(self.wf_data, 1, axis=0)  
        self.wf_data[0] = row  
        # перерисовка (простая; для скорости — PIL.ImageTk)  
        # TODO: маркеры треков поверх водопада (вертикальные метки)  
  
    def update_lanes(self, tracks):  
        self.lanes.delete('1.0', 'end')  
        for t in tracks[:self.MAX_LANES]:  
            mode = t.mode or '...'  
            f = '/'.join(f'{x:.0f}' for x in sorted(t.freqs))  
            self.lanes.insert('end',  
                f"#{t.id:<3} {mode:<4} {f:>10} Hz  {t.text}\n")  
  
# ---------------------------------------------------------------------------  
# Главный цикл  
# ---------------------------------------------------------------------------  
  
def main():  
    ap = argparse.ArgumentParser()  
    ap.add_argument('--wav', help='wav 16 кГц mono вместо звуковой карты')  
    ap.add_argument('--device', type=int, default=None)  
    args = ap.parse_args()  
  
    src     = AudioSource(wav=args.wav, device=args.device)  
    scanner = Scanner()  
    tracker = Tracker()  
    ui      = WaterfallUI()  
    src.start()  
  
    def tick():  
        blk = src.read(timeout=0.05)  
        if blk is not None:  
            scanner.feed(blk)  
            sp = scanner.spectrum()  
            scanner.update_noise(sp)  
            tracks = tracker.update(scanner.peaks(sp), sp)  
            for t in tracks:  
                if t.decoder:  
                    t.text += t.decoder.process(blk)  
            ui.push_spectrum(sp, tracks)  
            ui.update_lanes(tracks)  
        ui.root.after(20, tick)  
  
    ui.root.after(20, tick)  
    ui.root.mainloop()  
  
if __name__ == "__main__":  
    main()  
