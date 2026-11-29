#!/usr/bin/env python3  
# JTTY_receiver.py — точка входа.  
# Потоки: audio producer -> queue -> DSP Worker -> UI event queue -> Tkinter.  
import queue, threading, argparse  
import numpy as np  
import tkinter as tk  
  
import config  
from diagnostics import logger  
from audio.audio_source import AudioSource  
from scanner.scanner import Scanner  
from tracking.signal_manager import SignalManager  
from tracking.signal_track import SignalTrack  
  
# ---------------------------------------------------------------------------  
# Декодеры — заглушки (этапы 5–8 плана V2)  
# ---------------------------------------------------------------------------  
class CwDecoder:  
    def __init__(self, f0, input_rate=config.FS):  
        self.f0, self.fs = f0, input_rate  
    def process(self, block):  
        return ""  
  
class RttyDecoder:  
    def __init__(self, mark, space, input_rate=config.FS):  
        self.mark, self.space, self.fs = mark, space, input_rate  
    def process(self, block):  
        return ""  
  
class JttyDecoder(RttyDecoder):  
    pass  
  
def classify(track, sp):  
    pass  # TODO: этап 9 — тоны + sync probe  
  
def make_decoder(track):  
    if track.mode == 'CW':  
        return CwDecoder(track.peak_hz)  
    if track.mode in ('RTTY', 'JTTY'):  
        cls = JttyDecoder if track.mode == 'JTTY' else RttyDecoder  
        return cls(track.peak_hz + 85, track.peak_hz - 85)  
    return None  
  
# ---------------------------------------------------------------------------  
# DSP Worker: аудио -> сканер -> трекинг -> декодеры -> UI events  
# ---------------------------------------------------------------------------  
class DspWorker(threading.Thread):  
    def __init__(self, src, ui_q):  
        super().__init__(daemon=True)  
        self.src, self.ui_q = src, ui_q  
        self.scanner = Scanner()  
        self.manager = SignalManager()  
        self._stop_event = threading.Event()  
        self._classified = set()   # track_id, для которых уже звали classify  
  
    def run(self):  
        while not self._stop_event.is_set():  
            blk = self.src.read(timeout=0.1)  
            if blk is None:  
                continue  
            candidates = self.scanner.feed(blk)  
            tracks = self.manager.update(candidates)  
            alive = {t.id for t in tracks}  
            self._classified &= alive  
            for t in tracks:  
                # классификация — один раз при переходе в active,  
                # а не на каждом блоке  
                if (t.mode is None and t.state == SignalTrack.ACTIVE  
                        and t.id not in self._classified):  
                    self._classified.add(t.id)  
                    classify(t, self.scanner.get_spectrum())  
                    if t.mode:  
                        t.decoder = make_decoder(t)  
                        logger.emit("DECODER_STARTED", track_id=t.id,  
                                    state=t.mode)  
                if t.decoder:  
                    t.text = (t.text + t.decoder.process(blk))[-4096:]  
            self._emit("frame", spectrum=self.scanner.get_spectrum(),  
                       tracks=[(t.id, t.peak_hz, t.bandwidth_hz, t.snr_db,  
                                t.mode, t.state, t.text) for t in tracks])  
  
    def _emit(self, event, **data):  
        try:  
            self.ui_q.put_nowait({"event": event, **data})  
        except queue.Full:  
            pass  # UI отстаёт — не блокируем DSP  
  
# ---------------------------------------------------------------------------  
# UI (Tkinter, только главный поток)  
# ---------------------------------------------------------------------------  
class WaterfallUI:  
    LANE_H = 22  
  
    def __init__(self, ui_q):  
        self.ui_q = ui_q  
        self.root = tk.Tk()  
        self.root.title("RX monitor 300–3000 Hz")  
        self.wf = tk.Canvas(self.root, width=config.WF_W,  
                            height=config.WF_H, bg='black')  
        self.wf.pack()  
        self.lanes = tk.Text(self.root, width=110, height=config.MAX_LANES,  
                             bg='black', fg='lightgreen',  
                             font=('Consolas', 10))  
        self.lanes.pack()  
        self.wf_img = tk.PhotoImage(width=config.WF_W, height=config.WF_H)  
        self.wf.create_image(0, 0, image=self.wf_img, anchor='nw')  
        # кольцевая матрица водопада без np.roll всего массива  
        self.wf_data = np.zeros((config.WF_H, config.WF_W), dtype=np.uint8)  
        self.wf_row = 0  
  
    def push_spectrum(self, sp):  
        hzb = config.FS / config.FFT_N  
        i0, i1 = int(config.BAND_LO / hzb), int(config.BAND_HI / hzb)  
        row = np.clip((sp[i0:i1] + 90) * 2.5, 0, 255)  
        row = np.interp(np.linspace(0, len(row) - 1, config.WF_W),  
                        np.arange(len(row)), row).astype(np.uint8)  
        self.wf_row = (self.wf_row + 1) % config.WF_H  
        self.wf_data[self.wf_row] = row  
        # временный рендер до этапа 10 (PIL.ImageTk): построчный put  
        hexrow = '{' + ' '.join(  
            f'#{v:02x}{v:02x}{v:02x}' for v in row) + '}'  
        self.wf_img.put(hexrow, to=(0, self.wf_row))  
  
    def update_lanes(self, tracks):  
        self.lanes.delete('1.0', 'end')  
        for tid, f, bw, snr, mode, state, text in tracks[:config.MAX_LANES]:  
            self.lanes.insert('end',  
                f"#{tid:<3} {(mode or '...'):<4} {f:>7.1f} Hz "  
                f"bw{bw:>5.0f} {snr:>5.1f} dB {state:<9} {text}\n")  
  
    def poll(self):  
        try:  
            while True:  
                ev = self.ui_q.get_nowait()  
                if ev["event"] == "frame":  
                    if ev["spectrum"] is not None:  
                        self.push_spectrum(ev["spectrum"])  
                    self.update_lanes(ev["tracks"])  
        except queue.Empty:  
            pass  
        self.root.after(config.UI_TICK_MS, self.poll)  
  
# ---------------------------------------------------------------------------  
def main():  
    ap = argparse.ArgumentParser()  
    ap.add_argument('--wav', help='wav 16 кГц вместо звуковой карты')  
    ap.add_argument('--device', type=int, default=None)  
    args = ap.parse_args()  
  
    ui_q = queue.Queue(maxsize=config.UI_QUEUE_SIZE)  
    src = AudioSource(wav=args.wav, device=args.device)  
    worker = DspWorker(src, ui_q)  
    ui = WaterfallUI(ui_q)  
  
    src.start()  
    worker.start()  
    ui.root.after(config.UI_TICK_MS, ui.poll)  
    try:  
        ui.root.mainloop()  
    finally:  
        worker._stop_event.set()  
        src.stop()  
        logger.stop()  
  
if __name__ == "__main__":  
    main()  