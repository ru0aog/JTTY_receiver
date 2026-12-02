# decoders/jtty_scan_decoder.py — потоковый JTTY-декодер на базе  
# scanner/jtty_scan_lib.py: тот же sync-поиск (scan_chunk), что у  
# band-сканера, но в узком окне f0±ftol, t0±tol -> декод кадра -> AFC.  
# Интерфейс как у JttyDecoder: process(block)->str, close(), .f0, .text.  
import queue, threading  
import numpy as np  
from scipy.signal import resample_poly  
  
import config  
from diagnostics import logger  
from scanner.jtty_scan_lib import (FS6, NSS, DF2, SYNC_PERIOD,  
                                  ana64a, gen_syncwave, scan_chunk,  
                                  decode_frame)  
  
  
class JttyScanDecoder:  
    """f0_hz — центр полосы (f_med из CONFIRMED). Рабочий цикл:  
    блоки @16k -> resample 3/4 -> ana64a -> scan_chunk в окне  
    f0±ftol -> decode_frame -> текст. AFC: f0 += (f1 - f0)."""  
  
    def __init__(self, f0_hz, input_rate=None):  
        self.f0 = float(f0_hz)  
        self.text = ''  
        self.closed = False  
        self._in_q = queue.Queue(maxsize=64)   # ~4 с аудио запаса  
        self._out_q = queue.Queue()  
        self._stop = threading.Event()  
        self._worker = threading.Thread(target=self._work, daemon=True)  
        self._worker.start()  
        self._dropped = 0          # блоки, выкинутые drop-oldest в process()  
  
    # --- интерфейс как у JttyDecoder -------------------------------------  
    def process(self, block):  
        """Поставить блок в очередь worker'а, забрать свежий текст."""  
        try:  
            self._in_q.put_nowait(block)  
        except queue.Full:  
            try:  
                self._in_q.get_nowait()          # drop-oldest  
                self._in_q.put_nowait(block)  
                self._dropped += 1               # P0-3: считаем разрывы  
                logger.log('JTTY_DEC_DROP', {'f0': round(self.f0, 2)})  
            except queue.Empty:  
                pass  
        out = []  
        while True:  
            try:  
                out.append(self._out_q.get_nowait())  
            except queue.Empty:  
                break  
        return ''.join(out)  
  
    def set_lossless(self, on):  
        pass                                     # совместимость с DSP  
  
    def close(self):  
        self.closed = True  
        self._stop.set()  
        try:  
            self._in_q.put_nowait(None)  
        except queue.Full:  
            pass  
        self._worker.join(timeout=3.0)  
  
    # --- worker -----------------------------------------------------------  
    def _work(self):  
        fs_in = config.FS  
        chunk_s = 4.0                            # окно анализа @6k  
        n_chunk = int(chunk_s * FS6)             # 24000 сэмплов @6k  
        ftol = getattr(config, 'JTTY_SCAN_FTOL', 60.0)  
        tol_s = getattr(config, 'JTTY_SCAN_TTOL', 0.35)  
        frame_s = SYNC_PERIOD                    # 2.496 с — период кадров  
  
        csync = gen_syncwave()  
        buf16 = np.zeros(0, dtype=np.float64)    # P1: накопление @16k  
        buf12 = np.zeros(0, dtype=np.int16)      # накопление @12k  
        t_base = 0.0                             # абс. время buf12[0], с  
        next_frame_t = None                      # ожидаемое время кадра  
        last_frame_t = -1e9                      # P0-4: дедуп по абс. времени  
        seen_blocks = 0                          # P0-3: детект разрыва входа  
  
        while not self._stop.is_set():  
            try:  
                blk = self._in_q.get(timeout=0.5)  
            except queue.Empty:  
                continue  
            if blk is None:  
                break  
            seen_blocks += 1  
  
            # P0-3: разрыв входа (drop-oldest в process) — сброс состояния  
            if self._dropped:  
                gap = self._dropped  
                self._dropped = 0  
                buf16 = np.zeros(0, dtype=np.float64)  
                buf12 = np.zeros(0, dtype=np.int16)  
                next_frame_t = None  
                last_frame_t = -1e9  
                t_base += gap * len(blk) / fs_in   # время сдвинулось  
                logger.log('JTTY_DEC_GAP',  
                           {'f0': round(self.f0, 2), 'blocks': gap})  
                continue                            # блок после разрыва — новый старт  
  
            # P1: ресемплинг кусками по 4 блока (кратно 4 для 3/4)  
            buf16 = np.concatenate((buf16, np.asarray(blk, dtype=np.float64)))  
            if len(buf16) < 4 * 1024:  
                continue  
            n_use = (len(buf16) // 4) * 4  
            x12 = resample_poly(buf16[:n_use], 3, 4) * 32767.0  
            buf16 = buf16[n_use:]  
            buf12 = np.concatenate((buf12, np.clip(x12, -32768, 32767)  
                                    .astype(np.int16)))  
  
            # обрабатываем окна по chunk_s с hop = chunk_s/2  
            while len(buf12) >= 2 * n_chunk:  
                c0 = ana64a(buf12[:2 * n_chunk])  
                n_valid = n_chunk                  # валидна первая половина  
                ja = int(round((self.f0 - ftol) / DF2))  
                jb = int(round((self.f0 + ftol) / DF2))  
                hits = scan_chunk(c0, n_valid, csync, ja, jb)  
                for _spk, i0, j, pk in hits:  
                    # P0-2: только кандидаты с полным кадром (59 символов)  
                    if i0 + 59 * NSS > n_valid:  
                        continue  
                    t_hit = t_base + i0 / FS6  
                    if next_frame_t is not None and \
                            abs(t_hit - next_frame_t) > tol_s:  
                        continue                    # вне ожидаемой фазы  
                    res = decode_frame(c0, i0, j * DF2, n_valid)  
                    if res is None:  
                        continue  
                    frame_t = t_base + i0 / FS6  
                    # P0-4: дедуп по абсолютному времени кадра  
                    if abs(frame_t - last_frame_t) < frame_s * 0.5:  
                        continue  
                    last_frame_t = frame_t  
                    txt = res['text']  
                    self.text = (self.text + txt)[-4096:]  
                    self._out_q.put(txt)  
                    logger.log('JTTY_DECODE',  
                               {'f0': round(self.f0, 2), 'text': txt,  
                                'snr': round(res.get('snr', 0), 1)})  
                    # AFC: уточнённая частота из decode_frame  
                    df = res['f1'] - self.f0  
                    if abs(df) <= 5.0:              # анти-залипание  
                        self.f0 += df  
                    next_frame_t = frame_t + frame_s  
  
                # P0-1: ожидаемый кадр не найден — сдвигаем/сбрасываем фазу  
                if next_frame_t is not None:  
                    win_end = t_base + n_valid / FS6  
                    while next_frame_t is not None and \
                            next_frame_t < win_end - tol_s:  
                        next_frame_t += frame_s     # догоняем решётку  
                        if next_frame_t > win_end + 4 * frame_s:  
                            next_frame_t = None     # давно нет — полный поиск  
  
                # сдвиг окна: hop = chunk/2 (@6k) = n_chunk сэмплов @12k  
                buf12 = buf12[n_chunk:]  
                t_base += (n_chunk // 2) / FS6  