#!/usr/bin/env python3  
# JTTY_receiver.py — точка входа.  
# Потоки: audio producer -> queue -> DSP Worker -> UI event queue -> Tkinter.  
import queue, threading, argparse      
import sys, time      
import numpy as np    
import tkinter as tk    
from tkinter import filedialog    
import traceback      

import config  
from diagnostics import logger  
from audio.audio_source import AudioSource, list_input_devices, AUDIO_EOF    
import tkinter.ttk as ttk  
from scanner.scanner import Scanner  
from tracking.signal_manager import SignalManager  
from decoders.cw_decoder import CwDecoder  
from decoders.rtty_decoder import RttyDecoder  
from decoders.jtty_decoder import JttyDecoder      
from decoders.jtty_async import JttyAsyncDecoder   # сканерный путь — worker-поток    
from decoders.jtty_probe_manager import JttyProbeManager      

# ---------------------------------------------------------------------------  
# Русский регистр JTTY: TEXT5-атом 'XXXX — апостроф = маркер,  
# 4 символа транслита (таблица gen_jtty_wav_ru.py / refs/jtty/jtty_design.md).  
# Рендер только на отображение: сырой текст декодеров не меняется.  
# Необратимые пары -> более частая буква: E->Е, I->И, X->Ш, "->Ь.  
# ---------------------------------------------------------------------------  
RUS_MARK = "'"  
RU_REV_MAP = {  
    'A': 'А', 'B': 'Б', 'W': 'В', 'G': 'Г', 'D': 'Д', 'E': 'Е',  
    'V': 'Ж', 'Z': 'З', 'I': 'И', 'K': 'К', 'L': 'Л', 'M': 'М',  
    'N': 'Н', 'O': 'О', 'P': 'П', 'R': 'Р', 'S': 'С', 'T': 'Т',  
    'U': 'У', 'F': 'Ф', 'H': 'Х', 'C': 'Ц', '4': 'Ч', 'X': 'Ш',  
    '"': 'Ь', 'Y': 'Ы', '&': 'Э', 'J': 'Ю', 'Q': 'Я',  
}  
  
def render_ru(text):  
    """Транслит 'XXXX-атомов -> кириллица. Работает на потоке текста:  
    маркер ' включает русский регистр на следующие 4 символа."""  
    out, i, n = [], 0, len(text)  
    while i < n:  
        if text[i] == RUS_MARK:  
            j = i + 1  
            while j < n and j < i + 5 and text[j] != RUS_MARK:  
                out.append(RU_REV_MAP.get(text[j], text[j]))  
                j += 1  
            i = j                      # маркер и до 4 символов consumed  
        else:  
            out.append(text[i])  
            i += 1  
    # Паддинг атомов неотличим от реальных пробелов — схлопываем  
    # подряд идущие пробелы в один (намеренные двойные пробелы  
    # в JTTY-тексте практически не встречаются).  
    return ' '.join(''.join(out).split())  

def make_jtty_decoder(f0):      
    """Фабрика JTTY-декодера по config.JTTY_ENGINE."""      
    if getattr(config, 'JTTY_ENGINE', 'goertzel') == 'fft':      
        from decoders.jtty_stream import JttyStreamDecoder      
        return JttyStreamDecoder(f0_hz=f0)      
    return JttyDecoder(f0)      
  
# ---------------------------------------------------------------------------  
# Классификация — временная эвристика до этапа 9 (signal_analyzer + sync probe)  
# ---------------------------------------------------------------------------  
def classify(track, sp):  
    if track.snr_db < config.CLASSIFY_MIN_SNR:  
        return None  
    if track.bandwidth_hz < config.CW_MAX_BW:  
        return 'CW'  
    if track.bandwidth_hz > config.RTTY_MIN_BW:  
        return 'RTTY'  
    return 'JTTY'          # полоса между CW и RTTY — 4-FSK ~94 Гц  
  
def make_decoder(track):  
    if track.mode == 'CW':  
        return CwDecoder(track.peak_hz)  
    if track.mode == 'RTTY':  
        # временно: стандартный shift 170 вокруг несущей; этап 9 даст точные тоны  
        return RttyDecoder(track.peak_hz + config.RTTY_SHIFT / 2,  
                           track.peak_hz - config.RTTY_SHIFT / 2,  
                           rus=getattr(config, 'RTTY_RUS', False))  
    if track.mode == 'JTTY':    
        # f0 = нижний тон = центр - 1.5*шаг (4 тона, шаг 31.25 Гц)    
        return make_jtty_decoder(getattr(track, 'center_hz', track.peak_hz)    
                                 - 1.5 * config.JTTY_TONE_STEP)    
    return None  

class _EofSource:    
    """Источник-заглушка после EOF файла: read() всегда None.    
    Живёт до set_source() из UI (кнопка ОТКРЫТЬ / выбор устройства)."""    
    def start(self):    
        pass    
    def stop(self):    
        pass    
    def read(self, timeout=0.2):    
        time.sleep(timeout)   # не крутим цикл вхолостую    
        return None    

# ---------------------------------------------------------------------------  
# DSP Worker — единственный поток обработки (GIL-friendly, план V2 этап 11)  
# ---------------------------------------------------------------------------  
class DspWorker(threading.Thread):  
    def __init__(self, src, ui_q):  
        super().__init__(daemon=True)  
        self.src, self.ui_q = src, ui_q  
        self.scanner = Scanner()  
        self.manager = SignalManager()  
        self._stop_event = threading.Event()  
        # shared ring buffer: абсолютная индексация по sample_start,  
        # разрывы (потерянные блоки) сохраняются как незаписанные области  
        from audio.ring_buffer import RingBuffer  
        self.ring = RingBuffer(int(config.FS *  
                                 getattr(config, 'RING_BUFFER_S', 30)))  
        self._classified = set()  
        self._jtty_tracks = set()      # треки с назначенными пробниками  
        self._jtty_decoders = {}       # track_id -> JttyDecoder (7D)    
        self._jtty_orphans = {}        # track_id -> (dec, f0, text, lost_s)    
        self._jtty_texts = {}          # track_id -> последний текст декодера    
        # band-сканер: f0 -> [dec, text, last_seen_s, closed_at]    
        self._scan_decoders = {}      
        self._scan_visible = []        # heartbeat частот от сканера      
        self._scan_last_hit = {}       # f -> t_abs последнего hit (heartbeat)
        self._scan_closed = {}         # f0 -> now_s закрытия (SCAN_RECREATE_S)  
        self._band_scanner = None    
        self._next_scan_s = 0.0        # время следующего снимка для сканера    
        if getattr(config, 'JTTY_BAND_SCAN', False) and \
                not getattr(config, 'FIXED_MODE', False):    
            from scanner.jtty_band_scanner import JttyBandScanner
            self._band_scanner = JttyBandScanner()   # in_q/res_q внутри
            self._band_scanner.start()
        # CW band-сканер: f0 -> [dec, text, last_seen_s]
        self._cw_scanner = None
        self._cw_decoders = {}
        self._cw_last_hit = {}         # f -> last_activity (abs samples)
        self._cw_suppress = {}         # f -> expiry_s: грейс suppression
                                       # после CW_DECODE_CLOSE
        self._cw_ghosts = {}           # f0 -> [text, expiry_s]: lane
                                       # «догорает» после CW_DECODE_CLOSE
        self._jtty_ghosts = {}         # f0 -> [text, expiry_s]: то же для JTTY
        if getattr(config, 'CW_BAND_SCAN', False) and \
                not getattr(config, 'FIXED_MODE', False):    
            from scanner.cw_band_scanner import CwBandScanner    
            self._cw_scanner = CwBandScanner()    
            self._cw_scanner.start()    
        self.fixed_dec = None    
        self.fixed_text = ''    
        self._pending_src = None      
        self._pending_dec_f0 = None   # f0 ручного декодера из UI (клик)      
        self._now_s = 0.0             # текущее время потока (sample_start/FS)    
        # JTTY probe manager — только в AUTO_DETECT; в FIXED_MODE  
        # пробники не нужны (один канал, без трекера)  
        self.probe_mgr = None if getattr(config, 'FIXED_MODE', False) \
            else JttyProbeManager()  
        if getattr(config, 'FIXED_MODE', False):  
            mode = getattr(config, 'FIXED_DECODE', 'CW')  
            if mode == 'RTTY':  
                self.fixed_dec = RttyDecoder(  
                    getattr(config, 'FIXED_MARK',  
                            config.FIXED_FREQ + config.RTTY_SHIFT / 2),  
                    getattr(config, 'FIXED_SPACE',  
                            config.FIXED_FREQ - config.RTTY_SHIFT / 2),  
                    rus=getattr(config, 'RTTY_RUS', False))  
            elif mode == 'JTTY':    
                # f0 = нижний тон; центр 1000 -> f0 = 953.125 Гц    
                self.fixed_dec = make_jtty_decoder(    
                    getattr(config, 'FIXED_JTTY_F0',    
                            config.FIXED_FREQ - 1.5 * config.JTTY_TONE_STEP))    
            else:  
                self.fixed_dec = CwDecoder(config.FIXED_FREQ)  
  
    def set_source(self, src):    
        """Подменить источник (вызывается из UI-потока).    
        Открытие — ленивое, в run(): UI не блокируется на драйвере."""    
        self._pending_src = src    
    
    def set_manual_decoder(self, f0_hz):    
        """Создать JTTY-декодер на частоте f0 (клик по спектроскопу).    
        Вызывается из UI-потока; создание — в run(), владение как у    
        сканерных декодеров."""    
        self._pending_dec_f0 = float(f0_hz)    
  
    def _apply_pending_src(self):  
        src = getattr(self, '_pending_src', None)  
        if src is None:  
            return  
        self._pending_src = None  
        old, self.src = self.src, src  
        try:  
            old.stop()  
        except Exception:  
            pass  
        try:  
            src.start()  
            logger.emit("AUDIO_OPENED")  
        except Exception as e:  
            logger.emit("AUDIO_ERROR", level="ERROR", error=str(e))  
        self.scanner = Scanner()  
        self.manager = SignalManager()  
        self._classified.clear()  
        self._jtty_tracks.clear()  
        self.fixed_text = ''  
        if self.probe_mgr is not None:  
            self.probe_mgr.close()              # закрыть все декодеры слотов  
            self.probe_mgr = JttyProbeManager() # чистое состояние  
        for dec in self._jtty_decoders.values():  
            dec.close()  
        self._jtty_decoders.clear()  
        for dec, f0, txt, lost_s in self._jtty_orphans.values():    
            dec.close()    
        self._jtty_orphans.clear()    
        self._jtty_texts.clear()    
        for rec in self._scan_decoders.values():    
            rec[0].close()    
        self._scan_decoders.clear()  
        self._scan_visible = []  
        self._scan_last_hit = {}  
        self._scan_closed = {}  
        self._next_scan_s = 0.0  
        # перезапуск сканер-процесса: старый буфер/история hits не валидны  
        if self._band_scanner is not None:      
            self._band_scanner.stop()      
            from scanner.jtty_band_scanner import JttyBandScanner      
            self._band_scanner = JttyBandScanner()      
            self._band_scanner.start()      
            # новый процесс — пустой suppressed; CW-декодеры ниже    
            # очищаются, так что список пуст, но отправляем для    
            # консистентности контракта    
            self._band_scanner.set_suppressed([])      
        self._cw_suppress.clear()          
        self._cw_ghosts.clear()          
        self._jtty_ghosts.clear()        
        self._cw_decoders.clear()       # CwDecoder без close() — просто дроп        
        self._cw_last_hit.clear()      
        if self._cw_scanner is not None:    
            self._cw_scanner.stop()    
            from scanner.cw_band_scanner import CwBandScanner    
            self._cw_scanner = CwBandScanner()    
            self._cw_scanner.start()    

    def _apply_pending_dec(self):    
        """Создать декодер по клику UI. Дедуп по SCAN_F_TOL — повторный    
        клик рядом с живым декодером не плодит дубль."""    
        f0 = getattr(self, '_pending_dec_f0', None)    
        if f0 is None:    
            return    
        self._pending_dec_f0 = None    
        f_tol = getattr(config, 'SCAN_F_TOL', 40.0)    
        dup = any(abs(f0 - f0s) < f_tol for f0s in self._scan_decoders)    
        dup = dup or any(    
            abs(f0 - getattr(d, 'f0', getattr(d, 'f0_hz', 0.0))) < f_tol    
            for d in self._jtty_decoders.values())    
        if dup:    
            logger.emit("JTTY_MANUAL_DECODE_SKIP", f0=round(f0, 1),    
                        reason='dup')    
            return    
        total = len(self._jtty_decoders) + len(self._scan_decoders)      
        if total >= getattr(config, 'MAX_JTTY_DECODERS', 3):      
            # приоритет ручного: вытесняем самый старый scan-декодер      
            # (rec[4] != 'manual'); если все manual — отказ      
            victim = None      
            for vf, vrec in self._scan_decoders.items():      
                if len(vrec) < 5 or vrec[4] != 'manual':      
                    if victim is None or vrec[2] < \
                            self._scan_decoders[victim][2]:      
                        victim = vf      
            if victim is None:      
                logger.emit("JTTY_MANUAL_DECODE_SKIP", f0=round(f0, 1),      
                            reason='decoder_budget')      
                return      
            vrec = self._scan_decoders.pop(victim)      
            vrec[0].close()      
            if vrec[1]:      
                self._jtty_ghosts[victim] = [      
                    vrec[1], getattr(self, '_now_s', 0.0) +      
                    getattr(config, 'CW_GHOST_S', 60.0)]      
            logger.emit("JTTY_SCAN_DECODE_CLOSE",      
                        f0=round(victim, 2), reason='evicted_by_manual')      
        dec = JttyAsyncDecoder(f0)          
        # backlog: клик по живому сигналу — декодер получает хвост      
        # кольца и захватывает текущий кадр, а не ждёт следующий      
        self._feed_backlog(dec, int(self._now_s * config.FS))      
        # та же шкала, что у heartbeat: sample_start/FS (обновляется в цикле);        
        # rec[4]='manual' — защита от вытеснения другим кликом      
        self._scan_decoders[f0] = [dec, '',      
                                 getattr(self, '_now_s', 0.0), 0.0, 'manual']        
        logger.emit("JTTY_MANUAL_DECODE_START", f0=round(f0, 2))        

    def _feed_backlog(self, dec, upto_abs):  
        """Подать хвост ring-буфера в новый декодер: сигнал начался  
        до старта декодера (скан + confirm занимают секунды), без  
        backlog первый кадр всегда теряется.  
        upto_abs — абсолютный индекс текущего блока (sample_start)."""  
        back_s = getattr(config, 'SCAN_BACKLOG_S', 4.0)  
        n = int(back_s * config.FS)  
        start = max(0, int(upto_abs) - n)  
        data = self.ring.read(start, int(upto_abs) - start)  
        if data is None:  
            logger.emit("JTTY_BACKLOG_MISS",  
                        f0=round(getattr(dec, 'f0', 0.0), 1))  
            return  
        # Кормим крупными кусками (~1 с), а не по BLOCK: декодеру    
        # всё равно, какими порциями приходят сэмплы, а прожевать    
        # backlog надо быстрее живого потока — иначе пока жуём    
        # историю по 64 мс, живые блоки копятся и рвут кадры.    
        chunk = int(getattr(config, 'BACKLOG_CHUNK_S', 1.0) * config.FS)    
        for off in range(0, len(data), chunk):    
            dec.process(data[off:off + chunk])    

    def _push_cw_suppression(self):  
        """Отправить в JTTY-сканер список подавленных частот:  
        живые CW-декодеры + частоты в грейс-периоде после close."""  
        if self._band_scanner is None:  
            return  
        now = time.time()  
        # вычистить истёкшие грейс-записи  
        self._cw_suppress = {f: exp for f, exp in self._cw_suppress.items()  
                             if now < exp}  
        freqs = list(self._cw_decoders.keys()) + list(self._cw_suppress.keys())  
        self._band_scanner.set_suppressed(freqs)  

    def run(self):  
        import traceback  
        try:  
            self.src.start()                    # открытие входа — в DSP-потоке  
            logger.emit("AUDIO_OPENED")  
        except Exception as e:  
            logger.emit("AUDIO_ERROR", level="ERROR", error=str(e))  
        while not self._stop_event.is_set():  
            try:  
                self._apply_pending_src()       # подмена источника из UI    
                self._apply_pending_dec()       # ручной декодер из UI    
                blk = self.src.read()        
                if blk is AUDIO_EOF:        
                    logger.emit("DSP_WAV_EOF")        
                    # дочитать накопленное во всех живых CW-декодерах —        
                    # иначе последний символ файла теряется        
                    for rec in self._cw_decoders.values():        
                        try:        
                            rec[1] = (rec[1] + rec[0].flush())[-4096:]        
                        except Exception:        
                            pass        
                    try:      
                        self.src.stop()      
                    except Exception:      
                        pass      
                    self.src = _EofSource()   # idle: read()->None до подмены      
                    continue        
                if blk is None:    
                    continue    
                t_blk0 = time.monotonic()        # диагностика: длит. блока      
                brk = self._brk = getattr(self, '_brk', None) or {}    
                samples = blk.samples            # AudioBlock -> float32[BLOCK]      
                self.ring.write_at(blk.sample_start, samples)      
                _t = time.monotonic()    
                cands = self.scanner.feed(samples)    
                sp = self.scanner.get_spectrum()    
                brk['scanner'] = brk.get('scanner', 0.0) + \
                    (time.monotonic() - _t) * 1000    
  
                if self.fixed_dec is not None:  
                    # FIXED_MODE: один канал, без трекера и классификации  
                    try:  
                        self.fixed_text = (self.fixed_text +  
                                           self.fixed_dec.process(samples))[-4096:]  
                    except Exception as e:  
                        logger.emit("DECODER_ERROR", level="ERROR",  
                                    mode=getattr(config, 'FIXED_DECODE', 'CW'),  
                                    details=repr(e))  
                    self._emit("frame", spectrum=sp, tracks=[(  
                        0, float(config.FIXED_FREQ), 0.0, 0.0,  
                        getattr(config, 'FIXED_DECODE', 'CW'), 'active',  
                        self.fixed_text[-60:])])  
                    continue  
  
                now_s = blk.sample_start / config.FS   # единая шкала      
                self._now_s = now_s   # для _apply_pending_dec: метка старта      
                # --- band-сканер: потоковая подача блоков. Окно истории      
                # и триггер скана — внутри scan-процесса (вариант 2):    
                # скан стартует сразу, как только набралось минимальное    
                # окно, без привязки к таймеру DSP.    
                if self._band_scanner is not None or \
                        self._cw_scanner is not None:  
                    pkt = {'type': 'block',  
                           't_abs': np.int64(blk.sample_start),  
                           'iwave': (samples * 32767).astype(np.int16)}  
                    if self._band_scanner is not None:  
                        try:  
                            self._band_scanner.in_q.put_nowait(pkt)  
                        except queue.Full:  
                            self._scan_drops = getattr(  
                                self, '_scan_drops', 0) + 1  
                            logger.emit("JTTY_SCAN_DROP",  
                                        drops=self._scan_drops)  
                    if self._cw_scanner is not None:  
                        try:  
                            self._cw_scanner.in_q.put_nowait(pkt)  
                        except queue.Full:  
                            self._cw_drops = getattr(  
                                self, '_cw_drops', 0) + 1  
                            logger.emit("CW_SCAN_DROP",  
                                        drops=self._cw_drops)  
                tracks = []        
                if getattr(config, 'JTTY_TRACKER', True):      
                    _t = time.monotonic()    
                    tracks = self.manager.update(cands)      
                    brk['tracker'] = brk.get('tracker', 0.0) + \
                        (time.monotonic() - _t) * 1000    
                    live = {t.id for t in tracks}    
                    self._classified &= live    
                    # TRACK_LOST: освободить пробники умерших JTTY-треков    
                    for tid in self._jtty_tracks - live:    
                        self.probe_mgr.release_track(tid)    
                    self._jtty_tracks &= live    
                    grace_s = getattr(config, 'JTTY_DECODER_GRACE_S', 15.0)    
                    for tid in set(self._jtty_decoders) - live:    
                        # grace period: декодер живёт ещё JTTY_DECODER_GRACE_S,    
                        # ждём пересоздания трека рядом по частоте    
                        dec = self._jtty_decoders.pop(tid)    
                        tr = next((t for t in tracks if t.id == tid), None)    
                        self._jtty_orphans[tid] = (    
                            dec, getattr(dec, 'f0', 0.0),    
                            self._jtty_texts.get(tid, ''), now_s)    
                        logger.emit("JTTY_DECODER_ORPHAN", track_id=tid)    
                    # истёкшие orphans закрываем    
                    for tid, (dec, f0, txt, lost_s) in \
                            list(self._jtty_orphans.items()):    
                        if now_s - lost_s > grace_s:    
                            dec.close()    
                            del self._jtty_orphans[tid]    
                            self._jtty_texts.pop(tid, None)    
                            logger.emit("JTTY_DECODER_CLOSE", track_id=tid,    
                                        reason='grace_expired')    
                    for t in tracks:    
                        if t.decoder is None and t.id not in self._classified:    
                            mode = classify(t, sp)    
                            if mode:    
                                t.mode = mode    
                                # JTTY-пробники: на JTTY-треки И на RTTY-треки    
                                # в узкой полосе — classify() по bandwidth    
                                # не различает JTTY ~94 Гц и узкий RTTY;    
                                # sync-confirm отсеет ложные кандидаты    
                                jtty_probe_bw = getattr(config,    
                                                        'JTTY_PROBE_MAX_BW', 150.0)    
                                if mode == 'JTTY' or \
                                        (mode == 'RTTY' and    
                                         t.bandwidth_hz < jtty_probe_bw):    
                                    # сетка пробников вокруг пика трека;    
                                    # полный декодер — после sync_confirmed (7D)    
                                    # PROBE_JTTY_F0_STEPS — список смещений f0, Гц    
                                    steps = getattr(config,    
                                                    'LIVE_JTTY_F0_STEPS',    
                                                    [-8, 0, 8])    
                                    f0c = getattr(t, 'center_hz',    
                                                  t.peak_hz) \
                                        - 1.5 * config.JTTY_TONE_STEP    
                                    # бонус JTTY-классифицированным трекам при    
                                    # вытеснении: реальный сигнал (bw ~94 Гц)    
                                    # проигрывает шуму по SNR — бонус выравнивает    
                                    eff_snr = t.snr_db + (    
                                        getattr(config,    
                                                'JTTY_PRIORITY_BONUS_DB', 10.0)    
                                        if mode == 'JTTY' else 0.0)    
                                    for df in steps:        
                                        self.probe_mgr.assign(        
                                            t.id, f0c + df, now_s,        
                                            snr=eff_snr)        
                                    self._jtty_tracks.add(t.id)    
                                if mode != 'JTTY' and not getattr(    
                                        config, 'JTTY_ONLY', False):    
                                    t.decoder = make_decoder(t)   # CW/RTTY    
                                logger.emit("TRACK_CLASSIFIED",    
                                            track_id=t.id, mode=mode,    
                                            bw=round(t.bandwidth_hz, 1),    
                                            snr=round(t.snr_db, 1))    
                                self._classified.add(t.id)    
                        if t.decoder is not None:      
                            try:      
                                _t = time.monotonic()    
                                t.text = (t.text +      
                                          t.decoder.process(samples))[-4096:]      
                                brk['track_dec'] = brk.get('track_dec', 0.0) + \
                                    (time.monotonic() - _t) * 1000    
                                if t.id in self._jtty_decoders:    
                                    self._jtty_texts[t.id] = t.text    
                            except Exception as e:    
                                logger.emit("DECODER_ERROR", level="ERROR",    
                                            track_id=t.id, mode=t.mode,    
                                            details=repr(e))    
    
                    # пробники получают каждый блок; sync_confirmed ->    
                    # полный декодер на f0_initial (7D), дедуп по треку    
                    _t = time.monotonic()    
                    _probe_cands = self.probe_mgr.feed(    
                        samples, blk.sample_start, now_s)    
                    brk['probes'] = brk.get('probes', 0.0) + \
                        (time.monotonic() - _t) * 1000    
                    for cand in _probe_cands:      
                        logger.emit("JTTY_SYNC_CONFIRMED", **cand)    
                        tid = cand['track_id']    
                        if tid in self._jtty_decoders:    
                            continue            # декодер на трек уже запущен    
                        if len(self._jtty_decoders) >= getattr(    
                                config, 'MAX_JTTY_DECODERS', 3):    
                            logger.emit("JTTY_DECODE_SKIP", track_id=tid,    
                                        reason='decoder_budget')    
                            continue    
                        tr = next((t for t in tracks if t.id == tid), None)    
                        if tr is None:    
                            continue            # трек умер    
                        if tr.decoder is not None:    
                            # sync-confirm сильнее классификации по bw:    
                            # заменяем RTTY-декодер на JTTY    
                            if hasattr(tr.decoder, 'close'):    
                                tr.decoder.close()    
                            logger.emit("JTTY_DECODER_REPLACE",    
                                        track_id=tid, old_mode=tr.mode)    
                        # переиспользовать orphan-декодер, если f0 близко —    
                        # текст и состояние AFC сохраняются    
                        reused = None    
                        for otid, (odec, of0, otext, _) in \
                                list(self._jtty_orphans.items()):    
                            if abs(cand['f0_initial'] - of0) < 40.0:    
                                reused = (otid, odec, otext)    
                                break    
                        if reused is not None:    
                            otid, dec, otext = reused    
                            del self._jtty_orphans[otid]    
                            tr.text = otext     # продолжаем текст    
                            logger.emit("JTTY_DECODER_RESUME",    
                                        track_id=tid, from_track=otid)    
                        else:      
                            dec = make_jtty_decoder(cand['f0_initial'])      
                            logger.emit("JTTY_DECODE_START", track_id=tid,      
                                        f0=round(cand['f0_initial'], 2),      
                                        engine=getattr(config, 'JTTY_ENGINE',      
                                                       'goertzel'))      
                        tr.decoder = dec        # общий цикл кормит process()    
                        tr.mode = 'JTTY'    
                        self._jtty_decoders[tid] = dec    

                # --- band-сканер: события confirmed/visible ---    
                if (self._band_scanner is not None  
                        and not self._band_scanner.is_alive()):  
                    logger.emit("JTTY_SCAN_ERR", level="ERROR",  
                                err='scanner process died')  
                    self._band_scanner.stop()   # закрыть очереди, join  
                    self._band_scanner = None   # не спамим каждый блок  
                
                if self._band_scanner is not None:  
                    while True:  
                        try:  
                            msg = self._band_scanner.res_q.get_nowait()  
                        except queue.Empty:  
                            break  
                        if msg[0] == 'error':    
                            logger.emit("JTTY_SCAN_ERR", level="ERROR",    
                                        err=msg[1])    
                            continue    
                        if msg[0] == 'metric':      
                            # ('metric', scan_ms, n_hits, n_confirmed) или    
                            # ('metric', {'scan_ms':..., 'n_hits':...})    
                            m = msg[1]    
                            if isinstance(m, dict):    
                                logger.emit("JTTY_SCAN_METRIC", **m)    
                            else:    
                                logger.emit("JTTY_SCAN_METRIC",    
                                            scan_ms=round(m, 1),    
                                            n_hits=msg[2], n_conf=msg[3])    
                            continue      
                        if msg[0] != 'scan_result' or len(msg) != 4:    
                            logger.emit("JTTY_SCAN_ERR", level="ERROR",  
                                        err=f'unknown msg {msg[0]!r}')  
                            continue  
                        _, confirmed, vis, _last_hit = msg    
                        # heartbeat: [(f, last_hit_abs), ...] — per-frequency    
                        self._scan_visible = [f for f, _ in vis]    
                        self._scan_last_hit = {f: t for f, t in vis}    
                        # singles: n_hits==1 — одиночный hit вне решётки    
                        # периодичности (непериодический сигнал);    
                        # confirmed: n_hits >= SCAN_MIN_HITS на решётке    
                        min_hits = getattr(config, 'SCAN_MIN_HITS', 3)    
                        for f_med, n_hits, _t0, pk in confirmed:    
                            if n_hits < min_hits:    
                                logger.emit("JTTY_SCAN_SINGLE",    
                                            f=round(f_med, 2),    
                                            pk=round(pk, 1))    
                            else:    
                                logger.emit("JTTY_SCAN_CONFIRMED",    
                                            f=round(f_med, 2), hits=n_hits,    
                                            pk=round(pk, 1))    
                        for f_med, n_hits, _t0, pk in confirmed:      
                            # вето CW-сканера: CW-несущая внутри полосы    
                            # JTTY (f_med..f_med+94 Гц) — это CW-сигнал,    
                            # а не 4-FSK. Порог 100 Гц: f_med — нижний    
                            # тон, несущая CW может быть до ~94 Гц выше    
                            cw_veto = any(    
                                abs(f_med - f_cw) < 100.0    
                                for f_cw in self._cw_decoders)    
                            if cw_veto:    
                                logger.emit("JTTY_SCAN_VETO",    
                                            f=round(f_med, 1),    
                                            reason='cw_confirmed')    
                                continue    
                            # дедуп: живой декодер на близкой f0 (сканерный,    
                            # трековый или orphan) — не плодим второй    
                            dup = any(abs(f_med - f0s) < 40.0    
                                      for f0s in self._scan_decoders)    
                            dup = dup or any(    
                                abs(f_med - getattr(d, 'f0',    
                                        getattr(d, 'f0_hz', 0.0))) < 40.0    
                                for d in self._jtty_decoders.values())    
                            dup = dup or any(  
                                abs(f_med - of0) < 40.0  
                                for _, of0, _, _  
                                in self._jtty_orphans.values())  
                            if dup:  
                                continue  
                            # пересоздание после close разрешено: CONFIRMED    
                            # означает, что сигнал снова на решётке —    
                            # декодер нужен немедленно, а не через 60 с    
                            total = (len(self._jtty_decoders) +  
                                     len(self._scan_decoders))  
                            if total >= getattr(config,  
                                                'MAX_JTTY_DECODERS', 3):  
                                logger.emit("JTTY_DECODE_SKIP",  
                                            f=round(f_med, 1),  
                                            reason='decoder_budget')  
                                continue  
                            # сканер даёт f_med с точностью ~0.4 Гц —        
                            # ограничение гёрцеля (±15 Гц) не играет.        
                            # Асинхронная обёртка: process() O(1) в DSP,        
                            # декод в worker-потоке — декодеры не мешают        
                            # друг другу и не рвут текст на сильных сигналах    
                            dec = JttyAsyncDecoder(f_med)            
                            # backlog: сигнал начался до confirm —      
                            # подаём хвост кольца, иначе первый кадр      
                            # (а у одиночной посылки — единственный)      
                            # теряется      
                            self._feed_backlog(dec, blk.sample_start)      
                            # сигнал вернулся: продолжаем текст из ghost    
                            ghost = self._jtty_ghosts.pop(f_med, None)    
                            old_txt = ghost[0] if ghost else ''    
                            kind = 'single' if n_hits < min_hits \
                                else 'confirmed'    
                            self._scan_decoders[f_med] = [dec, old_txt,        
                                                          now_s, 0.0, 'scan']            
                            logger.emit("JTTY_SCAN_DECODE_START",    
                                        f0=round(f_med, 2), hits=n_hits,    
                                        kind=kind)    
                            
                # --- CW band-сканер: живость процесса + события ---  
                if (self._cw_scanner is not None  
                        and not self._cw_scanner.is_alive()):  
                    logger.emit("CW_SCAN_ERR", level="ERROR",  
                                err='scanner process died')  
                    self._cw_scanner.stop()  
                    self._cw_scanner = None  
  
                if self._cw_scanner is not None:  
                    while True:  
                        try:  
                            msg = self._cw_scanner.res_q.get_nowait()  
                        except queue.Empty:  
                            break  
                        if msg[0] == 'error':  
                            logger.emit("CW_SCAN_ERR", level="ERROR",  
                                        err=msg[1])  
                            continue  
                        if msg[0] == 'metric':  
                            logger.emit("CW_SCAN_METRIC", **msg[1])  
                            continue  
                        if msg[0] != 'scan_result' or len(msg) != 4:  
                            logger.emit("CW_SCAN_ERR", level="ERROR",  
                                        err=f'unknown msg {msg[0]!r}')  
                            continue  
                        _, confirmed, vis, _last_hit = msg  
                        # vis: dict {freq: last_activity_abs_samples}  
                        self._cw_last_hit = {  
                            f: t / config.FS for f, t in vis.items()}  
                        for item in confirmed:    
                            f_c, q = item[0], item[2]    
                            dup = any(abs(f_c - f0s) < 20.0    
                                      for f0s in self._cw_decoders)    
                            if dup:    
                                continue    
                            logger.emit("CW_SCAN_CONFIRMED",    
                                        f=round(f_c, 2), q=round(q, 3))    
                            if len(self._cw_decoders) >= getattr(  
                                    config, 'MAX_CW_DECODERS', 3):  
                                logger.emit("CW_DECODE_SKIP",  
                                            f=round(f_c, 1),  
                                            reason='decoder_budget')  
                                continue  
                            dec = CwDecoder(f_c)          
                            # сигнал вернулся: продолжаем текст из ghost —    
                            # иначе lane стартует с пустой строки    
                            old_txt = ''    
                            for gf in [g for g in self._cw_ghosts    
                                       if abs(g - f_c) < 20.0]:    
                                old_txt = self._cw_ghosts.pop(gf)[0]    
                                break    
                            # rec[3] = q подтверждения сканера (0..1) —          
                            # оценка достоверности декода для lane          
                            self._cw_decoders[f_c] = [dec, old_txt, now_s, q]  
                            logger.emit("CW_DECODE_START",
                                        f=round(f_c, 2), q=round(q, 3))
                            # suppression: JTTY-сканер не трекает hits
                            # в полосе ±100 Гц вокруг CW-несущей;
                            # частота уходит из грейса — её покрывает
                            # живой декодер
                            self._cw_suppress.pop(f_c, None)
                            self._push_cw_suppression()
                            # сигнал вернулся — ghost не нужен
                            for gf in [g for g in self._cw_ghosts
                                       if abs(g - f_c) < 20.0]:
                                del self._cw_ghosts[gf]
  
                # кормление сканерных декодеров + heartbeat + close
                for f0, rec in list(self._scan_decoders.items()):
                    dec = rec[0]
                    try:
                        _t = time.monotonic()
                        rec[1] = (rec[1] + dec.process(samples))[-4096:]
                        brk['jtty_scan'] = brk.get('jtty_scan', 0.0) + \
                            (time.monotonic() - _t) * 1000
                    except Exception as e:
                        logger.emit("DECODER_ERROR", level="ERROR",
                                    mode='JTTY_SCAN', details=repr(e))
                    # живём, пока сканер видит hits на этой частоте —
                    # last_hit_abs свежий (в пределах SCAN_LOST_S)    
                    hit_t = max((t for f, t in self._scan_last_hit.items()      
                                 if abs(f0 - f) < 40.0), default=0.0)      
                    # пауза передачи != потеря сигнала: hits приходят    
                    # только когда маяк передаёт. Закрываем только если    
                    # сканер видел hits недавно, но на нашей частоте их    
                    # нет — т.е. сигнал реально ушёл, а не просто молчит    
                    lost_s = getattr(config, 'SCAN_LOST_S', 30.0)      
                    any_hit = max(self._scan_last_hit.values(), default=0.0)      
                    if (now_s - max(hit_t, rec[2]) > lost_s        
                            and now_s - any_hit < lost_s):        
                        dec.close()        
                        del self._scan_decoders[f0]            
                        logger.emit("JTTY_SCAN_DECODE_CLOSE",          
                                    f0=round(f0, 2), reason='lost')          
                        # ghost-lane: текст догорает, как у CW    
                        if rec[1]:    
                            self._jtty_ghosts[f0] = [    
                                rec[1],    
                                now_s + getattr(config, 'CW_GHOST_S', 60.0)]    
                        continue      
                    # auto-close по неактивности: ни hits, ни текста за      
                    # JTTY_NOACT_S — декодер на пустой частоте (ручной      
                    # клик мимо сигнала) не живёт вечно      
                    noact_s = getattr(config, 'JTTY_NOACT_S', 60.0)      
                    if (hit_t == 0.0 and not rec[1]      
                            and now_s - rec[2] > noact_s):      
                        dec.close()      
                        del self._scan_decoders[f0]      
                        logger.emit("JTTY_SCAN_DECODE_CLOSE",      
                                    f0=round(f0, 2), reason='no_activity')      
  
                # кормление CW-декодеров + heartbeat + close  
                cw_lost_s = getattr(config, 'CW_SCAN_LOST_S', 30.0)  
                for f0, rec in list(self._cw_decoders.items()):    
                    try:    
                        _t = time.monotonic()    
                        rec[1] = (rec[1] +    
                                  rec[0].process(samples))[-4096:]    
                        brk['cw'] = brk.get('cw', 0.0) + \
                            (time.monotonic() - _t) * 1000    
                    except Exception as e:  
                        logger.emit("DECODER_ERROR", level="ERROR",  
                                    mode='CW_SCAN', details=repr(e))  
                    hit_t = max((t for f, t in self._cw_last_hit.items()  
                                 if abs(f0 - f) < 20.0), default=0.0)  
                    rec[2] = max(rec[2], hit_t)    
                    # как у JTTY: закрываем только если сканер видел    
                    # hits недавно, но на нашей частоте их нет —    
                    # пауза передачи != потеря сигнала    
                    any_hit = max(self._cw_last_hit.values(), default=0.0)    
                    if (now_s - rec[2] > cw_lost_s        
                            and now_s - any_hit < cw_lost_s):        
                        # дочитать накопленное: закрыть тон и последний        
                        # символ — иначе хвост текста теряется при close        
                        try:        
                            rec[1] = (rec[1] + rec[0].flush())[-4096:]        
                        except Exception:        
                            pass        
                        del self._cw_decoders[f0]            
                        logger.emit("CW_DECODE_CLOSE",            
                                    f0=round(f0, 2), reason='lost')            
                        # ghost-lane: полоса остаётся в UI ещё          
                        # CW_GHOST_S с замороженным текстом          
                        self._cw_ghosts[f0] = [          
                            rec[1],          
                            now_s + getattr(config, 'CW_GHOST_S', 60.0)]           
                        # грейс-период: частота остаётся подавленной      
                        # ещё ~30 с — JTTY-сканер не подтверждает      
                        # «хвост» умершего CW-сигнала      
                        self._cw_suppress[f0] = time.time() + getattr(      
                            config, 'CW_SUPPRESS_GRACE_S', 30.0)      
                        self._push_cw_suppression()      
  
                lanes = [(t.id, t.peak_hz, t.bandwidth_hz, t.snr_db,        
                          t.mode or '?', t.state, t.text[-60:])      
                         for t in tracks[:config.MAX_LANES]]      
                # сканерные JTTY-декодеры — псевдо-треки, id -1..-99;        
                # f0 = нижний тон, bw = 4 тона * 31.25 Гц;        
                # snr = last_snr последнего декодированного кадра        
                for k, (f0, rec) in enumerate(          
                        self._scan_decoders.items()):          
                    snr = getattr(rec[0], 'last_snr', None)    
                    if snr is None:    
                        snr = getattr(getattr(rec[0], '_dec', None),    
                                      'last_snr', 0.0) or 0.0      
                    lanes.append((-(1 + k), f0,          
                                  4 * config.JTTY_TONE_STEP, snr,          
                                  'JTTY', 'scan', rec[1][-60:]))          
                # сканерные CW-декодеры — псевдо-треки, id -100..-199;
                # snr-поле = q подтверждения сканера (0..1, не дБ)
                for k, (f0, rec) in enumerate(
                        self._cw_decoders.items()):
                    lanes.append((-(100 + k), f0, 30.0,
                                  rec[3] if len(rec) > 3 else 0.0,
                                  'CW', 'scan', rec[1][-60:]))
                # ghost-lanes: закрытые CW-декодеры «догорают» —
                # полоса и последний текст видны ещё CW_GHOST_S
                for k, (f0, (txt, exp)) in enumerate(
                        list(self._cw_ghosts.items())):
                    if now_s >= exp:
                        del self._cw_ghosts[f0]
                        continue
                    lanes.append((-(200 + k), f0, 30.0, 0.0,
                                  'CW', 'lost', txt[-60:]))
                # то же для JTTY: id -300..-399, bw = 4 тона
                for k, (f0, (txt, exp)) in enumerate(          
                        list(self._jtty_ghosts.items())):
                    if now_s >= exp:
                        del self._jtty_ghosts[f0]
                        continue
                    lanes.append((-(300 + k), f0,
                                  4 * config.JTTY_TONE_STEP, 0.0,
                                  'JTTY', 'lost', txt[-60:]))
                # стабильный порядок: треки по id, псевдо-lanes по f0 —
                # иначе enumerate-id сдвигаются при open/close декодеров
                # и строки прыгают по окну
                lanes.sort(key=lambda l: (l[0] >= 0, l[1]))
                self._emit("frame", spectrum=sp,
                           tracks=lanes[:config.MAX_LANES])
                # --- диагностика производительности ---    
                blk_ms = (time.monotonic() - t_blk0) * 1000    
                if blk_ms > 50:                  # блок 64 мс — >50 мс плохо
                    logger.emit("DSP_SLOW", level="WARNING",
                                ms=round(blk_ms, 1))    
                self._qsize_t = getattr(self, '_qsize_t', 0.0)
                if now_s - self._qsize_t > 5.0:  # раз в 5 с
                    self._qsize_t = now_s
                    if brk:
                        logger.emit("DSP_BREAKDOWN",
                                    **{k: round(v, 1)
                                       for k, v in brk.items()})
                        brk.clear()
                    # истёкшие грейс-записи suppression — переотправить      
                    if any(time.time() >= exp      
                           for exp in self._cw_suppress.values()):      
                        self._push_cw_suppression()      
                    for f0, rec in self._scan_decoders.items():      
                        q = getattr(rec[0], '_in_q', None)      
                        if q is not None:      
                            logger.emit("JTTY_DEC_QSIZE",      
                                        f0=round(f0, 1), qsize=q.qsize())      
                    for tid, d in self._jtty_decoders.items():    
                        q = getattr(d, '_in_q', None)    
                        if q is not None:    
                            logger.emit("JTTY_DEC_QSIZE",    
                                        track_id=tid, qsize=q.qsize())    
            except Exception:    
                logger.emit("DSP_ERROR", level="ERROR",  
                            details=traceback.format_exc())  
  
    def _emit(self, event, **data):  
        try:  
            self.ui_q.put_nowait({"event": event, **data})  
        except queue.Full:  
            pass  # UI отстаёт — не блокируем DSP  
  
# ---------------------------------------------------------------------------  
# UI — только потребляет события из ui_q, DSP не трогает  
# ---------------------------------------------------------------------------  
class WaterfallUI:  
    def __init__(self, ui_q):  
        self.ui_q = ui_q  
        self.root = tk.Tk()    
        self.root.title("JTTY Receiver")    
        self.root.resizable(False, False)   # фиксированный размер окна    
        self.worker = None          # назначается из main()  
  
        # --- выбор аудиовхода ---  
        top = tk.Frame(self.root)  
        top.pack(fill='x')  
        tk.Label(top, text="Вход:").pack(side='left')  
        self.devices = list_input_devices()   # [(index, name), ...]  
        names = [n for i, n in self.devices]  
        self.dev_var = tk.StringVar(value=names[0] if names else "")  
        self.dev_box = ttk.Combobox(top, textvariable=self.dev_var,  
                                    values=names, state='readonly', width=50)  
        self.dev_box.pack(side='left', fill='x', expand=True)    
        if names:    
            self.dev_box.current(0)    
        self.dev_box.bind('<<ComboboxSelected>>', self.on_device)    
        tk.Button(top, text='ОТКРЫТЬ',    
                  command=self.on_open_wav).pack(side='left', padx=4)    
  
        # --- спектроскоп (линия текущего спектра) ---  
        self.spec_h = 160  
        self.spec_cv = tk.Canvas(self.root, width=config.WF_W,    
                                 height=self.spec_h, bg='black')    
        self.spec_cv.pack()    
        self.spec_cv.bind('<Button-1>', self.on_spec_click)
        self._spec_hold = None   # per-bin peak-hold для послесвечения
        for f in range(500, config.BAND_HI, 500):   # частотная сетка  
            x = (f - config.BAND_LO) / (config.BAND_HI - config.BAND_LO) * config.WF_W  
            self.spec_cv.create_line(x, 0, x, self.spec_h, fill='#333333')  
            self.spec_cv.create_text(x + 2, 6, text=str(f), anchor='nw',  
                                     fill='#666666', font=('Consolas', 7))  
  
        # --- водопад ---    
        self.cv = tk.Canvas(self.root, width=config.WF_W, height=config.WF_H,        
                            bg='black', highlightthickness=0)        
        self.cv.pack(fill='x')        
        self.cv.bind('<Button-1>', self.on_spec_click)   # клик -> декодер    
  
        # --- регулировки уровня отображения (под водопадом) ---    
        adj = tk.Frame(self.root)    
        adj.pack(fill='x')    
        self.floor_var = tk.DoubleVar(value=getattr(config, 'WF_FLOOR_DB', -80))    
        self.range_var = tk.DoubleVar(value=getattr(config, 'WF_RANGE_DB', 60))    
        tk.Label(adj, text='Floor').pack(side='left')    
        tk.Scale(adj, variable=self.floor_var, from_=-120, to=0,    
                 orient='horizontal', length=200, resolution=1).pack(side='left')    
        tk.Label(adj, text='Range').pack(side='left')    
        tk.Scale(adj, variable=self.range_var, from_=20, to=120,    
                 orient='horizontal', length=200, resolution=1).pack(side='left')    
  
        self.lanes = tk.Text(self.root, width=110, height=config.MAX_LANES,    
                             bg='black', fg='lightgreen', font=('Consolas', 9))    
        self.lanes.pack()      
        # ширина окна = ширина текстового поля (110 chars Consolas 9)      
        self.root.update_idletasks()      
        w = self.lanes.winfo_reqwidth() + 4   # +бордюры      
        self.root.geometry(f"{w}x{self.root.winfo_reqheight()}")      
        # единственная картинка водопада — создаётся один раз, дальше itemconfig    
        self.wf_img = tk.PhotoImage(width=config.WF_W, height=config.WF_H)    
        self._wf_item = self.cv.create_image(0, 0, anchor='nw',    
                                             image=self.wf_img)    
        # кольцевая матрица водопада: пишем по wf_row, без np.roll всей матрицы  
        self.wf_data = np.zeros((config.WF_H, config.WF_W), dtype=np.uint8)  
        self.wf_row = 0  
        # PPM P6: PhotoImage принимает бинарные данные — в ~100 раз быстрее put()  
        self._wf_ppm_hdr = (f"P6 {config.WF_W} {config.WF_H} 255 "  
                            .encode('ascii'))  
        # палитра из config.WF_PALETTE: [(порог 0-255, (R,G,B)), ...]  
        stops = getattr(config, 'WF_PALETTE', [  
            (0,   (0, 0, 0)),  
            (64,  (0, 0, 128)),  
            (128, (0, 128, 255)),  
            (170, (0, 200, 0)),  
            (220, (255, 255, 0)),  
            (255, (255, 0, 0))])  
        xs = np.arange(256)  
        self._wf_lut = np.stack([  
            np.interp(xs, [s for s, _ in stops], [c[i] for _, c in stops])  
            for i in range(3)], axis=-1).astype(np.uint8)   # (256,3)  
  
    def push_spectrum(self, sp):  
        lo = int(config.BAND_LO / config.FS * config.FFT_N)  
        hi = int(config.BAND_HI / config.FS * config.FFT_N)  
        band = sp[lo:hi]  
        if len(band) == 0:  
            return  
        floor = self.floor_var.get()  
        rng = self.range_var.get()  
        v = np.clip((band - floor) / rng * 255, 0, 255).astype(np.uint8)  
        row = np.interp(np.linspace(0, len(v) - 1, config.WF_W),  
                        np.arange(len(v)), v).astype(np.uint8)  
        self.wf_data[self.wf_row] = row  
        self.wf_row = (self.wf_row + 1) % config.WF_H  
        # рендер каждый N-й кадр — PPM дешёвый, но UI-тик всё равно ограничен  
        self._wf_skip = (getattr(self, '_wf_skip', 0) + 1) % \
            getattr(config, 'WF_RENDER_EVERY', 2)  
        if self._wf_skip:  
            return  
        img = np.concatenate((self.wf_data[:self.wf_row][::-1],    
                              self.wf_data[self.wf_row:][::-1]))    
        # цветная палитра через LUT -> бинарный PPM одним tobytes()  
        rgb = self._wf_lut[img]  
        self.wf_img = tk.PhotoImage(data=self._wf_ppm_hdr + rgb.tobytes())  
        self.cv.itemconfig(self._wf_item, image=self.wf_img)  

    def draw_scope(self, sp):  
        """Линия спектра над водопадом + частоты двух пиков."""  
        lo = int(config.BAND_LO / config.FS * config.FFT_N)  
        hi = int(config.BAND_HI / config.FS * config.FFT_N)  
        band = sp[lo:hi]  
        if len(band) == 0:  
            return  
        floor = self.floor_var.get()  
        rng = self.range_var.get()  
        v = np.clip((band - floor) / rng, 0, 1)    
        xs = np.linspace(0, config.WF_W, len(v))    
  
        # --- послесвечение: per-bin max с затуханием ~1.5 дБ/кадр ---    
        # (как в af_panel.py RP2040_audio_dsp: тёмно-зелёная линия ПОД живой)    
        decay_db = getattr(config, 'SPEC_HOLD_DECAY_DB', 1.5)    
        if self._spec_hold is None or len(self._spec_hold) != len(band):    
            self._spec_hold = np.full(len(band), floor)    
        self._spec_hold = np.maximum(band, self._spec_hold - decay_db)    
        vh = np.clip((self._spec_hold - floor) / rng, 0, 1)    
        ys_h = self.spec_h - vh * (self.spec_h - 4)    
        pts_h = np.empty(len(vh) * 2)    
        pts_h[0::2], pts_h[1::2] = xs, ys_h    
  
        ys = self.spec_h - v * (self.spec_h - 4)    
        pts = np.empty(len(v) * 2)    
        pts[0::2], pts[1::2] = xs, ys    
        self.spec_cv.delete('trace')    
        self.spec_cv.create_line(*pts_h.tolist(), fill='#0a5a0a',    
                                 tags='trace')          # послесвечение    
        self.spec_cv.create_line(*pts.tolist(), fill='lime',    
                                 tags='trace')          # живая линия поверх    
  
        # --- два сильнейших пика: частоты текстом + метки ---  
        bin_hz = config.FS / config.FFT_N  
        min_sep = int(100 / bin_hz)          # пики не ближе 100 Гц друг к другу  
        work = band.copy()  
        peaks = []  
        for _ in range(2):  
            i = int(np.argmax(work))  
            if band[i] < floor + 6:          # пик должен быть над шумом  
                break  
            f_hz = (lo + i) * bin_hz  
            peaks.append((f_hz, band[i]))  
            a, b = max(0, i - min_sep), min(len(work), i + min_sep)  
            work[a:b] = -1e9                 # вырезаем окрестность найденного  
        for f_hz, lvl in peaks:  
            x = (f_hz - config.BAND_LO) / (config.BAND_HI - config.BAND_LO) * config.WF_W  
            self.spec_cv.create_line(x, 0, x, self.spec_h,  
                                     fill='#884400', tags='trace')  
            self.spec_cv.create_text(x + 3, self.spec_h - 10,  
                                     text=f"{f_hz:.0f}", anchor='sw',  
                                     fill='orange', font=('Consolas', 8),  
                                     tags='trace')  

    def draw_bands(self, tracks):  
        """Границы полосы каждого декодера на спектроскопе:  
        f0±bw/2 — сплошные, f0 — пунктир. tracks: (tid,f,bw,snr,mode,state,text)."""  
        self.spec_cv.delete('band')  
        span = config.BAND_HI - config.BAND_LO  
        for tid, f, bw, snr, mode, state, text in tracks:  
            if not f or bw <= 0:  
                continue  
            if tid < 0:                          # сканерный псевдо-трек:  
                if mode == 'CW':                 # f = несущая (центр)  
                    f_lo, f_hi = f - bw / 2, f + bw / 2  
                else:                            # JTTY: f = нижний тон f0  
                    f_lo, f_hi = f, f + bw  
            else:                                # трековый: f = peak_hz (центр)  
                f_lo, f_hi = f - bw / 2, f + bw / 2  
            x0 = (f_lo - config.BAND_LO) / span * config.WF_W  
            x1 = (f_hi - config.BAND_LO) / span * config.WF_W  
            xc = (x0 + x1) / 2  
            self.spec_cv.create_line(x0, 0, x0, self.spec_h,  
                                     fill='cyan', tags='band')  
            self.spec_cv.create_line(x1, 0, x1, self.spec_h,  
                                     fill='cyan', tags='band')  
            self.spec_cv.create_line(xc, 0, xc, self.spec_h,  
                                     fill='#008888', dash=(2, 2), tags='band')  
            # подпись полосы: f0 + state (вверху, чтобы не пересекаться    
            # с оранжевыми метками пиков сканера внизу); чёрная подложка —    
            # cyan-граница и водопад не сливаются с текстом    
            lbl = f"{f_lo:.0f} {state}" if tid < 0 and mode != 'CW' \
                  else f"{f:.0f} {state}"    
            tid_txt = self.spec_cv.create_text(    
                x0 + 3, 2, text=lbl, anchor='nw', fill='cyan',    
                font=('Consolas', 8), tags='band')    
            bb = self.spec_cv.bbox(tid_txt)    
            if bb:    
                rect = self.spec_cv.create_rectangle(    
                    bb[0] - 1, bb[1] - 1, bb[2] + 1, bb[3] + 1,    
                    fill='black', outline='', tags='band')    
                self.spec_cv.tag_lower(rect, tid_txt)    

    def on_device(self, _ev):  
        """Переключение аудиовхода на лету."""  
        sel = self.dev_box.current()  
        if sel < 0 or self.worker is None:  
            return  
        idx = self.devices[sel][0]  
        try:  
            self.worker.set_source(AudioSource(device=idx))  
            logger.emit("AUDIO_SOURCE", device=idx,  
                        name=self.devices[sel][1])  
        except Exception as e:  
            logger.emit("AUDIO_ERROR", error=str(e))  

    def on_open_wav(self):    
        """Загрузить WAV-файл на проигрывание и декод."""    
        if self.worker is None:    
            return    
        path = filedialog.askopenfilename(    
            title='Открыть WAV',    
            filetypes=[('WAV files', '*.wav'), ('All files', '*.*')])    
        if not path:    
            return    
        try:    
            self.worker.set_source(AudioSource(wav=path))    
            logger.emit("AUDIO_SOURCE", wav=path)    
        except Exception as e:    
            logger.emit("AUDIO_ERROR", error=str(e))    

    def on_spec_click(self, ev):    
        """Клик по спектроскопу -> ручной JTTY-декодер на этой частоте."""    
        if self.worker is None:    
            return    
        span = config.BAND_HI - config.BAND_LO    
        f = config.BAND_LO + ev.x / config.WF_W * span    
        # f0 = нижний тон: клик по центру полосы -> f0 = f - 1.5*шаг    
        f0 = f - 1.5 * config.JTTY_TONE_STEP    
        self.worker.set_manual_decoder(f0)    
        logger.emit("UI_SPEC_CLICK", f=round(f, 1), f0=round(f0, 1))    

    def update_lanes(self, tracks):    
        width = int(self.lanes['width'])    
        out = []    
        for tid, f, bw, snr, mode, state, text in tracks[:config.MAX_LANES]:        
            if tid < 0 and mode == 'CW':        
                qual = f"q{snr:5.2f}"          # качество confirm, не дБ        
            else:        
                qual = f"{snr:5.1f}dB"        
            line = (f"#{tid:<4} {f:7.1f} Hz  bw {bw:4.0f}  {qual:<7} "        
                    f"{mode or '?':<5} {state:<9} | ")        
            avail = width - len(line)      
            if avail > 0:      
                shown = text or ''      
                if mode == 'JTTY' and getattr(config, 'JTTY_RU_RENDER', True):      
                    shown = render_ru(shown)      
                line += shown[-avail:]   # хвост текста — свежие символы справа      
            out.append(line[:width] + '\n')    
        lines = ''.join(out)    
        if lines != getattr(self, '_lanes_cache', None):    
            self._lanes_cache = lines    
            self.lanes.delete('1.0', 'end')    
            self.lanes.insert('end', lines)    
  
    def poll(self):    
        try:    
            while True:    
                ev = self.ui_q.get_nowait()    
                if ev["event"] == "frame":      
                    if ev["spectrum"] is not None:      
                        self.push_spectrum(ev["spectrum"])      
                        self.draw_scope(ev["spectrum"])      
                    self.update_lanes(ev["tracks"])      
                    self.draw_bands(ev["tracks"])   # границы полос декодеров    
        except queue.Empty:    
            pass    
        except Exception:    
            logger.emit("UI_ERROR", level="ERROR",    
                        details=traceback.format_exc())    
        finally:  
            # worker вышел по WAV_EOF — останавливаем mainloop,  
            # иначе процесс висит на пустом UI  
            if (self.worker is not None  
                    and not self.worker.is_alive()):  
                self.root.quit()  
            else:  
                self.root.after(config.UI_TICK_MS, self.poll)  
  
# ---------------------------------------------------------------------------  
def main():  
    ap = argparse.ArgumentParser()  
    ap.add_argument('--wav', help='wav 16 кГц вместо звуковой карты')  
    ap.add_argument('--device', type=int, default=None)  
    args = ap.parse_args()  
  
    # молчаливые падения потоков -> stderr с traceback  
    def _thread_hook(args):  
        print(f'THREAD {args.thread.name}: '  
              f'{args.exc_type.__name__}: {args.exc_value}',  
              file=sys.stderr)  
        traceback.print_exception(args.exc_type, args.exc_value,  
                                  args.exc_traceback)  
    threading.excepthook = _thread_hook  
  
    # faulthandler отключён — при подозрении на зависание включать    
    # вручную: faulthandler.dump_traceback_later(60.0)     
  
    ui_q = queue.Queue(maxsize=config.UI_QUEUE_SIZE)      
    src = AudioSource(wav=args.wav, device=args.device)      
    worker = DspWorker(src, ui_q)      
    
    # прогрев numba-JIT: первый feed() компилирует @njit-функции —    
    # делаем это до старта DSP-потока, иначе компиляция съест    
    # аудиоблоки и даст всплеск AUDIO_DROP    
    # прогрев декодера, который реально работает в сканерном пути      
    _w = JttyAsyncDecoder(getattr(config, 'FIXED_JTTY_F0', 953.125))      
    _w.process(np.zeros(config.FS * 2, dtype=np.float32))      
    _w.close()      
    # прогрев Numba-NMS сканера: первая компиляция ~1-2 с — до старта    
    # потоков, иначе первый цикл сканирования съест интервал    
    ui = WaterfallUI(ui_q)  
    ui.worker = worker  
    if args.device is not None:                     # предвыбор из --device  
        for k, (i, n) in enumerate(ui.devices):  
            if i == args.device:  
                ui.dev_box.current(k)  
                break  
  
    worker.start()  
    ui.root.after(config.UI_TICK_MS, ui.poll)  
    try:  
        ui.root.mainloop()  
    finally:    
        worker._stop_event.set()    
        worker.src.stop()    
        worker.join(timeout=3.0)      # дождаться выхода DSP-цикла —    
                                      # иначе декодеры закроются из-под    
                                      # работающего process()    
        if worker.fixed_dec is not None and hasattr(worker.fixed_dec, 'close'):    
            worker.fixed_dec.close()    
        if worker.probe_mgr is not None:  
            worker.probe_mgr.close()  
        for dec in worker._jtty_decoders.values():  
            dec.close()  
        for dec, f0, txt, lost_s in worker._jtty_orphans.values():    
            dec.close()    
        if worker._band_scanner is not None:    
            worker._band_scanner.stop()   # poison pill + terminate + join    
        if worker._cw_scanner is not None:  
            worker._cw_scanner.stop()  
        for rec in worker._scan_decoders.values():    
            rec[0].close()    
        worker._cw_decoders.clear()   # CwDecoder без close()  
        logger.stop()    
  
if __name__ == "__main__":  
    import multiprocessing as mp  
    mp.freeze_support()          # обязательно для spawn на Windows  
    main()  