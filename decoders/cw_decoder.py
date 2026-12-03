# decoders/cw_decoder.py — CW-декодер.  
# Порт src/modes/cw_rx.cpp (RP2040_audio_dsp) — сам порт FLDigi cw.cxx.  
# Тракт: mix -> комплексный LPF 35 Гц (I/Q) -> |.| -> AGC -> гистерезис ->    
# тайминг -> Морзе. Когерентное накопление: фильтрация до детектора даёт    
# ~10*log10(80/35) ≈ 3.5 дБ за счёт полосы + выигрыш когерентности на    
# низком SNR (шум не выпрямляется детектором).    
import numpy as np  
import config  
from decoders.morse import MORSE  
  
# --- параметры тракта (из cw_rx.cpp) -----------------------------------------  
CW_LP_FC_HZ   = 35.0     # полоса канального LPF (когерентная, I/Q)  
                         # 35 Гц: фронт ~10 мс — для 20 WPM (dit 60 мс)  
                         # достаточно; ниже ~25 Гц точки начнут сливаться  
WIN_MS        = 5.0      # окно обработки огибающей, мс  
START_WPM     = 20       # стартовая оценка скорости  
SQUELCH_OPEN  = 6.0      # diff (сигнал-шум, дБ) для открытия сквелча  
SQUELCH_CLOSE = 3.0      # diff для закрытия (гистерезис)  
TONE_GUARD_S  = 2.0      # тон дольше — «залипшая» несущая, сброс трекинга  
SPIKE_MS      = 10.0     # элементы короче — всплески, не тон  
WORD_GAP_DOTS = 5        # пауза в N точек = пробел между словами  
  
  
class CwDecoder:  
    def __init__(self, f0, input_rate=config.FS):  
        self.fs = input_rate  
        self.f0 = f0  
        self._stuck = 0        # подряд срабатываний TONE_GUARD    
  
        # комплексный гетеродин: тон -> DC; фаза в радианах,    
        # непрерывна между блоками (mod fs в сэмплах давал скачок    
        # 2π·frac(f0) на каждом блоке при дробной f0)    
        self._phase = 0.0    
        self._dphase = 2 * np.pi * f0 / self.fs    
  
        # однополюсный LPF на комплексной базовой полосе (I/Q):    
        # фильтрация ДО детектора -> когерентное накопление тона,    
        # шум вне полосы ±35 Гц отфильтровывается до |.|    
        dt = 1.0 / self.fs    
        self._lp_a = dt / (dt + 1.0 / (2 * np.pi * CW_LP_FC_HZ))    
        self._lp_y = 0.0 + 0.0j    
  
        # окно 5 мс  
        self._win = max(1, int(self.fs * WIN_MS / 1000))  
        self._wpos = 0  
        self._wacc = 0.0  
  
        # AGC (нормализация уровня, как agc_peak/noise_floor в cw_rx)  
        self.agc_peak = 1e-6  
        self.noise_floor = 1e-6  
  
        # сквелч  
        self.squelch_open = False  
  
        # состояние ключа  
        self.key_down = False  
        self.tone_win = 0      # длительность тона в окнах  
        self.space_win = 0     # длительность паузы в окнах  
  
        # тайминг: two_dots — длительность двух точек в окнах  
        self.two_dots = int(2 * 1200 / START_WPM / WIN_MS)  # ~24 окна @20wpm  
        self._last_dit = 0     # длина последней точки (для пар dot->dash)  
        self._prev_was_dit = False  
  
        # сборка символа  
        self._elem = ''        # накопленные . и -  
        self._word_started = False  
  
    # ------------------------------------------------------------------  
    def _track_timing(self, dur_win):  
        """Обновить two_dots по парам dot->dash (как в cw_rx)."""  
        dot = self.two_dots / 2  
        if dur_win < 1.6 * dot:                    # точка  
            self._last_dit = dur_win  
            self._prev_was_dit = True  
        elif dur_win < 4.5 * dot:                  # тире  
            if self._prev_was_dit and self._last_dit > 0:  
                # пара точка+тире = 4 точки -> уточняем two_dots  
                est = (self._last_dit + dur_win) / 2  
                self.two_dots = int(0.7 * self.two_dots + 0.3 * est)  
                self.two_dots = max(4, min(self.two_dots, 200))  
            self._prev_was_dit = False  
        else:    
            # длиннее тире — залипание/мусор: пара dot->dash разорвана    
            self._prev_was_dit = False    
  
    def _end_element(self):  
        """Тон закончился: классифицировать элемент и добавить в _elem."""  
        dur = self.tone_win  
        self.tone_win = 0  
        if dur * WIN_MS < SPIKE_MS:                # всплеск — не элемент  
            return  
        if dur * WIN_MS > TONE_GUARD_S * 1000:     # залипшая несущая  
            self._elem = ''  
            self._prev_was_dit = False  
            return  
        self._track_timing(dur)  
        dot = self.two_dots / 2  
        self._elem += '.' if dur < 2 * dot else '-'  
        self._word_started = True  
  
    def _end_char(self):  
        """Пауза >= 3 точек: закрыть символ."""  
        if not self._elem:  
            return ''  
        ch = MORSE.get(self._elem, '<ERR>')  
        self._elem = ''  
        return ch  
  
    # ------------------------------------------------------------------  
    def process(self, block):  
        """block: float32 моно FS Гц -> декодированный текст (может быть '')."""  
        x = np.asarray(block, dtype=np.float32)  
        n = len(x)  
        # гетеродин с продолжением фазы между блоками    
        mix = np.exp(-1j * (self._phase + self._dphase * np.arange(n)))    
        self._phase = (self._phase + self._dphase * n) % (2 * np.pi)    
        bb = x * mix    
  
        out = []    
        for v in bb:    
            # LPF на I/Q -> модуль = когерентная огибающая    
            self._lp_y += self._lp_a * (v - self._lp_y)    
            self._wacc += abs(self._lp_y)    
            self._wpos += 1    
            if self._wpos < self._win:  
                continue  
            self._wpos = 0  
            env = self._wacc / self._win  
            self._wacc = 0.0  
  
            # --- AGC: пик и шумовой фон (как agc_peak/noise_floor) ---  
            if env > self.agc_peak:  
                self.agc_peak += 0.1 * (env - self.agc_peak)  
            else:  
                self.agc_peak += 0.002 * (env - self.agc_peak)  
            # фон обновляем только в паузах: иначе длинный тон    
            # подтягивает noise_floor вверх и diff_db проседает    
            if not self.key_down:    
                if env < self.noise_floor:    
                    self.noise_floor += 0.1 * (env - self.noise_floor)    
                else:    
                    self.noise_floor += 0.002 * (env - self.noise_floor)    
            self.agc_peak = max(self.agc_peak, 1e-6)  
            self.noise_floor = max(self.noise_floor, 1e-6)  
  
            # agc_peak/noise_floor — амплитуды -> 20*log10    
            diff_db = 20 * np.log10(self.agc_peak / self.noise_floor)    
  
            # --- сквелч с гистерезисом ---  
            if self.squelch_open:  
                if diff_db < SQUELCH_CLOSE:  
                    self.squelch_open = False  
            elif diff_db > SQUELCH_OPEN:  
                self.squelch_open = True  
            if not self.squelch_open:    
                # сквелч закрылся посреди тона — завершаем элемент,    
                # а не выбрасываем: иначе теряется последний dit/dah    
                if self.key_down:    
                    self.key_down = False    
                    self._end_element()    
                self.space_win = 0    
                continue    
  
            # --- нормализованная огибающая и гистерезис ключа ---  
            sig = (env - self.noise_floor) / (self.agc_peak - self.noise_floor)  
            self.sig_avg = sig  
            hi, lo = 0.6, 0.4                        # асимметричный гистерезис  
  
            if not self.key_down and sig > hi:  
                self.key_down = True  
                self.tone_win = 0  
                # пауза перед элементом -> конец символа/слова  
                dot = self.two_dots / 2  
                if self.space_win >= WORD_GAP_DOTS * dot and self._word_started:  
                    ch = self._end_char()  
                    if ch:  
                        out.append(ch)  
                    out.append(' ')  
                    self._word_started = False  
                elif self.space_win >= 3 * dot:  
                    ch = self._end_char()  
                    if ch:  
                        out.append(ch)  
                self.space_win = 0  
            elif self.key_down and sig < lo:  
                self.key_down = False  
                self._end_element()  
  
            if self.key_down:    
                self.tone_win += 1    
                if self.tone_win * WIN_MS > TONE_GUARD_S * 1000:    
                    # залипшая несущая — сброс; при повторах    
                    # поднимаем фон к пику -> сквелч закрывается    
                    self.key_down = False    
                    self._end_element()    
                    self._stuck += 1    
                    if self._stuck >= 3:    
                        self.noise_floor = self.agc_peak    
                        self.squelch_open = False    
                        self._stuck = 0    
            else:    
                self.space_win += 1    
                self._stuck = 0    
  
        return ''.join(out)

    def flush(self):    
        """Дочитать накопленное на EOF/close: закрыть тон и символ."""    
        out = ''    
        if self.key_down:    
            self.key_down = False    
            self._end_element()    
        ch = self._end_char()    
        if ch:    
            out += ch    
        return out    