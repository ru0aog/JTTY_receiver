# decoders/cw_decoder.py — CW-декодер.  
# Тракт по refs/fldigi/cw.cxx: mix на ноль -> LPF -> огибающая ->  
# детектор тон/пауза с гистерезисом -> адаптивный тайминг dit -> Морзе.  
import numpy as np  
import config  
from decoders.morse import decode as morse_decode  
  
  
class CwDecoder:  
    """Узкополосный CW-канал на частоте peak_hz трека.  
  
    process(block) -> str: декодированный текст.  
    freq_offset — оценка смещения для AFC-петли SignalManager.  
    """  
  
    def __init__(self, freq_hz, input_rate=config.FS):  
        self.fs = input_rate  
        self.freq = float(freq_hz)  
        self.freq_offset = 0.0  
  
        # --- mix на ноль ---  
        self._phase = 0.0  
        self._dphase = 2.0 * np.pi * self.freq / self.fs  
  
        # --- LPF: однополюсный IIR на комплексную огибающую ---  
        # полоса ~ 2*baud эквивалентна ~50 Гц для 20 WPM  
        bw = getattr(config, 'CW_CHAN_BW', 50.0)  
        self._lp_a = np.exp(-2.0 * np.pi * bw / self.fs)  
        self._lp = 0.0j  
  
        # --- детектор тон/пауза ---  
        self._env = 0.0  
        self._noise = 1e-6          # трекер фона (квантиль-подобный)  
        self._sig = 1e-6            # трекер уровня сигнала  
        self._on = False  
  
        # --- тайминг (адаптивный, в отсчётах) ---  
        self._dit = self.fs * 60.0 / (getattr(config, 'CW_WPM', 20.0) * 1000.0)  
        self._dit_min = self._dit * 0.5  
        self._dit_max = self._dit * 2.0  
  
        self._on_cnt = 0            # длительность текущего тона  
        self._off_cnt = 0           # длительность текущей паузы  
        self._pattern = ''          # накопленные dit/dah символа  
  
    # ------------------------------------------------------------------  
    def _envelope(self, x):  
        """mix -> LPF -> |.| : огибающая тона на self.freq."""  
        n = len(x)  
        ph = self._phase + self._dphase * np.arange(n)  
        self._phase = (self._phase + self._dphase * n) % (2.0 * np.pi)  
        bb = x * np.exp(-1j * ph)  
        # однополюсный IIR по комплексной огибающей  
        out = np.empty(n)  
        lp = self._lp  
        a = self._lp_a  
        for i in range(n):  
            lp = a * lp + (1.0 - a) * bb[i]  
            out[i] = abs(lp)  
        self._lp = lp  
        return out  
  
    # ------------------------------------------------------------------  
    def _adapt_dit(self, dur):  
        """Уточнение длительности dit по коротким элементам."""  
        if self._dit_min <= dur <= self._dit_max:  
            self._dit = 0.9 * self._dit + 0.1 * dur  
  
    def _emit_element(self, dur):  
        """Тон закончился: классифицировать dit/dah."""  
        if dur < self._dit * 0.5:  
            return                    # слишком короткий — игл  
        if dur < self._dit * 1.8:  
            self._pattern += '.'  
            self._adapt_dit(dur)  
        else:  
            self._pattern += '-'  
            self._adapt_dit(dur / 3.0)  
  
    def _emit_gap(self, dur):  
        """Пауза: межэлементная / межсимвольная / межсловная."""  
        if dur >= self._dit * 2.5 and self._pattern:  
            ch = morse_decode(self._pattern)  
            self._pattern = ''  
            if dur >= self._dit * 5.0:  
                return ch + ' '  
            return ch  
        return ''  
  
    # ------------------------------------------------------------------  
    def process(self, block):  
        x = np.asarray(block.samples, dtype=np.float32)  
        env = self._envelope(x)  
        text = ''  
  
        for e in env:  
            # трекеры уровней: сигнал — быстрый вверх/медленный вниз,  
            # шум — медленный вверх/быстрый вниз  
            if e > self._sig:  
                self._sig += 0.05 * (e - self._sig)  
            else:  
                self._sig += 0.002 * (e - self._sig)  
            if e < self._noise:  
                self._noise += 0.05 * (e - self._noise)  
            else:  
                self._noise += 0.002 * (e - self._noise)  
  
            # гистерезис: пороги вкл/выкл между шумом и сигналом  
            mid = self._noise + 0.5 * (self._sig - self._noise)  
            if not self._on:  
                if e > mid + 0.1 * (self._sig - self._noise):  
                    self._on = True  
                    text += self._emit_gap(self._off_cnt)  
                    self._on_cnt = 1  
                    self._off_cnt = 0  
                else:  
                    self._off_cnt += 1  
            else:  
                if e < mid - 0.1 * (self._sig - self._noise):  
                    self._on = False  
                    self._emit_element(self._on_cnt)  
                    self._off_cnt = 1  
                    self._on_cnt = 0  
                else:  
                    self._on_cnt += 1  
  
        # длинный тон без паузы — защита от залипания  
        if self._on_cnt > self._dit * 20:  
            self._on = False  
            self._emit_element(self._on_cnt)  
            self._on_cnt = 0  
            self._off_cnt = 1  
  
        return text  
    