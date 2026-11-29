# decoders/rtty_decoder.py — RTTY-декодер 45.45/170, ITA-2 + МТК-2.  
# Порт ядра RP2040_audio_dsp src/modes/rtty_rx.cpp (который сам — порт  
# fldigi rtty.cxx):  
#   x -> mix(mark)  -> boxcar(Tбит) -> env_m  
#     -> mix(space) -> boxcar(Tбит) -> env_s -> clipped ATC -> бит-автомат  
# AFC: dphi между boxcar-суммами на стробах битов, кламп, k=0.25.  
import numpy as np  
import config  
from decoders.baudot import BaudotDecoder  
  
# --- параметры (в config.py при необходимости переопределить) ---  
RTTY_BAUD       = getattr(config, 'RTTY_BAUD', 45.45)  
RTTY_SHIFT      = getattr(config, 'RTTY_SHIFT', 170.0)  
RTTY_STOP_BITS  = getattr(config, 'RTTY_STOP_BITS', 1.5)  
AFC_CLAMP_HZ    = getattr(config, 'RTTY_AFC_CLAMP_HZ', 22.7)  
AFC_GAIN        = getattr(config, 'RTTY_AFC_GAIN', 0.25)  
  
_IDLE, _START, _DATA, _STOP = 0, 1, 2, 3  
  
  
class RttyDecoder:  
    """Декодер одного RTTY-канала.  
    mark_hz/space_hz — частоты тонов (mark — верхний, как в rtty_rx.cpp).  
    input_rate — частота дискретизации входных блоков (контракт DecoderBase).  
    process(block) -> str: декодированные символы за блок."""  
  
    def __init__(self, mark_hz, space_hz, input_rate=config.FS, rus=False):  
        self.fs = input_rate  
        self.mark_hz = float(mark_hz)  
        self.space_hz = float(space_hz)  
        self.baud = RTTY_BAUD  
        self.bit_len = self.fs / self.baud          # отсчётов на бит  
        self.box_len = max(1, int(round(self.bit_len)))  
  
        # NCO для mark и space  
        self._ph_m = 0.0  
        self._ph_s = 0.0  
        self._dph_m = 2.0 * np.pi * self.mark_hz / self.fs  
        self._dph_s = 2.0 * np.pi * self.space_hz / self.fs  
  
        # boxcar-буферы (кольцевые суммы длиной bit_len)  
        self._bx_m = np.zeros(self.box_len, dtype=np.complex128)  
        self._bx_s = np.zeros(self.box_len, dtype=np.complex128)  
        self._bx_i = 0  
        self._sum_m = 0j  
        self._sum_s = 0j  
  
        # бит-автомат  
        self._state = _IDLE  
        self._bitpos = 0.0          # фаза внутри бита, отсчёты  
        self._nbits = 0  
        self._shiftreg = 0  
        self._prev_sym = 0j         # предыдущий строб для ATC/AFC  
  
        self.baudot = BaudotDecoder(rus=rus)  
        self.freq_offset = 0.0      # оценка смещения для AFC -> SignalManager  
  
    # ------------------------------------------------------------------  
    def _retune(self):  
        self._dph_m = 2.0 * np.pi * (self.mark_hz + self.freq_offset) / self.fs  
        self._dph_s = 2.0 * np.pi * (self.space_hz + self.freq_offset) / self.fs  
  
    def _boxcar(self, x_m, x_s):  
        """Один отсчёт через boxcar-фильтры mark/space -> (env_m, env_s, sym)."""  
        i = self._bx_i  
        self._sum_m += x_m - self._bx_m[i]  
        self._sum_s += x_s - self._bx_s[i]  
        self._bx_m[i] = x_m  
        self._bx_s[i] = x_s  
        self._bx_i = (i + 1) % self.box_len  
        env_m = abs(self._sum_m) / self.box_len  
        env_s = abs(self._sum_s) / self.box_len  
        return env_m, env_s, self._sum_m - self._sum_s  
  
    def _afc(self, sym):  
        """dphi между стробами -> поправка частоты (кламп, k=0.25)."""  
        dphi = np.angle(sym * np.conj(self._prev_sym))  
        df = dphi * self.baud / (2.0 * np.pi)  
        df = max(-AFC_CLAMP_HZ, min(AFC_CLAMP_HZ, df))  
        self.freq_offset = (1.0 - AFC_GAIN) * self.freq_offset + AFC_GAIN * df  
        self._retune()  
  
    def _bit(self, mark):  
        """Бит-автомат IDLE->START->DATA->STOP, LSB-first."""  
        if self._state == _IDLE:  
            if not mark:                       # старт-бит (space)  
                self._state = _DATA  
                self._nbits = 0  
                self._shiftreg = 0  
            return ''  
        if self._state == _DATA:  
            if mark:  
                self._shiftreg |= (1 << self._nbits)  
            self._nbits += 1  
            if self._nbits >= 5:  
                self._state = _STOP  
            return ''  
        if self._state == _STOP:  
            self._state = _IDLE  
            if mark:                           # стоп-бит валиден  
                return self.baudot.decode(self._shiftreg)  
            return ''  
        return ''  
  
    # ------------------------------------------------------------------  
    def process(self, block):  
        x = np.asarray(getattr(block, 'samples', block), dtype=np.float64)  
        n = len(x)  
        t = np.arange(n)  
  
        # mix на mark и space (квадратурные NCO)  
        lo_m = np.exp(-1j * (self._ph_m + self._dph_m * t))  
        lo_s = np.exp(-1j * (self._ph_s + self._dph_s * t))  
        self._ph_m = (self._ph_m + self._dph_m * n) % (2.0 * np.pi)  
        self._ph_s = (self._ph_s + self._dph_s * n) % (2.0 * np.pi)  
  
        out = []  
        for k in range(n):  
            env_m, env_s, sym = self._boxcar(x[k] * lo_m[k], x[k] * lo_s[k])  
            self._bitpos += 1.0  
            if self._bitpos >= self.bit_len:   # строб в середине бита  
                self._bitpos -= self.bit_len  
                mark = env_m > env_s           # clipped ATC -> hard bit  
                self._afc(sym)  
                self._prev_sym = sym  
                ch = self._bit(mark)  
                if ch:  
                    out.append(ch)  
        return ''.join(out)  
    