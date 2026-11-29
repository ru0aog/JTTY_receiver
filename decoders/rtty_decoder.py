# decoders/rtty_decoder.py — RTTY-декодер 45.45/170, ITA-2 + МТК-2.  
# Порт src/modes/rtty_rx.cpp (RP2040_audio_dsp) — сам порт FLDigi rtty.cxx.  
# Тракт: x -> mix(mark) -> boxcar(Tбит) -> env_m  
#           -> mix(space) -> boxcar(Tбит) -> env_s -> clipped ATC v3 -> бит-автомат.  
import numpy as np  
import config  
from diagnostics import logger  
from decoders.baudot import BAUDOT_LTRS, BAUDOT_FIGS, BAUDOT_RUS  
  
LTRS, FIGS, BLANK = 0x1F, 0x1B, 0x00   # shift-коды ITA-2 + blank  
# регистры: LTRS — латиница, FIGS — цифры, RUS — русский (МТК-2);  
# в референсе blank-код переводит автомат в RUS-регистр  
RUS = -1  
  
  
class RttyDecoder:  
    def __init__(self, mark_hz, space_hz, input_rate=config.FS,  
                 baud=config.RTTY_BAUD, rus=False, reverse=False):  
        self.fs = input_rate  
        self.baud = baud  
        self.bit_len = self.fs / baud          # отсчётов на бит (~352 при 16k/45.45)  
        self.rus = rus      
        # reverse (LSB-приём): меняем тоны местами — миксеры сами      
        # переворачивают метрику, полярность бит-автомата сохраняется      
        if reverse:      
            mark_hz, space_hz = space_hz, mark_hz      
        self.mark_hz = mark_hz    
        self.space_hz = space_hz    

        self._drop = []          # слив символов при закрытом сквелче  

        # --- миксеры (комплексный гетеродин на каждый тон) ---  
        t = np.arange(self.fs, dtype=np.float64)   # фаза по модулю fs  
        self._mix_m = np.exp(-2j * np.pi * mark_hz * t / self.fs)  
        self._mix_s = np.exp(-2j * np.pi * space_hz * t / self.fs)  
        self._ph_m = 0  
        self._ph_s = 0  
  
        # --- boxcar-фильтры длиной в бит ---  
        self._box_len = int(round(self.bit_len))  
        self._buf_m = np.zeros(self._box_len, dtype=np.complex128)  
        self._buf_s = np.zeros(self._box_len, dtype=np.complex128)  
        self._sum_m = 0j  
        self._sum_s = 0j  
        self._box_i = 0  
  
        # --- трекеры уровней (clipped ATC v3) ---  
        self.mark_env = 0.0      # пиковая огибающая mark  
        self.space_env = 0.0     # пиковая огибающая space  
        # стартовый фон — не 0: при 0 сквелч открывается мгновенно    
        # (peak/1e-9 = inf). 1e-3 — типичный уровень шума АЦП, трекер    
        # быстро подстроится (быстрый спад в _levels)    
        self.noise_floor = 1e-3    
        self._v3 = 0.0           # отфильтрованная метрика mark-space  
        self._dc = 0.0           # DC-трекер входа (референс ~строка 230)  
  
        # --- бит-автомат FLDigi: окно решений длиной в бит ---  
        self._blen = int(round(self.bit_len))  
        self._bbuf = np.zeros(self._blen, dtype=np.int8)  # последние blen решений  
        self._bbuf_i = 0         # позиция записи в кольцевом буфере  
        self._bcount = 0         # число mark-отсчётов в окне  
        self._state = 'idle'     # idle -> start -> data -> stop  
        self._nbits = 0  
        self._char = 0  
        self._strobe_in = 0.0    # отсчётов до следующего строба  
        self._shift = LTRS  
  
        # --- сквелч ---  
        self.squelch_open = False  
        self._sq_cnt = 0  
  
        # --- AFC ---  
        self.freq_offset = 0.0   # последняя оценка смещения, Гц (для отладки)  
        self._afc_hz = 0.0       # применённая подстройка миксеров, Гц  
        self._rot_ph = 0.0       # накопленная фаза AFC-ротатора, рад  
        self._afc_acc = 0.0  
        self._afc_n = 0  
        self._prev_m_ang = None   # фаза mark-суммы на прошлом символе 
  
    # ------------------------------------------------------------------  
    def _levels(self, env_m, env_s):  
        """Трекеры пиков/фона + clipped ATC v3. Порт строк 232-254 rtty_rx.cpp."""  
        # пики: быстрая атака, медленный спад  
        self.mark_env = max(env_m, self.mark_env * 0.995)  
        self.space_env = max(env_s, self.space_env * 0.995)  
        peak = max(self.mark_env, self.space_env, 1e-9)  
        # фон: медленно вверх, быстро вниз  
        lo = min(env_m, env_s)  
        self.noise_floor = (min(self.noise_floor + peak * 1e-5, lo)  
                            if self.noise_floor < lo else lo)  
        # нормированная разность, клипп [-1, 1]  
        span = max(peak - self.noise_floor, 1e-9)  
        v = (env_m - env_s) / span  
        v = max(-1.0, min(1.0, v))  
        # ATC: быстрая атака к знаку, медленный возврат — устойчиво к QSB  
        k = 0.35 if abs(v) > abs(self._v3) else 0.05  
        self._v3 += (v - self._v3) * k  
        return self._v3  
  
    def _is_mark(self):    
        """Решение по метрике."""    
        return self._v3 > 0.0    
  
    def _bit_machine(self, out):  
        """Бит-автомат FLDigi: окно bit_len, старт по mark->space фронту,  
        correction = счёт mark-отсчётов -> строб середины старт-бита."""  
        bit = 1 if self._is_mark() else 0  
  
        # кольцевое окно последних blen решений + бегущий счёт mark  
        oldest = int(self._bbuf[self._bbuf_i])     # вытесняемый = самый старый  
        self._bcount += bit - oldest  
        self._bbuf[self._bbuf_i] = bit  
        self._bbuf_i = (self._bbuf_i + 1) % self._blen  
        bl = self.bit_len  
  
        if self._state == 'idle':  
            # фронт mark->space: старейший отсчёт окна = mark, новейший = space  
            if oldest == 1 and bit == 0:  
                correction = self._bcount          # mark-отсчётов в окне  
                # валидный фронт: переход ~в середине окна (±6 отсчётов)  
                if abs(bl / 2 - correction) < 6:  
                    self._state = 'start'  
                    # строб через correction отсчётов = середина старт-бита  
                    self._strobe_in = float(correction)  
            return  
  
        self._strobe_in -= 1  
        if self._strobe_in > 0:        # ждём середины бита  
            return  
        self._strobe_in += bl          # следующий строб через бит,  
                                       # дробный остаток сохраняется  
  
        # FLDigi: на стробе читается СЕРЕДИНА окна (решение bl/2 назад),  
        # а не новейший бит — иначе строб попадает на границу бита  
        sbit = int(self._bbuf[(self._bbuf_i + self._blen // 2) % self._blen])  
  
        if self._state == 'start':  
            if sbit == 0:              # подтверждённый старт-бит  
                self._state = 'data'  
                self._nbits = 0  
                self._char = 0  
            else:  
                self._state = 'idle'   # ложный фронт  
            return  
  
        if self._state == 'data':  
            self._char |= sbit << self._nbits  # LSB-first, середина окна  
            self._nbits += 1  
            if self._nbits >= 5:  
                self._state = 'stop'  
            return  
  
        if self._state == 'stop':    
            if sbit == 1:              # валидный стоп — символ принят    
                out.append(self._decode_char(self._char))    
                # AFC: приращение фазы mark-суммы за символ -> смещение    
                ang = np.angle(self._sum_m)    
                if self._prev_m_ang is not None:    
                    d = (ang - self._prev_m_ang + np.pi) % (2 * np.pi) - np.pi    
                    self._afc_acc += d    
                    self._afc_n += 1    
                self._prev_m_ang = ang    
            else:      
                # framing error: фазовая опора потеряна — следующая      
                # разность была бы между несвязанными символами      
                self._prev_m_ang = None      
                # поток мусорный — сбрасываем регистр в LTRS, иначе      
                # случайный blank залипает декодер в RUS до конца посылки      
                self._shift = LTRS      
            self._state = 'idle'      
  
    def _decode_char(self, code):  
        logger.emit("RTTY_CODE", code=f"{code:05b}", dec=code)  
        if code == LTRS:  
            self._shift = LTRS  
            return ''  
        if code == FIGS:  
            self._shift = FIGS  
            return ''  
        if self.rus and code == BLANK:    
            self._shift = RUS          # blank -> RUS-регистр (как rtty_rx.cpp)    
            return ''    
        if self._shift == RUS:    
            ch = BAUDOT_RUS[code]    
        else:    
            ch = (BAUDOT_FIGS if self._shift == FIGS else BAUDOT_LTRS)[code]    
        return ch if ch else ''    
  
    def _squelch(self):  
        """Сквелч по отношению пик/фон — порт строк 257-262 rtty_rx.cpp.  
        Мгновенный, без таймеров: lvl=0.15 -> открытие >2.35x, закрытие <1.6x."""  
        lvl = 0.15  
        peak = max(self.mark_env, self.space_env)  
        snr = peak / max(self.noise_floor, 1e-9)  
        if not self.squelch_open and snr > 1.0 + 9.0 * lvl:    
            self.squelch_open = True    
            # автомат крутился на шуме при закрытом сквелче и мог    
            # оказаться в середине ложного символа — без сброса первый    
            # выведенный символ будет обрезанным мусором    
            self._state = 'idle'    
            self._strobe_in = 0.0    
        elif self.squelch_open and snr < 1.0 + 4.0 * lvl:  
            self.squelch_open = False  
            # полный сброс: следующая посылка стартует с чистого автомата  
            self._state = 'idle'  
            self._shift = LTRS  
            self._bbuf.fill(0)  
            self._bcount = 0  
            self._strobe_in = 0.0  
            self._prev_m_ang = None    
            # _afc_hz НЕ сбрасываем: станция та же, подстройка остаётся    
            # валидной — следующая посылка стартует с уже настроенным AFC    
            self._afc_acc = 0.0    
            self._afc_n = 0    
  
    # ------------------------------------------------------------------  
    def process(self, block):  
        x = np.asarray(getattr(block, 'samples', block), dtype=np.float64)  
        n = len(x)  
        idx = np.arange(n)  
  
        # mix на mark и space с непрерывной фазой (индексы по модулю fs)  
        im = (self._ph_m + idx) % self.fs  
        isp = (self._ph_s + idx) % self.fs  
        # AFC-ротатор: фаза накапливается инкрементально — при смене  
        # _afc_hz меняется скорость вращения, скачка фазы нет  
        rot = np.exp(-1j * (self._rot_ph +  
                            2 * np.pi * self._afc_hz * idx / self.fs))  
        bb_m = x * self._mix_m[im] * rot  
        bb_s = x * self._mix_s[isp] * rot  
        self._ph_m = int(im[-1] + 1) % self.fs  
        self._ph_s = int(isp[-1] + 1) % self.fs  
        self._rot_ph = (self._rot_ph +  
                        2 * np.pi * self._afc_hz * n / self.fs) % (2 * np.pi)  
  
        out = []  
        for k in range(n):  
            # DC-трекер: медленное среднее входа, вычитается из отсчёта —  
            # постоянная составляющая/смещение АЦП не давит метрику  
            self._dc += (x[k] - self._dc) * 1e-3  
            xm = bb_m[k] - self._dc * self._mix_m[im[k]] * rot[k]  
            xs = bb_s[k] - self._dc * self._mix_s[isp[k]] * rot[k]  
  
            # boxcar: вычесть старый отсчёт, добавить новый  
            self._sum_m += xm - self._buf_m[self._box_i]  
            self._sum_s += xs - self._buf_s[self._box_i]  
            self._buf_m[self._box_i] = xm  
            self._buf_s[self._box_i] = xs  
            self._box_i = (self._box_i + 1) % self._box_len  
  
            env_m = abs(self._sum_m) / self._box_len  
            env_s = abs(self._sum_s) / self._box_len  
  
            self._levels(env_m, env_s)  
            self._squelch()  
            # автомат работает всегда (как в референсе) — сквелч глушит только вывод  
            self._bit_machine(out if self.squelch_open else self._drop)  
  
        # AFC: средняя фаза mark-суммы -> смещение частоты -> подстройка.    
        # Только при открытом сквелче — на шуме петля крутит миксеры    
        # по случайной фазе и уходит в насыщение ±30 Гц    
        if self._afc_n > 0:  
            if self.squelch_open:  
                dphi = self._afc_acc / self._afc_n  
                sym_len = 7.5 * self.bit_len  
                self.freq_offset = dphi * self.fs / (2 * np.pi * sym_len)  
                self._afc_hz = float(np.clip(  
                    self._afc_hz + 0.1 * self.freq_offset, -30.0, 30.0))  
            # сброс в любом случае — иначе при закрытом сквелче  
            # копится фаза за весь период тишины  
            self._afc_acc = 0.0  
            self._afc_n = 0  
  
        self._drop.clear()  
        return ''.join(out)  