# decoders/baudot.py — таблицы ITA-2 и МТК-2.  
# Порт таблиц из RP2040_audio_dsp src/modes/rtty_rx.cpp:77-91.  
  
BAUDOT_LTRS = [  
    '\0', 'E', '\n', 'A', ' ', 'S', 'I', 'U',  
    '\r', 'D', 'R', 'J', 'N', 'F', 'C', 'K',  
    'T', 'Z', 'L', 'W', 'H', 'Y', 'P', 'Q',  
    'O', 'B', 'G', '',   'M', 'X', 'V', '',  
]  
  
BAUDOT_FIGS = [  
    '\0', '3', '\n', '-', ' ', "'", '8', '7',  
    '\r', '$', '4', '\a', ',', '!', ':', '(',  
    '5', '+', ')', '2', '#', '6', '0', '1',  
    '9', '?', '&', '',   '.', '/', ';', '',  
]  
  
BAUDOT_RUS = [  
    "",  "Е", "\n", "А", " ", "С", "И", "У",  
    "\r","Д", "Р", "Й", "Н", "Ф", "Ц", "К",  
    "Т", "З", "Л", "В", "Х", "Ы", "П", "Я",  
    "О", "Б", "Г", "",  "М", "Ь", "Ш", "",  
]  
  
LTRS_CODE = 0x1F   # переключение в letters  
FIGS_CODE = 0x1B   # переключение в figures  
MTK2_RUS  = 0x00   # МТК-2: русский регистр  
MTK2_LAT  = 0x1F  
MTK2_FIG  = 0x1B  
  
  
class BaudotDecoder:  
    """5-битный код -> текст с учётом регистра letters/figures.  
    rus=True — МТК-2 (русский регистр вместо латиницы)."""  
  
    def __init__(self, rus=False):  
        self.rus = rus  
        self.figs = False  
  
    def decode(self, code):  
        code &= 0x1F  
        if code == LTRS_CODE:  
            self.figs = False  
            return ''  
        if code == FIGS_CODE:  
            self.figs = True  
            return ''  
        if self.figs:  
            return BAUDOT_FIGS[code]  
        return BAUDOT_RUS[code] if self.rus else BAUDOT_LTRS[code]  
    