# config.py — все параметры системы в одном месте.  
# Значения, не подтверждённые тестами, — стартовые настройки.  
  
# --- AUDIO -----------------------------------------------------------------  
FS                = 16000      # частота дискретизации входа, Гц  
BLOCK             = 1024       # блок захвата (~64 мс)  
AUDIO_QUEUE_SIZE  = 32         # bounded queue producer -> DSP worker  
UI_QUEUE_SIZE     = 8          # bounded queue DSP -> UI  
  
# --- SCANNER ---------------------------------------------------------------  
FFT_N             = 4096       # разрешение сканера ~3.9 Гц/бин  
BAND_LO           = 300        # мониторируемая полоса, Гц  
BAND_HI           = 3000  
DETECT_SNR        = 12.0       # порог детекта пика над шумом, дБ  
NOISE_HISTORY_SEC = 4.0        # история спектра для оценки шума, с  
NOISE_QUANTILE    = 0.25       # нижний квантиль скользящего окна  
NOISE_MAX_RATE_DB = 1.0        # макс. изменение оценки шума за кадр, дБ  
PEAK_GROUP_BINS   = 3          # бины ближе этого — один спектральный объект  
PEAK_GAP_HZ       = 40         # провалы уже этого сшиваются внутри области (юбка CW)  
  
# --- TRACKING --------------------------------------------------------------  
TRACK_CONFIRM_COUNT  = 3       # обнаружений для candidate -> active  
TRACK_CONFIRM_WINDOW = 5       # ...из последних N сканирований  
HOLD_CANDIDATE_SEC   = 0.3     # таймаут candidate без сигнала  
HOLD_ACTIVE_SEC      = 2.0     # таймаут active (CW переживает паузы между символами)  
ASSOC_GATE_HZ        = 60      # hard gate по частоте для ассоциации  
ASSOC_MAX_COST       = 1.0     # максимальная стоимость сопоставления  
FREQ_SMOOTH          = 0.3     # EMA-сглаживание частоты трека  
SNR_SMOOTH           = 0.3     # EMA-сглаживание SNR трека  
BW_SMOOTH            = 0.3     # EMA-сглаживание полосы трека  
MAX_TRACKS           = 12      # лимит сопровождаемых треков  
ASSOC_W_FREQ         = 1.0     # вес частотной составляющей стоимости  
ASSOC_W_BW           = 0.5     # вес полосы  
ASSOC_W_SNR          = 0.3     # вес SNR  

# --- CLASSIFY (временная эвристика до этапа 9) ------------------------------  
CW_MAX_BW         = 60         # bw < этого — CW  
RTTY_MIN_BW       = 100        # bw > этого — RTTY  
CLASSIFY_MIN_SNR  = 18         # не давать декодер трекам слабее этого, дБ  
  
# --- CW --------------------------------------------------------------------  
CW_CHAN_BW        = 100        # полоса канального LPF, Гц  
CW_ENV_ATTACK     = 0.3        # атака огибающей  
CW_ENV_RELEASE    = 0.05       # спад огибающей  
CW_MIN_DIT_MS     = 20         # мин. длительность dit, мс  
CW_MAX_DIT_MS     = 200        # макс. длительность dit, мс  

# --- RTTY ------------------------------------------------------------------  
RTTY_BAUD         = 45.45      # скорость, бод  
RTTY_SHIFT        = 170.0      # разнос mark/space, Гц  
RTTY_STOP_BITS    = 1.5        # стоп-биты  
RTTY_AFC_CLAMP_HZ = 22.7       # кламп оценки смещения AFC, Гц  
RTTY_AFC_GAIN     = 0.25       # коэффициент AFC  
RTTY_RUS          = True       # МТК-2: blank-код переключает в русский регистр  

# --- JTTY (4-FSK 31.25 Гц, кадр 59 симв. по 32 мс) ---------------------------  
JTTY_TONE_STEP    = 31.25      # шаг тонов, Гц  
JTTY_SYM_S        = 0.032      # длительность символа, с  
FIXED_JTTY_F0     = 953.125    # нижний тон при FIXED_FREQ=1000  
  
# weak-signal режим (этап 1: снятие искусственных ограничений)    
# Внимание: параметры ниже относятся к goertzel-движку (JTTY_ENGINE='goertzel');    
# при 'fft' sync-гейты берутся из эталона (nsync>6, snr>JTTY_ACQ_SMIN_DB)    
JTTY_SNR_GATE_DB     = 3.0     # SNR-гейт перед WAVA (было 6.0)      
JTTY_WAVA_STARTS     = 128     # топ-N стартовых состояний WAVA (было 64)  
JTTY_ACCUM_MAX_K     = 3       # искать повтор кадра до k циклов назад (0 = выкл)  
JTTY_SMIN_DB = 4.6   # порог SNR по sync-символам (как smin в rjtty)    
JTTY_SYNC_MIN_HARD = 6      # минимум hard-decoded sync-тонов (nsync > 6)   
  
# list-декодер (этап 4: порт jtty_tbcc_list_decoder.f90)  
JTTY_DECODER          = 'list'   # 'wava' — текущий, 'list' — list-декодер  
JTTY_LIST_COHERENT    = 4        # coherent_length: метрики по 1/2/4 символам  
JTTY_LIST_WIDTH       = 4        # per_state_width: выживших путей на состояние    
JTTY_LIST_HYPOTHESES  = 4        # топ-N замкнутых кандидатов -> CRC    

JTTY_COHERENT_METRIC = True   # когерентная метрика |Σz|² с per-branch фазой    
                              # (phi += w_step[tone]) + df из sync-символов.    
                              # Корректна для CPFSK (jtty_tx: фаза непрерывна).    
                              # False — некогерентная Σ|z|² (универсальная).    

JTTY_OFFSET_DEBUG    = False   # сохранять пары (nominal, shifted) метрик      
                               # в _offset_debug для диагностики      
  
# движок декодера (коммит: FFT-acquisition из jtty_reference)    
JTTY_ENGINE          = 'fft'   # 'fft' — основной движок (референс-обёртка).  
                               # 'goertzel' — LEGACY: потоковый порт, оставлен  
                               # для A/B-сверки. Известные ограничения: теряет  
                               # кадры при расстройке >±15 Гц, порог ~−19 дБ,  
                               # регрессия crc_fail на чистом сигнале (не чинится).  

JTTY_WINDOW          = 'rect'  # окно Гёрцеля: 'rect' — ортогональные тоны  
# JTTY_WINDOW          = 'hann'  # окно Гёрцеля: 'hann' — главный лепесток    
                               # вдвое шире (толерантность к расстройке,    
                               # но соседние тоны протекают); 'rect' —    
                               # ортогональные тоны, нуль на ±31.25 Гц.    
                               # Внимание: на 'hann' зафиксирована    
                               # регрессия goertzel-движка (1/3 на +20 дБ) —    
                               # при использовании goertzel ставить 'rect'    
                               # до выяснения причины    
  
JTTY_ACQ_SMIN_DB     = 3.0     # snr-гейт FFT-acquisition (как smin эталона;    
                               # у goertzel-порога JTTY_SMIN_DB=4.6 —    
                               # другая метрика, не смешивать)    

# --- JTTY SCANNER (offline grid probe) -------------------------------------    
# PROBE_JTTY_F0_STEPS = [-16, -8, 0, 8, 16]   # сетка вокруг базовой f0, Гц
PROBE_JTTY_F0_STEPS = [-16, -8, 0, 8, 16]   # офлайн-сканер (не трогать)  
LIVE_JTTY_F0_STEPS  = [-32, -16, 0, 16, 32]  # покрывает ±32 Гц разброса центра трека  
PROBE_JTTY_MIN_HITS = 1                      # минимум hits для подтверждения точки    

# --- JTTY CONFIRM (кандидат -> подтверждённый сигнал) ------------------------    
# Ступень после group_candidates: отсекает ложные кандидатов от шумовых    
# sync (диагностика: ~1 ложный sync на 4-5 с чистого шума, score 7-9,    
# ssnr ~4.7 — на грани порогов _find_sync). Работает на hits_detail    
# победившей точки, DSP не меняет.    
CONFIRM_JTTY_MIN_HITS   = 3      # минимум hits на точке для подтверждения      
CONFIRM_JTTY_BEACON_PERIOD = 2.496  # период повтора маяка: кадр 1.888 с + gap, с      
                                    # (не длительность кадра — интервал между      
                                    # началами соседних кадров в потоке)      
CONFIRM_JTTY_TIMING_TOL = 0.25   # допуск кратности периоду, доля (±25%)  
                                 # экспериментальный: разделяет настоящие  
                                 # (max_err <= 0.218) и ложные (0.314) кандидаты;  
                                 # запас 0.096 — пересмотреть на расширенной выборке    
CONFIRM_JTTY_OFFSET_RESIDUAL_MAD = 2.0   # макс. MAD остатков offsets после  
                                         # линейного детренда (t, offset), Гц  
                                         # стационарная расстройка и линейный  
                                         # дрейф не штрафуются  

# --- LIVE AUTODETECT ---------------------------------------------------------  
AUTODETECT = False             # False: сканер/треки/пробники отключены,  
                               # работает только FIXED_DECODE-декодер.  
                               # fft-пробники (JttyReference на трек) не  
                               # вытягивают realtime на этом железе.  
RING_BUFFER_S = 30        # shared PCM ring buffer, с (~1 МБ float32 при 16 кГц)    
                          # для protocol confirmation и диагностики    

# --- JTTY live probe manager (коммит 7B) ---      
MAX_JTTY_PROBES = 24           # goertzel: глобальный бюджет probe_only-декодеров    
MAX_JTTY_PROBES_FFT = 3        # fft: каждый пробник = полный JttyReference    
                               # (matched filter + list-WAVA на блок) —    
                               # 24 экземпляра перегружают CPU (AUDIO_DROP)    
JTTY_PROBES_PER_TRACK = 5      # goertzel: сетка f0±grid    
JTTY_PROBES_PER_TRACK_FFT = 1  # fft: ftol≈±100 Гц покрывает сетку одним пробником    
JTTY_PROBE_TIMEOUT_S = 20.0    # слот освобождается, если нет hits дольше;    
                               # fft: hit приходит только после FEC-декода    
                               # (~4-6 с после начала кадра), 3 hits при    
                               # периоде 2.5 с — до ~15 с; 12 с на грани    
JTTY_PROBE_MIN_HOLD_S = 5.0    # минимальное время удержания слота      
JTTY_PRIORITY_BONUS_DB = 10.0  # бонус к snr при вытеснении для JTTY-классифицированных  
                               # треков: шумовые RTTY-треки с высоким SNR не должны  
                               # удерживать слоты против реального JTTY-сигнала  
MAX_PROBE_HITS = 32            # макс. история hits на слот (последние N)    
  
JTTY_PROBE_MAX_BW = 400.0      # гейт полосы для JTTY-пробников на RTTY-треках:    
                               # реальный JTTY (~94 Гц тонов) даёт bw до ~360    
                               # из-за оценки полосы трекера; широкие треки    
                               # (700+ Гц — поднятый фон) по-прежнему отсекаются    
JTTY_PROBE_MIN_SNR = 20.0      # fft: не назначать пробник на треки слабее, дБ;    
                               # шумовые треки snr 13-19 съедали все слоты    
                               # (в логе JTTY_PROBE_ASSIGN на snr 18-21)    
MAX_JTTY_DECODERS = 6          # бюджет полных JTTY-декодеров (worker-потоки)  
JTTY_ONLY = True               # только JTTY: CW/RTTY-декодеры не создаются;    
                               # classify работает (нужен для JTTY-пробников),    
                               # треки остаются для UI и probe-назначения    
                               # общий для трековых и сканерных    
JTTY_TRACKER = False           # False: трекер/classify/probe отключены —    
                               # единственный источник детекции band-сканер.    
                               # На живом входе трекер создаёт сотни шумовых    
                               # треков (SNR ~13 дБ по всей полосе) и грузит    
                               # DSP-поток (AUDIO_DROP сериями).    
                               # True — старый конвейер Scanner->SignalManager    
                               # ->classify->probe работает параллельно.    
JTTY_DECODER_GRACE_S = 15.0    # декодер живёт после TRACK_LOST, ждёт пересоздания    
  
# --- JTTY BAND SCANNER (отдельный процесс, scanner/jtty_scan_proc) ----------      
# Spawn-процесс: NumPy/Numba-нагрузка не делит GIL с DSP-потоком и Tkinter.      
# DSP шлёт снимки RingBuffer через in_q, получает события через out_q.      
JTTY_BAND_SCAN   = True        # полосовой сканер sync-шаблоном: любой JTTY      
                               # в полосе получает декодер без трека      
SCAN_INTERVAL_S   = 4          # секунд новых данных между сканами    
                               # (scan_ms ~3.5-4 с — hop меньше = дропы)    
SCAN_HISTORY_S    = 12         # окно истории внутри scan-процесса    
SCAN_MIN_WIN_S    = 4.0        # минимум данных для первого скана    
SCAN_IN_Q_SIZE    = 128        # блоки по 64 мс: ~8 с аудио в запасе    
SCAN_FMIN        = 100.0       # полоса поиска, Гц    
SCAN_FMAX        = 2900.0    
SCAN_THR_DB      = 8.0         # пик над медианой шума, дБ    
SCAN_MIN_HITS    = 3           # hits на решётке 2.496 с для CONFIRMED    
SCAN_MAX_PEAKS   = 12          # cap кандидатов на чанк (как в offline)    
SCAN_LOST_S       = 45.0       # пауза hits на частоте до закрытия декодера  
                             # (только если другие частоты активны)  
# SCAN_RECREATE_S удалён — пересоздание после close разрешено сразу  
SCAN_HITS_KEEP_S = 90.0        # история hits для confirm_periodic, с      
                               # ИНВАРИАНТ: >= SCAN_LOST_S + SCAN_INTERVAL_S +    
                               # SCAN_HISTORY_S — иначе heartbeat-окно    
                               # (hits за SCAN_LOST_S) всегда пусто    
SCAN_DEDUP_DT      = 0.5       # дедуп hits между перекрывающимися снимками:    
                               # совпадение по времени, с    
SCAN_DEDUP_DF      = 3.0       # ...и по частоте, Гц    
TRACK_MAX_STEP_HZ    = 20      # макс. сдвиг центра трека за сканирование, Гц    
SCAN_HITS_CAP      = 12         # общий лимит hits после per-frequency cap
SCAN_SINGLE_MIN_PK  = 25.0   # мин. pk_db одиночного кандидата: ниже — шум,  
                             # не тратим слот декодера (у сигнала pk 40+)  
SCAN_SINGLE_RETRY_S = 30.0   # cooldown пересоздания декодера на одиночном  
                             # кандидате: закрылся без декода — не спамим  
SCAN_HITS_PER_F    = 8          # топ-N hits внутри частотной группы (~150 Гц);  
                              # >= SCAN_MIN_HITS с запасом — иначе cap  
                              # отрезает confirm_periodic материал  
SCAN_HITS_FGROUP_HZ = 150.0     # ширина частотной группы для cap, Гц  
SCAN_BACKLOG_S = 6.0      # глубина истории для нового декодера, с    
BACKLOG_CHUNK_S = 1.0     # размер порции подачи backlog, с    



# --- CW band-сканер (отдельный процесс) ---  
CW_SCAN_HISTORY_S   = 12.0    # кольцо истории @FS  
CW_SCAN_WIN_S       = 8.0     # окно анализа  
CW_SCAN_INTERVAL_S  = 2.0     # период сканов (hop)  
CW_SCAN_FMIN        = 300.0  
CW_SCAN_FMAX        = 3000.0  
CW_SCAN_THR_DB      = 8.0  
CW_SCAN_MIN_HITS    = 2       # независимых подтверждений  
CW_SCAN_HIT_GAP_S   = 8.0     # мин. интервал независимого hit (= WIN_S)  
CW_SCAN_LOST_S      = 4.0     # heartbeat-окно  
CW_SCAN_HITS_KEEP_S = 20.0    # жизнь hits  
CW_SCAN_DEDUP_DF    = 5.0     # Гц, кластеризация частот  
CW_SCAN_NFFT        = 4096    
CW_SCAN_IN_Q_SIZE   = 4    
CW_SCAN_DIAG_FSK    = False   # True — FSK-диагностика до keying-гейтов    
CW_SCAN_RING_S      = 12.0    # кольцо worker (>= WIN_S + INTERVAL_S)    
CW_SCAN_GAP_S       = 0.5     # разрыв потока больше — сброс состояния    
CW_SCAN_MAX_CANDIDATES = 8    # пиков за скан    
CW_SCAN_MAX_STATES  = 64      # лимит состояний кандидатов    
CW_SCAN_DEDUP_DT    = 0.02    # допуск дедупа импульсов, с    
CW_SCAN_RES_Q_SIZE  = 8    
CW_BAND_SCAN        = True    # мастер-выключатель CW-сканера    
MAX_CW_DECODERS     = 3       # бюджет сканерных CW-декодеров    
CW_SCAN_DECODE_TOL  = 15.0    # Гц, дедуп декодеров по частоте    


# --- UI --------------------------------------------------------------------    
WF_W              = 800        # под ширину lanes (110 chars ≈ 800 px)    
WF_H              = 304        # высота водопада, px    
UI_TICK_MS        = 50         # период опроса UI-очереди, мс    
MAX_LANES         = 12         # число текстовых дорожек в UI    
JTTY_RU_RENDER    = True       # показывать русский TEXT5-регистр ('XXXX) кириллицей  

# --- DIAGNOSTICS -----------------------------------------------------------  
LOG_FILE          = "jtty_rx.log"  
LOG_LEVEL         = "INFO"  

PEAK_MAX_BW_HZ    = 500        # области шире — не сигнал (поднятый фон, перегруз)  

# --- FIXED CHANNEL (отладка без автопоиска) ----------------------------------  
FIXED_MODE        = False      # True — один канал на FIXED_FREQ, сканер off  

FIXED_FREQ        = 1000.0     # центральная частота канала, Гц  
FIXED_MARK        = 1090.0     # измеренный верхний тон, Гц  
FIXED_SPACE       = 906.0      # измеренный нижний тон, Гц  
# FIXED_DECODE      = 'RTTY'       # 'CW' или 'RTTY' или 'JTTY'   

FIXED_DECODE = 'JTTY'  
FIXED_JTTY_F0 = 953.125   # под --f0 генератора (дефолт)  

JTTY_PEAK_RATIO_MIN = 12.0   # гейт ложных sync: peak_ratio ниже — кандидат    
                             # на reject (экспериментальный порог)    
JTTY_GATE_SCORE_MIN  = 10    # ...но только если sync_score ниже этого    


# --- Waterfall UI ------------------------------------------------------------  
WF_FLOOR_DB   = -20        # дефолтный Floor (нижний порог отображения, дБ)  
WF_RANGE_DB   = 80         # дефолтный Range (динамический диапазон, дБ)  
WF_RENDER_EVERY = 2        # рендер каждый N-й кадр (_wf_skip)  
  
# Палитра: список (порог 0-255, (R,G,B)) — линейная интерполяция между точками.  
# Стиль FLDigi: чёрный -> синий -> голубой -> зелёный -> жёлтый -> красный.  
WF_PALETTE = [  
    (0,   (0, 0, 0)),  
    (64,  (0, 0, 128)),  
    (128, (0, 128, 255)),  
    (170, (0, 200, 0)),  
    (220, (255, 255, 0)),  
    (255, (255, 0, 0)),  
]
