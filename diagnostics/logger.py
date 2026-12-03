# diagnostics/logger.py — структурированные события, неблокирующая запись.  
import logging, logging.handlers, queue, time, json, os, sys  
import config  
  
_q = queue.Queue(maxsize=4096)  
_listener = None  
_failed = False  
  
def _log_path():  
    # рядом с exe (PyInstaller) или со скриптом, а не в cwd  
    base = getattr(sys, '_MEIPASS', None)  
    if base is None or not hasattr(sys, 'frozen'):  
        base = os.path.dirname(os.path.abspath(sys.argv[0]))  
    else:  
        base = os.path.dirname(sys.executable)  
    return os.path.join(base, config.LOG_FILE)  
  
class _StrHandler(logging.FileHandler):  
    """QueueListener передаёт в handle() сырую строку, а не LogRecord —  
    пишем её напрямую, минуя emit()/filter() (у str нет .name/.levelno)."""  
    def handle(self, record):  
        self.acquire()  
        try:  
            self.stream.write(record + "\n")  
            self.flush()  
        finally:  
            self.release()  
  
def _setup():  
    global _listener, _failed  
    try:  
        h = _StrHandler(_log_path(), encoding='utf-8')  
        _listener = logging.handlers.QueueListener(_q, h)  
        _listener.start()  
    except OSError:  
        _failed = True   # нет прав на запись — работаем без лога  
  
def emit(event, level="INFO", track_id=None, frequency=None,  
         snr=None, state=None, **details):  
    """Лёгкая запись события; безопасно вызывать из DSP-потока."""  
    if _failed:  
        return  
    if _listener is None:  
        _setup()  
        if _listener is None:  
            return  
    rec = {"ts": round(time.time(), 3), "level": level, "event": event}  
    if track_id is not None:  rec["track_id"] = track_id  
    if frequency is not None: rec["frequency"] = round(frequency, 1)  
    if snr is not None:       rec["snr"] = round(snr, 1)  
    if state is not None:     rec["state"] = state  
    if details:               rec["details"] = details  
    try:  
        _q.put_nowait(json.dumps(rec, ensure_ascii=False))  
    except queue.Full:  
        pass  # лог не должен блокировать DSP  
  
def log(event, details=None, level="INFO"):    
    """Алиас emit(): logger.log('EVENT', {'k': v}) —    
    используется в jtty_scan_decoder/jtty_async и сканерах."""    
    emit(event, level=level, **(details or {}))    
  
def stop():  
    if _listener:  
        _listener.stop()  
