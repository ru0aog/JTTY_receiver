# diagnostics/logger.py — структурированные события, неблокирующая запись.  
import logging, logging.handlers, queue, time, json  
import config  
  
_q = queue.Queue(maxsize=4096)  
_listener = None  
  
def _setup():  
    global _listener  
    h = logging.FileHandler(config.LOG_FILE, encoding='utf-8')  
    h.setFormatter(logging.Formatter('%(message)s'))  
    _listener = logging.handlers.QueueListener(_q, h)  
    _listener.start()  
  
def emit(event, level="INFO", track_id=None, frequency=None,  
         snr=None, state=None, **details):  
    """Лёгкая запись события; безопасно вызывать из DSP-потока."""  
    if _listener is None:  
        _setup()  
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
  
def stop():  
    if _listener:  
        _listener.stop()  
