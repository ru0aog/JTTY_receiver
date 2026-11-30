# audio/ring_buffer.py — shared PCM ring buffer с абсолютной нумерацией.  
# Абсолютный индекс назначается ИСТОЧНИКОМ (AudioBlock.sample_start),  
# буфер не ведёт собственный счётчик — разрывы от потерянных блоков  
# сохраняются и обнаруживаются при чтении.  
import threading  
import numpy as np  
  
  
class RingBuffer:  
    """Кольцевой буфер float32 с абсолютной адресацией.  
  
    write_at(start_abs, samples) — записать блок по абсолютному  
    индексу источника. Пропуски в индексах = потерянные блоки;  
    read() по диапазону с разрывом возвращает None.  
  
    Потокобезопасность: короткая блокировка на копирование данных  
    (NumPy может освобождать GIL — атомарности CPython недостаточно).  
    Один писатель (DspWorker), читатели — по запросу.  
    """  
  
    def __init__(self, capacity):  
        self._buf = np.zeros(capacity, dtype=np.float32)  
        self._cap = capacity  
        self._lock = threading.Lock()  
        # карта записанных сегментов: список (start_abs, end_abs),  
        # отсортированный; нужна для обнаружения разрывов  
        self._segments = []  
        self._write_pos = 0        # max end_abs среди записанных  
  
    @property  
    def write_pos(self):  
        return self._write_pos  
  
    @property  
    def oldest_abs(self):  
        return max(0, self._write_pos - self._cap)  
  
    def write_at(self, start_abs, samples):  
        """Записать samples по абсолютному индексу start_abs."""  
        samples = np.asarray(samples, dtype=np.float32)  
        n = len(samples)  
        if n == 0:  
            return  
        if n > self._cap:  
            # блок больше буфера — сохраняем только хвост  
            start_abs += n - self._cap  
            samples = samples[-self._cap:]  
            n = self._cap  
        end_abs = start_abs + n  
        with self._lock:  
            off = start_abs % self._cap  
            first = min(n, self._cap - off)  
            self._buf[off:off + first] = samples[:first]  
            if first < n:  
                self._buf[:n - first] = samples[first:]  
            self._segments.append((start_abs, end_abs))  
            self._write_pos = max(self._write_pos, end_abs)  
            self._prune_segments()  
  
    def _prune_segments(self):  
        """Удалить сегменты, полностью вытесненные из буфера."""  
        oldest = self.oldest_abs  
        self._segments = [(max(s, oldest), e) for s, e in self._segments  
                          if e > oldest]  
  
    def _is_contiguous(self, start_abs, end_abs):  
        """Весь ли диапазон [start_abs, end_abs) покрыт записанными  
        сегментами без разрывов."""  
        pos = start_abs  
        for s, e in sorted(self._segments):  
            if e <= pos:  
                continue  
            if s > pos:  
                return False          # разрыв — потерянный блок  
            pos = max(pos, e)  
            if pos >= end_abs:  
                return True  
        return pos >= end_abs  
  
    def read(self, start_abs, length):  
        """Прочитать length отсчётов с абсолютного индекса start_abs.  
        Возвращает независимую копию np.float32 или None, если  
        диапазон недоступен (вытеснен / ещё не записан / разрыв)."""  
        if length < 0 or start_abs < 0:  
            raise ValueError('start_abs и length должны быть >= 0')  
        if length == 0:  
            return np.zeros(0, dtype=np.float32)  
        end_abs = start_abs + length  
        with self._lock:  
            if start_abs < self.oldest_abs:  
                return None  
            if end_abs > self._write_pos:  
                return None  
            if not self._is_contiguous(start_abs, end_abs):  
                return None           # разрыв — потерянные блоки  
            off = start_abs % self._cap  
            first = min(length, self._cap - off)  
            out = np.empty(length, dtype=np.float32)  
            out[:first] = self._buf[off:off + first]  
            if first < length:  
                out[first:] = self._buf[:length - first]  
            return out                # копия, не view
