#!/usr/bin/env python3    
# tools/test_ring_buffer.py — unit-тесты RingBuffer и sample_start.    
import sys, os    
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    
import numpy as np    
import config    
from audio.ring_buffer import RingBuffer    
from audio.audio_source import AudioBlock    
  
  
def test_write_read():      
    rb = RingBuffer(100)      
    rb.write_at(0, np.arange(40, dtype=np.float32))      
    out = rb.read(0, 40)      
    assert out is not None and np.allclose(out, np.arange(40))      
    rb.write_at(40, np.arange(40, 70, dtype=np.float32))      
    assert np.allclose(rb.read(50, 10), np.arange(50, 60))      
  
  
def test_wraparound():      
    rb = RingBuffer(100)      
    rb.write_at(0, np.arange(90, dtype=np.float32))      
    rb.write_at(90, np.arange(90, 130, dtype=np.float32))   # wrap      
    assert np.allclose(rb.read(85, 20), np.arange(85, 105))      
    
    
def test_evicted():      
    rb = RingBuffer(100)      
    rb.write_at(0, np.arange(150, dtype=np.float32))        # переполнение      
    assert rb.read(0, 10) is None                         # вытеснено      
    assert np.allclose(rb.read(60, 40), np.arange(60, 100))      
  
  
def test_not_written():      
    rb = RingBuffer(100)      
    rb.write_at(0, np.zeros(50, dtype=np.float32))      
    assert rb.read(40, 20) is None                   # за write_pos      
    out = rb.read(0, 0)                              # n=0 -> пустой массив  
    assert out is not None and len(out) == 0      
  
def test_dropped_block():      
    """Потерянный блок: A(0) и C(1024) записаны, B(512) потерян.      
    Чтение через разрыв -> None; чтение целых сегментов -> данные."""      
    rb = RingBuffer(2048)      
    rb.write_at(0,    np.ones(512, dtype=np.float32))        # блок A      
    # блок B (sample_start=512) потерян — write_at не вызывался      
    rb.write_at(1024, np.full(512, 2.0, dtype=np.float32))   # блок C      
    assert np.allclose(rb.read(0, 512), 1.0)                 # A доступен      
    assert np.allclose(rb.read(1024, 512), 2.0)              # C доступен      
    assert rb.read(0, 1536) is None                          # разрыв!      
    assert rb.read(256, 512) is None                         # частичный разрыв      
    assert rb.read(512, 512) is None                         # только разрыв      

def test_sample_start():    
    blk = AudioBlock(3, np.zeros(config.BLOCK, dtype=np.float32), 0.0,    
                     3 * config.BLOCK)    
    assert blk.sample_start == 3 * config.BLOCK    
  
  
if __name__ == '__main__':      
    test_write_read(); test_wraparound(); test_evicted()      
    test_not_written(); test_dropped_block(); test_sample_start()      
    print('test_ring_buffer: OK')       
