#!/usr/bin/env python3  
# tools/test_scan_grid.py — unit-тест group_candidates без WAV.  
import sys, os  
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  
from tools.scan_jtty_grid import group_candidates  
  
def R(f0, hits, om=None):  
    return {'f0': f0, 'probe_hits': hits, 'offset_med': om}  
  
# одна точка  
c = group_candidates([R(953.125, 3, 0.5)], 8, 1, 953.125)  
assert len(c) == 1 and c[0]['f0'] == 953.125 and abs(c[0]['f0_est'] - 953.625) < 1e-9  
  
# две соседние -> один кандидат, hits НЕ суммируются  
c = group_candidates([R(945.125, 2, 14.0), R(953.125, 5, 15.0)], 8, 1, 953.125)  
assert len(c) == 1 and c[0]['f0'] == 953.125 and c[0]['probe_hits'] == 5  
assert c[0]['group_f0s'] == [945.125, 953.125]  
  
# две через разрыв -> два кандидата  
c = group_candidates([R(937.125, 2, 1.0), R(961.125, 3, 2.0)], 8, 1, 953.125)  
assert len(c) == 2  
  
# равные hits -> tie-break по abs(offset_med)  
c = group_candidates([R(945.125, 3, 10.0), R(953.125, 3, 2.0)], 8, 1, 953.125)  
assert c[0]['f0'] == 953.125  
  
# offset_med=None проигрывает точке со значением  
c = group_candidates([R(945.125, 3, None), R(953.125, 3, 2.0)], 8, 1, 953.125)  
assert c[0]['f0'] == 953.125  
  
# все None -> ближняя к базе  
c = group_candidates([R(945.125, 3, None), R(953.125, 3, None)], 8, 1, 953.125)  
assert c[0]['f0'] == 953.125 and c[0]['f0_est'] is None  
  
# все ниже min_hits -> пусто  
c = group_candidates([R(953.125, 1, 0.5)], 8, 2, 953.125)  
assert c == []  
  
print('test_scan_grid: OK')  
