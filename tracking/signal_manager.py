# tracking/signal_manager.py — жизненный цикл треков.  
import time  
import config  
from diagnostics import logger  
from tracking.signal_track import SignalTrack  
from tracking.association import associate  
  
class SignalManager:  
    def __init__(self):  
        self.tracks = []  
  
    def update(self, candidates):  
        now = time.monotonic()  
        pairs, new_cands, lost_tracks = associate(self.tracks, candidates)  
  
        for track, cand in pairs:  
            track.update(cand)  
            if track.confirm_ready():  
                track.state = SignalTrack.ACTIVE  
                logger.emit("TRACK_CONFIRMED", track_id=track.id,  
                            frequency=track.center_hz,  
                            snr=track.snr_db, state=track.state)  
            else:  
                logger.emit("TRACK_UPDATED", track_id=track.id,  
                            frequency=track.center_hz, snr=track.snr_db)  
  
        for cand in new_cands:  
            t = SignalTrack(cand)  
            self.tracks.append(t)  
            logger.emit("TRACK_CREATED", track_id=t.id,  
                        frequency=t.center_hz, snr=t.snr_db, state=t.state)  
  
        for t in lost_tracks:  
            t.miss()  
  
        # потеря/удаление по таймауту состояния  
        kept = []  
        for t in self.tracks:  
            if now - t.last_seen >= t.hold_time():  
                if t.state != SignalTrack.LOST:  
                    t.state = SignalTrack.LOST  
                    logger.emit("TRACK_LOST", track_id=t.id,  
                                frequency=t.center_hz, state=t.state)  
            else:  
                kept.append(t)  
        # LOST-треки удаляем сразу после события (восстановление — через  
        # повторное обнаружение рядом, реализуется позже)  
        self.tracks = [t for t in kept if t.state != SignalTrack.LOST]  
        return self.tracks  
