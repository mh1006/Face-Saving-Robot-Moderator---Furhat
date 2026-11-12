"""
Act: Furhat wrapper (speech, gaze, nods, seat mapping) and the Furhat ASR listener.
"""

import threading
import time
from types import SimpleNamespace

import config as C


class FakeFurhat:
    """Stand-in for FurhatRemoteAPI (--dry-run): prints instead of acting."""

    def __init__(self, n_users):
        self.users = [SimpleNamespace(id=f"fake-{i}",
                                      location=SimpleNamespace(x=-0.5 + i * 0.5, y=0.0, z=1.0))
                      for i in range(n_users)]
        self.stop_event = threading.Event()

    def say(self, text, blocking=True):
        print(f"   FURHAT SAYS: {text}")
        self.stop_event.clear()
        self.stop_event.wait(0.06 * len(text))

    def say_stop(self):
        self.stop_event.set()

    def attend(self, user=None, userid=None, location=None):
        pass

    def gesture(self, name, blocking=False):
        print(f"   FURHAT {name.upper()}")

    def get_users(self):
        return self.users

    def listen(self, language=None):
        time.sleep(5)
        return SimpleNamespace(success=True, message="")


class Robot:
    def __init__(self, furhat, tracker, log):
        self.furhat = furhat
        self.tracker = tracker
        self.log = log
        self.speaking = False
        self.speak_start = 0.0
        self.interrupted = False
        self.seats = {}                  # participant -> (x, y, z)
        self.gaze_target = None

    # ---- speech -----------------------------------------------------------------
    def speak(self, key, **kw):
        """Blocking. Returns False if the speech was cut off by stop()."""
        text = C.LINES[key].format(**kw)
        self.log("say", f"{key}: {text}")
        self.interrupted = False
        self.speak_start = time.time()
        self.speaking = True
        self.tracker.robot_begin()
        try:
            self.furhat.say(text=text, blocking=True)
        except Exception as e:
            self.log("say_error", str(e))
        finally:
            self.speaking = False
            self.tracker.robot_end()
        return not self.interrupted

    def stop(self, reason):
        if self.speaking:
            self.interrupted = True
            self.log("stop_speaking", reason)
            try:
                self.furhat.say_stop()
            except Exception as e:
                self.log("say_error", str(e))

    # ---- users / seats ----------------------------------------------------------
    def users(self):
        try:
            return self.furhat.get_users() or []
        except Exception as e:
            self.log("users_error", str(e))
            return []

    def calibrate_seats(self, participants):
        users = self.users()
        if len(users) != len(participants):
            self.log("seat_calibration_failed",
                     f"{len(users)} faces detected, {len(participants)} participants")
            return False
        users.sort(key=lambda u: u.location.x, reverse=C.SEAT_SORT_DESCENDING)
        self.seats = {p: (u.location.x, u.location.y, u.location.z)
                      for p, u in zip(participants, users)}
        self.log("seats", "; ".join(f"{p}: x={x:+.2f} z={z:.2f}"
                                    for p, (x, y, z) in self.seats.items()))
        return True

    def user_of(self, participant):
        seat = self.seats.get(participant)
        if not seat:
            return None
        best, best_d = None, C.SEAT_MAX_DIST
        for u in self.users():
            d = ((u.location.x - seat[0]) ** 2 + (u.location.z - seat[2]) ** 2) ** 0.5
            if d < best_d:
                best, best_d = u, d
        return best

    # ---- gaze / gestures --------------------------------------------------------
    def attend_participant(self, participant):
        try:
            u = self.user_of(participant)
            if u is not None:
                self.furhat.attend(userid=u.id)
            elif participant in self.seats:
                x, y, z = self.seats[participant]
                self.furhat.attend(location=f"{x},{y},{z}")
            else:
                self.furhat.attend(user="CLOSEST")
            self.gaze_target = participant
        except Exception as e:
            self.log("attend_error", str(e))

    def attend_closest(self):
        try:
            self.furhat.attend(user="CLOSEST")
            self.gaze_target = None
        except Exception as e:
            self.log("attend_error", str(e))

    def nod(self):
        try:
            self.furhat.gesture(name="Nod")
        except Exception as e:
            self.log("gesture_error", str(e))


class FurhatAsr(threading.Thread):
    """Loops furhat.listen() and reports (text, t0, t1). Results that overlap
    robot speech are dropped (they are likely Furhat hearing itself)."""

    def __init__(self, furhat, tracker, on_text, active):
        super().__init__(daemon=True)
        self.furhat = furhat
        self.tracker = tracker
        self.on_text = on_text
        self.active = active             # callable -> bool

    def run(self):
        while True:
            if not self.active() or self.tracker.robot_speaking:
                time.sleep(0.2)
                continue
            t0 = time.time()
            try:
                res = self.furhat.listen(language=C.ASR_LANGUAGE)
            except Exception as e:
                print(f"[asr] {e}")
                time.sleep(1)
                continue
            t1 = time.time()
            text = (getattr(res, "message", "") or "").strip()
            if not getattr(res, "success", False) or not text:
                continue
            if self.tracker.robot_time(t0, t1) > 0:
                continue
            self.on_text(text, t0, t1)
