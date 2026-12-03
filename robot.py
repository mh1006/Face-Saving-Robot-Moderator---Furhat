"""
Act: Furhat over the Realtime API (WebSocket), speech, gaze, nods, seat mapping,
and the Furhat ASR listener.

The Realtime API must be enabled in the Furhat web interface (Settings);
its playground is at http://<robot-ip>:9000/.
"""

import itertools
import json
import threading
import time
from types import SimpleNamespace

import config as C


def _user(u):
    loc = u.get("location") or {}
    return SimpleNamespace(id=u.get("id"),
                           location=SimpleNamespace(x=loc.get("x", 0.0), y=loc.get("y", 0.0),
                                                    z=loc.get("z", 0.0)),
                           distance=u.get("distance"),
                           attending=u.get("attending"),
                           speaking=u.get("speaking"))


class FurhatRealtime:
    """Threaded client for the Furhat Realtime API. A reader thread keeps the
    latest user list and dispatches speech / listening events; it reconnects
    if the connection drops."""

    def __init__(self, host, key=None, port=C.FURHAT_PORT, log=print):
        self.uri = f"ws://{host}:{port}/v1/events"
        self.key = key
        self.log = log
        self.ws = None
        self.send_lock = threading.Lock()
        self.speech_lock = threading.Lock()
        self.ids = itertools.count()
        self.closed = False
        self._users = []
        self.speech = None               # (request_id, Event) of the current say()
        self.listening = False
        self.hear_t0 = None
        self.hear_handlers = []
        self._connect()
        self.log("realtime_connected", self.uri)
        threading.Thread(target=self._run, daemon=True).start()

    # ---- connection ---------------------------------------------------------------
    def _connect(self):
        from websockets.sync.client import connect
        ws = connect(self.uri, open_timeout=5, max_size=None)
        if self.key:
            ws.send(json.dumps({"type": "request.auth", "key": self.key}))
            deadline = time.time() + 5
            while True:
                msg = json.loads(ws.recv(timeout=max(0.1, deadline - time.time())))
                if msg.get("type") == "response.auth":
                    break
            if not msg.get("access"):
                ws.close()
                raise ConnectionError(f"Realtime API refused the key: {msg}")
        self.ws = ws
        self.send({"type": "request.users.start"})
        self.send({"type": "request.listen.config",
                   "languages": [C.ASR_LANGUAGE], "phrases": C.WAKE_WORDS})

    def _run(self):
        while not self.closed:
            try:
                for raw in self.ws:
                    try:
                        self._dispatch(json.loads(raw))
                    except (ValueError, TypeError) as e:
                        self.log("realtime_bad_event", str(e))
            except Exception as e:
                self.log("realtime_error", str(e))
            if self.closed:
                return
            self._lost()
            while not self.closed:
                time.sleep(2)
                try:
                    self._connect()
                    self.log("realtime_reconnected")
                    break
                except Exception as e:
                    print(f"[realtime] reconnect failed: {e}")

    def _lost(self):
        self.log("realtime_disconnected")
        self._users = []
        self.listening = False
        with self.speech_lock:
            if self.speech:
                self.speech[1].set()

    def close(self):
        self.closed = True
        try:
            self.ws.close()
        except Exception:
            pass

    def send(self, event):
        with self.send_lock:
            try:
                self.ws.send(json.dumps(event))
            except Exception as e:
                self.log("realtime_send_error", f"{event.get('type')}: {e}")

    # ---- incoming events ------------------------------------------------------------
    def _dispatch(self, msg):
        t = msg.get("type")
        if t == "response.users.data":
            self._users = [_user(u) for u in msg.get("users") or []]
        elif t == "response.speak.end":
            if msg.get("failed"):
                self.log("say_failed", msg.get("text", ""))
            with self.speech_lock:
                if self.speech and msg.get("request_id") in (None, self.speech[0]):
                    self.speech[1].set()
        elif t == "response.listen.start":
            self.listening = True
        elif t == "response.listen.end":
            self.listening = False
        elif t == "response.hear.start":
            self.hear_t0 = time.time()
        elif t == "response.hear.end":
            t1 = time.time()
            t0, self.hear_t0 = self.hear_t0 or t1, None
            for handler in self.hear_handlers:
                handler(msg.get("text") or "", t0, t1)

    # ---- requests -------------------------------------------------------------------
    def users(self):
        return list(self._users)

    def say(self, text):
        """Blocks until the speech ends, is stopped, or the connection drops."""
        rid = f"say-{next(self.ids)}"
        done = threading.Event()
        with self.speech_lock:
            self.speech = (rid, done)
        self.send({"type": "request.speak.text", "text": text, "abort": True, "request_id": rid})
        if not done.wait(timeout=10 + 0.15 * len(text)):
            self.log("say_timeout", text)
        with self.speech_lock:
            if self.speech and self.speech[0] == rid:
                self.speech = None

    def say_stop(self):
        self.send({"type": "request.speak.stop"})

    def attend_user(self, user_id):
        self.send({"type": "request.attend.user", "user_id": user_id, "speed": C.GAZE_SPEED})

    def attend_closest(self):
        self.attend_user("closest")

    def attend_location(self, x, y, z):
        self.send({"type": "request.attend.location", "x": x, "y": y, "z": z,
                   "speed": C.GAZE_SPEED})

    def gesture(self, name):
        self.send({"type": "request.gesture.start", "name": name})

    def listen(self):
        self.send({"type": "request.listen.start", "stop_no_speech": False,
                   "stop_robot_start": True, "stop_user_end": True})

    def listen_stop(self):
        self.send({"type": "request.listen.stop"})

    def on_hear(self, handler):
        self.hear_handlers.append(handler)


class FakeFurhat:
    """Stand-in for FurhatRealtime (--dry-run): prints instead of acting."""

    def __init__(self, n_users):
        self._users = [SimpleNamespace(id=f"fake-{i}",
                                       location=SimpleNamespace(x=-0.5 + i * 0.5, y=0.0, z=1.0),
                                       distance=1.0, attending=1.0, speaking=False)
                       for i in range(n_users)]
        self.stop_event = threading.Event()
        self.listening = False

    def users(self):
        return list(self._users)

    def say(self, text):
        print(f"   FURHAT SAYS: {text}")
        self.stop_event.clear()
        self.stop_event.wait(0.06 * len(text))

    def say_stop(self):
        self.stop_event.set()

    def attend_user(self, user_id):
        pass

    def attend_closest(self):
        pass

    def attend_location(self, x, y, z):
        pass

    def gesture(self, name):
        print(f"   FURHAT {name.upper()}")

    def listen(self):
        pass

    def listen_stop(self):
        pass

    def on_hear(self, handler):
        pass

    def close(self):
        pass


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
        self.on_said = None              # on_said(key, text, t0, t1, completed)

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
            self.furhat.say(text)
        except Exception as e:
            self.log("say_error", str(e))
        finally:
            self.speaking = False
            self.tracker.robot_end()
        if self.on_said:
            self.on_said(key, text, self.speak_start, time.time(), not self.interrupted)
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
        return self.furhat.users()

    def calibrate_seats(self, participants):
        """Map the faces in view to participants, left to right. Extra faces
        (bystanders) are dropped, farthest first."""
        users = self.users()
        if len(users) < len(participants):
            self.log("seat_calibration_failed",
                     f"{len(users)} faces detected, {len(participants)} participants")
            return False
        users.sort(key=lambda u: (u.location.x ** 2 + u.location.z ** 2) ** 0.5)
        users = users[:len(participants)]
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
                self.furhat.attend_user(u.id)
            elif participant in self.seats:
                self.furhat.attend_location(*self.seats[participant])
            else:
                self.furhat.attend_closest()
            self.gaze_target = participant
        except Exception as e:
            self.log("attend_error", str(e))

    def attend_closest(self):
        try:
            self.furhat.attend_closest()
            self.gaze_target = None
        except Exception as e:
            self.log("attend_error", str(e))

    def nod(self):
        try:
            self.furhat.gesture("Nod")
        except Exception as e:
            self.log("gesture_error", str(e))


class FurhatAsr(threading.Thread):
    """Keeps Furhat listening while `active()` and reports (text, t0, t1).
    Furhat stops listening when it starts speaking; listening is restarted
    afterwards. Results that overlap robot speech are dropped (they are likely
    Furhat hearing itself)."""

    def __init__(self, furhat, tracker, on_text, active):
        super().__init__(daemon=True)
        self.furhat = furhat
        self.tracker = tracker
        self.on_text = on_text
        self.active = active             # callable -> bool
        self.last_request = 0.0
        furhat.on_hear(self._heard)

    def run(self):
        while True:
            now = time.time()
            if now - self.last_request > 1.0:
                if self.active() and not self.tracker.robot_speaking and not self.furhat.listening:
                    self.last_request = now
                    self.furhat.listen()
                elif not self.active() and self.furhat.listening:
                    self.last_request = now
                    self.furhat.listen_stop()
            time.sleep(0.1)

    def _heard(self, text, t0, t1):
        text = text.strip()
        if not text or self.tracker.robot_time(t0, t1) > 0:
            return
        self.on_text(text, t0, t1)
