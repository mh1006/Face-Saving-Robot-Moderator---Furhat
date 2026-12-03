"""
Sense: per-person voice activity.

Every source calls `sink(speaker, snr, dur)` once per audio frame, where
snr = frame RMS / that microphone's noise RMS. SpeechTracker turns those
frames into speech / no speech and computes speaking shares.

To plug in another way of telling speakers apart (diarization, a microphone
array's direction of arrival, ...), write a source that calls the same sink.
"""

import json
import os
import random
import socket
import threading
import time
import wave
from collections import deque

import numpy as np

import config as C


class SpeechTracker:
    def __init__(self, speakers):
        self.speakers = list(speakers)
        self.lock = threading.Lock()
        self.frames = {s: deque() for s in self.speakers}    # (t, dur, is_speech)
        self.last_speech = {s: 0.0 for s in self.speakers}
        self.latest_snr = {s: (0.0, 0.0) for s in self.speakers}
        self.robot_speaking = False
        self.robot_since = 0.0
        self.robot_speech = []                               # (start, end)
        self.unknown = set()
        self.last_voice_any = 0.0                            # speech by anyone (shared mic)
        self.live_within = 0.3                               # s, for speaking_now()

    # ---- input ------------------------------------------------------------
    def push(self, speaker, snr, dur=C.FRAME):
        now = time.time()
        with self.lock:
            if speaker not in self.frames:
                if speaker not in self.unknown:
                    self.unknown.add(speaker)
                    print(f"[voice] ignoring unknown speaker '{speaker}'")
                return
            if self.robot_speaking and C.MUTE_WHILE_ROBOT_SPEAKS:
                is_speech = False
            else:
                factor = C.NOISE_FACTOR * (C.ROBOT_SPEECH_EXTRA if self.robot_speaking else 1.0)
                is_speech = snr > factor
            if is_speech and C.CROSSTALK_RATIO > 0:
                for other, (t2, snr2) in self.latest_snr.items():
                    if other != speaker and now - t2 < C.CROSSTALK_WINDOW \
                            and snr2 > snr * C.CROSSTALK_RATIO:
                        is_speech = False
                        break
            self.latest_snr[speaker] = (now, snr)
            q = self.frames[speaker]
            q.append((now, dur, is_speech))
            if is_speech:
                self.last_speech[speaker] = now
            while q and q[0][0] < now - C.WINDOW - 10:
                q.popleft()

    def mark_voice(self, now=None):
        """Someone (not yet identified) is speaking."""
        self.last_voice_any = now or time.time()

    def note_live(self, speaker, now=None):
        """Early guess of who is speaking right now (before the utterance ends)."""
        if speaker in self.last_speech:
            self.last_speech[speaker] = max(self.last_speech[speaker], now or time.time())

    def add_speech(self, speaker, t0, t1):
        """Credit an identified stretch of speech to a speaker after the fact."""
        if speaker not in self.frames or t1 <= t0:
            return
        with self.lock:
            q = self.frames[speaker]
            for t in np.arange(t0, t1, C.FRAME):
                q.append((float(t), C.FRAME, True))
            self.last_speech[speaker] = max(self.last_speech[speaker], t1)

    def robot_begin(self):
        with self.lock:
            self.robot_speaking = True
            self.robot_since = time.time()

    def robot_end(self):
        now = time.time()
        with self.lock:
            self.robot_speaking = False
            self.robot_speech.append((self.robot_since, now))
            self.robot_speech = [(a, b) for a, b in self.robot_speech if b > now - C.WINDOW - 10]

    # ---- queries ----------------------------------------------------------
    def speech_time(self, speaker, t0, t1):
        with self.lock:
            return sum(d for t, d, s in self.frames[speaker] if s and t0 <= t <= t1)

    def robot_time(self, t0, t1):
        with self.lock:
            spans = list(self.robot_speech)
            if self.robot_speaking:
                spans.append((self.robot_since, t1))
        return sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in spans)

    def shares(self, now, since=0.0):
        """Speaker -> user speech / (window - robot speech); None if too little data.
        The window is clipped to `since` (start of the current round)."""
        start = max(now - C.WINDOW, since)
        denom = (now - start) - self.robot_time(start, now)
        if denom < C.MIN_DENOM:
            return {s: None for s in self.speakers}
        return {s: self.speech_time(s, start, now) / denom for s in self.speakers}

    def speaking_now(self, now, within=None):
        within = self.live_within if within is None else within
        return [s for s in self.speakers if now - self.last_speech[s] < within]

    def last_any_speech(self):
        return max(max(self.last_speech.values(), default=0.0), self.last_voice_any)

    def dominant_speaker(self, t0, t1):
        times = {s: self.speech_time(s, t0, t1) for s in self.speakers}
        best = max(times, key=times.get) if times else None
        return best if best and times[best] > 0 else None


# ---- local microphone -----------------------------------------------------------
class LocalMicSource:
    """One microphone = one speaker. Calibrates its own noise level."""

    def __init__(self, speaker, device, sink, record_dir=None):
        import sounddevice as sd
        self.speaker = speaker
        self.sink = sink
        self.noise = None
        self.calib = []
        self.t_start = None
        info = sd.query_devices(device, "input")
        self.rate = int(C.SAMPLE_RATE or info["default_samplerate"])
        self.name = info["name"]
        self.wav = None
        if record_dir:
            os.makedirs(record_dir, exist_ok=True)
            path = os.path.join(record_dir, f"{time.strftime('%Y%m%d_%H%M%S')}_{speaker}.wav")
            self.wav = wave.open(path, "wb")
            self.wav.setnchannels(1)
            self.wav.setsampwidth(2)
            self.wav.setframerate(self.rate)
        self.stream = sd.InputStream(device=device, channels=1, samplerate=self.rate,
                                     blocksize=int(self.rate * C.FRAME), callback=self._cb)

    def start(self):
        self.t_start = time.time()
        self.stream.start()
        print(f"[voice] {self.speaker}: '{self.name}' @ {self.rate} Hz, calibrating...")

    def stop(self):
        self.stream.stop()
        if self.wav:
            self.wav.close()

    @property
    def calibrated(self):
        return self.noise is not None

    def _cb(self, indata, frames, time_info, status):
        x = indata[:, 0]
        if self.wav:
            self.wav.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
        rms = float(np.sqrt(np.mean(x ** 2)))
        if self.noise is None:
            self.calib.append(rms)
            if time.time() - self.t_start >= C.CALIBRATION_S:
                self.noise = max(float(np.median(self.calib)), C.NOISE_FLOOR)
                print(f"[voice] {self.speaker}: noise_rms={self.noise:.4f}")
            return
        self.sink(self.speaker, rms / self.noise, frames / self.rate)


# ---- other laptops (mic_client.py) ------------------------------------------------
class UdpSource(threading.Thread):
    """Receives {"speaker", "snr", "dur"} packets from mic_client.py."""

    def __init__(self, sink, port=C.UDP_PORT):
        super().__init__(daemon=True)
        self.sink = sink
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.seen = set()

    def run(self):
        while True:
            try:
                data, addr = self.sock.recvfrom(1024)
                msg = json.loads(data)
                if msg["speaker"] not in self.seen:
                    self.seen.add(msg["speaker"])
                    print(f"[voice] remote mic for {msg['speaker']} from {addr[0]}")
                self.sink(msg["speaker"], float(msg["snr"]), float(msg.get("dur", C.FRAME)))
            except (ValueError, KeyError, OSError) as e:
                print(f"[voice] bad udp packet: {e}")


# ---- simulated voices -----------------------------------------------------------
class SimSource(threading.Thread):
    """Turn-taking simulation: one speaker at a time, silent while the robot speaks."""

    def __init__(self, speakers, sink, tracker, weights=None):
        super().__init__(daemon=True)
        self.speakers = speakers
        self.sink = sink
        self.tracker = tracker
        if weights is None:
            weights = {s: 1.0 for s in speakers}
            weights[speakers[-1]] = 0.1
        self.weights = [weights.get(s, 1.0) for s in speakers]

    def run(self):
        while True:
            who = random.choices(self.speakers, self.weights)[0]
            turn_end = time.time() + random.uniform(2, 6)
            while time.time() < turn_end:
                speaking = not self.tracker.robot_speaking
                for s in self.speakers:
                    self.sink(s, 10.0 if (s == who and speaking) else 0.5)
                time.sleep(C.FRAME)
            gap_end = time.time() + random.uniform(0.5, 2.5)
            while time.time() < gap_end:
                for s in self.speakers:
                    self.sink(s, 0.5)
                time.sleep(C.FRAME)
