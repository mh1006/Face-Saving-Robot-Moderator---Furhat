"""
One microphone -> voice activity -> utterance segments (16 kHz float32).

Two modes:
  segmenting (default): calls on_segment(t_start, t_end, audio) per utterance
  recording           : start_recording() ... stop_recording() collects
                        audio for enrollment, with the speech parts marked
"""

import queue
import threading
import time
from collections import deque
from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

SR = 16000
FRAME = 0.03


def to16k(audio, rate):
    if rate == SR:
        return audio.astype(np.float32)
    g = gcd(SR, rate)
    return resample_poly(audio, SR // g, rate // g).astype(np.float32)


class MicSegmenter:
    def __init__(self, device=None, on_segment=None, factor=3.0, end_silence=0.6,
                 min_speech=0.3, max_seg=15.0, preroll=0.3, calib=2.0,
                 mute=None, on_voice=None):
        """mute(): True while input must be ignored (e.g. the robot speaks);
        recording mode ignores it. on_voice(now): called on every speech frame."""
        info = sd.query_devices(device, "input")
        self.rate = int(info["default_samplerate"])
        self.label = info["name"]
        self.on_segment = on_segment
        self.mute = mute
        self.on_voice = on_voice
        self.factor, self.end_silence, self.min_speech = factor, end_silence, min_speech
        self.max_seg, self.calib = max_seg, calib
        self.noise = None
        self.calib_levels = []
        self.t0 = None
        self.level = 0.0                     # last frame level / noise, for meters
        self.preroll = deque(maxlen=max(1, int(preroll / FRAME)))
        self.buf = None
        self.seg_start = self.last_voice = 0.0
        self.voiced = 0.0
        self.lock = threading.Lock()
        self.rec = None                      # [(frame, is_voice)] while recording
        self.out = queue.Queue()             # resampling + on_segment run off the audio thread
        self.stream = sd.InputStream(device=device, channels=1, samplerate=self.rate,
                                     blocksize=int(self.rate * FRAME), callback=self._cb)

    # ---- control ----------------------------------------------------------------
    def start(self):
        self.t0 = time.time()
        threading.Thread(target=self._deliver, daemon=True).start()
        self.stream.start()

    def _deliver(self):
        while True:
            t0, t1, raw = self.out.get()
            self.on_segment(t0, t1, to16k(raw, self.rate))

    def stop(self):
        self.stream.stop()

    @property
    def calibrated(self):
        return self.noise is not None

    def start_recording(self):
        with self.lock:
            self.rec = []
            self.buf = None

    def recording_stats(self):
        """(total seconds, voiced seconds, seconds since last voice)."""
        with self.lock:
            rec = list(self.rec or [])
        voiced = sum(FRAME for _, v in rec if v)
        silent_tail = 0.0
        for _, v in reversed(rec):
            if v:
                break
            silent_tail += FRAME
        return len(rec) * FRAME, voiced, silent_tail

    def stop_recording(self, pad=0.15):
        """Returns (full audio, speech-only audio), both 16 kHz."""
        with self.lock:
            rec, self.rec = self.rec or [], None
        if not rec:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        voice = np.array([v for _, v in rec])
        p = int(pad / FRAME)
        keep = np.convolve(voice, np.ones(2 * p + 1), mode="same") > 0 if p else voice
        full = np.concatenate([x for x, _ in rec])
        speech = np.concatenate([x for (x, _), k in zip(rec, keep) if k]) if keep.any() \
            else np.zeros(0, np.float32)
        return to16k(full, self.rate), to16k(speech, self.rate)

    # ---- audio callback -------------------------------------------------------------
    def _cb(self, indata, frames, time_info, status):
        x = indata[:, 0].copy()
        now = time.time()
        rms = float(np.sqrt(np.mean(x ** 2)))
        if self.noise is None:
            self.calib_levels.append(rms)
            if now - self.t0 >= self.calib:
                self.noise = max(float(np.median(self.calib_levels)), 0.002)
            return
        self.level = rms / self.noise
        voice = self.level > self.factor
        with self.lock:
            if self.rec is not None:
                self.rec.append((x, voice))
                return
        if voice and self.mute and self.mute():
            voice = False
        if voice and self.on_voice:
            self.on_voice(now)
        self._segment(x, voice, now)

    def peek(self, seconds):
        """Last `seconds` of the utterance in progress (16 kHz), or None."""
        got = self.peek_segment(seconds)
        return got[1] if got else None

    def peek_segment(self, seconds):
        """(start time of the utterance in progress, its last `seconds` at 16 kHz),
        or None if no utterance is in progress or it is shorter than `seconds`."""
        buf, start = self.buf, self.seg_start
        if buf is None or time.time() - start < seconds:
            return None
        n = int(seconds / FRAME)
        return start, to16k(np.concatenate(list(buf[-n:])), self.rate)

    def _segment(self, x, voice, now):
        if self.buf is None:
            self.preroll.append(x)
            if voice:
                self.buf = list(self.preroll)
                self.seg_start = now - len(self.preroll) * FRAME
                self.last_voice = now
                self.voiced = FRAME
            return
        self.buf.append(x)
        if voice:
            self.last_voice = now
            self.voiced += FRAME
        if now - self.last_voice > self.end_silence or now - self.seg_start > self.max_seg:
            if self.voiced >= self.min_speech and self.on_segment:
                self.out.put((self.seg_start, self.last_voice, np.concatenate(self.buf)))
            self.buf = None
            self.preroll.clear()
