"""
Live test of local speech recognition: microphone(s) -> voice activity ->
utterance segments -> faster-whisper -> "who said what" on screen.

    python asr_live.py                                   # default microphone
    python asr_live.py --mic Alex=7 --mic Sam=3          # two headsets, labelled
    python asr_live.py --model small --cpu               # laptop without NVIDIA GPU
    python asr_live.py --list-devices

Stay quiet for the first 2 s (noise calibration). Ctrl+C to stop.
With --save, segments and a transcript CSV go to logs/asr_live/.
"""

import argparse
import csv
import glob
import os
import queue
import sys
import threading
import time
import wave
from collections import deque
from math import gcd

for d in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
    os.add_dll_directory(d)
    os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

SR = 16000
FRAME = 0.03
PROMPT = "Furhat, boat trip, cooking class, escape room, price, date, location."
HALLUCINATIONS = {"thank you", "thank you for watching", "thanks for watching", "you",
                  "bye", "thank you very much", "subtitles by the amara.org community"}

SEGMENTS = queue.Queue()
LATEST = {}                                  # mic -> (time, snr), for crosstalk


class Mic:
    def __init__(self, name, device, args):
        self.name = name
        self.args = args
        info = sd.query_devices(device, "input")
        self.rate = int(info["default_samplerate"])
        self.label = info["name"]
        self.noise = None
        self.calib = []
        self.t0 = None
        self.preroll = deque(maxlen=max(1, int(args.preroll / FRAME)))
        self.buf = None                      # frames of the current utterance
        self.seg_start = self.last_voice = 0.0
        self.voiced = 0.0
        self.stream = sd.InputStream(device=device, channels=1, samplerate=self.rate,
                                     blocksize=int(self.rate * FRAME), callback=self.cb)

    def start(self):
        self.t0 = time.time()
        self.stream.start()
        print(f"[{self.name}] '{self.label}' @ {self.rate} Hz")

    def cb(self, indata, frames, time_info, status):
        x = indata[:, 0].copy()
        now = time.time()
        rms = float(np.sqrt(np.mean(x ** 2)))
        if self.noise is None:
            self.calib.append(rms)
            if now - self.t0 >= self.args.calib:
                self.noise = max(float(np.median(self.calib)), 0.002)
                print(f"[{self.name}] noise level {self.noise:.4f}, listening")
            return
        snr = rms / self.noise
        LATEST[self.name] = (now, snr)
        voice = snr > self.args.factor and not any(
            other != self.name and now - t < 0.1 and s > snr * self.args.crosstalk
            for other, (t, s) in LATEST.items())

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
        too_long = now - self.seg_start > self.args.max_seg
        if now - self.last_voice > self.args.end_silence or too_long:
            if self.voiced >= self.args.min_speech:
                audio = np.concatenate(self.buf)
                SEGMENTS.put((self.name, self.seg_start, self.last_voice, self.rate, audio))
            else:
                print(f"   ({self.name}: {self.voiced:.2f} s of sound, too short, skipped)")
            self.buf = None
            self.preroll.clear()


def to16k(audio, rate):
    if rate == SR:
        return audio.astype(np.float32)
    g = gcd(SR, rate)
    return resample_poly(audio, SR // g, rate // g).astype(np.float32)


def asr_worker(model, args, writer):
    n = 0
    while True:
        name, t0, t1, rate, audio = SEGMENTS.get()
        start = time.time()
        segs, _ = model.transcribe(to16k(audio, rate), language="en", beam_size=5,
                                   condition_on_previous_text=False,
                                   initial_prompt=None if args.no_prompt else PROMPT)
        segs = list(segs)
        done = time.time()
        text = " ".join(s.text.strip() for s in segs).strip()
        logprob = float(np.mean([s.avg_logprob for s in segs])) if segs else -9.0
        norm = "".join(c for c in text.lower() if c.isalnum() or c == " ").strip()
        dropped = ""
        if not text:
            dropped = "empty"
        elif norm in HALLUCINATIONS:
            dropped = "hallucination list"
        elif logprob < args.min_logprob:
            dropped = f"low confidence {logprob:.2f}"
        clock = time.strftime("%H:%M:%S", time.localtime(t0))
        info = f"{t1 - t0:4.1f} s, asr {done - start:.2f} s, ready {done - t1:.2f} s after speech end"
        if dropped:
            print(f"   [{clock}] {name}: (dropped: {dropped}) '{text}'  [{info}]")
        else:
            print(f"[{clock}] {name}: {text}   [{info}, logprob {logprob:.2f}]")
        if writer:
            n += 1
            path = os.path.join("logs", "asr_live", f"seg_{n:04d}_{name}.wav")
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            writer.writerow([f"{t0:.3f}", f"{t1:.3f}", name, text, f"{logprob:.2f}",
                             dropped, os.path.basename(path)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", action="append", default=[],
                    help="NAME=DEVICE (index or name substring); repeat for several mics")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--factor", type=float, default=3.0, help="speech = level above noise x this")
    ap.add_argument("--crosstalk", type=float, default=2.0,
                    help="ignore a mic while another is this many times louder")
    ap.add_argument("--end-silence", type=float, default=0.6)
    ap.add_argument("--min-speech", type=float, default=0.3)
    ap.add_argument("--max-seg", type=float, default=15.0)
    ap.add_argument("--preroll", type=float, default=0.3)
    ap.add_argument("--calib", type=float, default=2.0)
    ap.add_argument("--min-logprob", type=float, default=-0.8)
    ap.add_argument("--no-prompt", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    from faster_whisper import WhisperModel
    device, compute = ("cpu", "int8") if args.cpu else ("cuda", "float16")
    print(f"Loading {args.model} on {device}...")
    model = WhisperModel(args.model, device=device, compute_type=compute)
    model.transcribe(np.zeros(SR, dtype=np.float32), language="en")

    writer = None
    if args.save:
        os.makedirs(os.path.join("logs", "asr_live"), exist_ok=True)
        f = open(os.path.join("logs", "asr_live", f"transcript_{time.strftime('%Y%m%d_%H%M%S')}.csv"),
                 "w", newline="", encoding="utf-8")
        writer = csv.writer(f)
        writer.writerow(["t_start", "t_end", "speaker", "text", "logprob", "dropped", "audio"])

    specs = args.mic or ["me="]
    mics = []
    for spec in specs:
        name, _, dev = spec.partition("=")
        dev = int(dev) if dev.isdigit() else (dev or None)
        mics.append(Mic(name, dev, args))
    threading.Thread(target=asr_worker, args=(model, args, writer), daemon=True).start()
    print(f"Stay quiet for {args.calib:.0f} s...")
    for m in mics:
        m.start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        for m in mics:
            m.stream.stop()
        time.sleep(0.5)


if __name__ == "__main__":
    main()
