"""
Sense (voiceprint mode): one shared microphone -> utterances -> speaker label
from enrolled voiceprints (+ text from local faster-whisper) -> SpeechTracker.

  * every speech frame marks "someone is speaking" at once (group silence);
  * while an utterance (segment) is in progress, its last SPK_WIN s are matched
    every SPK_HOP s: the label steers the gaze at once and is stored;
  * when the segment ends, its stored labels are smoothed into speaker runs
    (speaker_runs.py), speaking time is credited per run, Whisper's words are
    split by run, and on_utterance(...) is called once per participant line.
    Outsider and unsure text never reaches the transcript; the "segment" event
    in the session log keeps the raw labels and the dropped text.
"""

import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config as C
import speaker_runs
from mic_segmenter import SR, MicSegmenter


class VoiceprintSource:
    def __init__(self, participants, tracker, log, on_utterance, local_asr=False,
                 remote_asr=False):
        if local_asr:
            from asr_local import LocalAsr  # sets up CUDA paths before torch is imported
        from speaker_id import SpeakerEncoder, VoiceProfiles
        self.participants = participants
        self.tracker = tracker
        self.log = log
        self.on_utterance = on_utterance
        print("Loading voiceprint model" + (" and speech recognition..." if local_asr else "..."))
        self.asr = LocalAsr(C.LOCAL_ASR_MODEL, cpu=C.LOCAL_ASR_CPU) if local_asr else None
        if remote_asr:
            from asr_remote import RemoteAsr   # faster-whisper on another computer
            self.asr = RemoteAsr()
        self.profiles = VoiceProfiles(SpeakerEncoder(), min_score=C.SPK_MIN_SCORE,
                                      min_margin=C.SPK_MIN_MARGIN)
        self.prompt = f"Participants: {', '.join(participants)}. Furhat."
        self.segments = queue.Queue()
        self.processing = False
        self.ticks = {}                  # segment start -> [(time, label, best, score)]
        self.ticks_lock = threading.Lock()
        self.last_segment = (0.0, 0.0)   # (when it ended, its length): nods
        self.enroll_pool = ThreadPoolExecutor(max_workers=1)   # voiceprints, one at a time
        self.enroll_jobs = []
        self.mic = MicSegmenter(C.SHARED_MIC, on_segment=self._segment_ended,
                                factor=C.NOISE_FACTOR, end_silence=C.SEGMENT_END_SILENCE,
                                calib=C.CALIBRATION_S, preroll=0.5,
                                mute=lambda: tracker.robot_speaking,
                                on_voice=tracker.mark_voice)
        tracker.live_within = 1.0

    def _segment_ended(self, t0, t1, audio):
        self.last_segment = (time.time(), t1 - t0)
        self.segments.put((t0, t1, audio))

    @property
    def outsiders(self):
        return (C.ROBOT_LABEL,)

    @property
    def enrolled(self):
        return all(p in self.profiles.names for p in self.participants)

    def start(self):
        self.mic.start()
        self.log("shared_mic", f"'{self.mic.label}' @ {self.mic.rate} Hz")
        threading.Thread(target=self._worker, daemon=True).start()
        threading.Thread(target=self._live_guess, daemon=True).start()

    def stop(self):
        self.mic.stop()

    # ---- enrollment -------------------------------------------------------------
    def record_turn(self, ask_more):
        """Record one member's introduction until they pause naturally.
        ask_more() is called (once) if they stop early; recording pauses
        meanwhile. Returns 16 kHz speech."""
        chunks, asked = [], False
        start = time.time()
        self.mic.start_recording()
        while True:
            time.sleep(0.2)
            _, voiced, tail = self.mic.recording_stats()
            got = voiced + sum(len(c) for c in chunks) / SR
            elapsed = time.time() - start
            if got >= C.ENROLL_SECONDS and tail >= C.ENROLL_END_PAUSE:
                break
            if got >= C.ENROLL_MIN and tail >= C.ENROLL_END_PAUSE + 1.0:
                break
            if elapsed >= C.ENROLL_MAX and (tail >= C.ENROLL_MAX_PAUSE or elapsed >= C.ENROLL_MAX + 15):
                break
            if asked and got < C.ENROLL_MIN and tail >= C.ENROLL_ASK_PAUSE + 4.0:
                break
            if tail >= C.ENROLL_ASK_PAUSE and got < C.ENROLL_MIN and not asked:
                asked = True
                chunks.append(self.mic.stop_recording()[1])
                ask_more()
                self.mic.start_recording()
        chunks.append(self.mic.stop_recording()[1])
        return np.concatenate(chunks)

    def enroll(self, name, speech):
        if len(speech) < SR * 3:
            self.log("enroll_failed", f"{name}: only {len(speech) / SR:.1f} s of speech")
            return None
        meta = self.profiles.enroll(name, speech)
        self.log("enrolled", f"{name}: {meta}")
        return meta

    def enroll_async(self, name, speech):
        """Compute the voiceprint in the background, so Furhat can go on to the
        next person at once; wait_enrollments() waits for all of them."""
        self.enroll_jobs.append(self.enroll_pool.submit(self.enroll, name, speech))

    def wait_enrollments(self):
        for job in self.enroll_jobs:
            job.result()
        self.enroll_jobs = []

    def enroll_robot(self, speak):
        """Record the robot's own voice while it speaks, enroll it as ROBOT_LABEL."""
        self.mic.start_recording()
        speak()
        _, speech = self.mic.stop_recording()
        if len(speech) >= SR * 2:
            self.enroll_async(C.ROBOT_LABEL, speech)
        else:
            self.log("enroll_robot_skipped", f"robot voice barely audible ({len(speech) / SR:.1f} s)")

    def report(self):
        m = self.profiles.similarity_matrix()
        names = self.profiles.names
        rows = ["voiceprint similarity: " + "; ".join(
            f"{a}-{b} {m[(a, b)]:.2f}" for i, a in enumerate(names) for b in names[i + 1:])]
        rows += [f"WARNING {w}" for w in self.profiles.warnings()]
        for r in rows:
            self.log("voiceprints", r)

    def save(self):
        path = os.path.join("logs", "voiceprints", f"profiles_{time.strftime('%Y%m%d_%H%M%S')}.npz")
        self.profiles.save(path)
        self.log("voiceprints_saved", path)

    def load(self, path):
        self.profiles.load(path)
        missing = [p for p in self.participants if p not in self.profiles.names]
        self.log("voiceprints_loaded", f"{path}: {self.profiles.names}"
                 + (f" (missing {missing})" if missing else ""))

    # ---- live -------------------------------------------------------------------
    def _live_guess(self):
        """Every SPK_HOP s: one voiceprint on the last SPK_WIN s of the segment in
        progress. Used for the gaze at once, and stored for the segment's runs."""
        next_t = time.time()
        while True:
            next_t += C.SPK_HOP
            time.sleep(max(0.0, next_t - time.time()))
            if time.time() - next_t > C.SPK_HOP:
                next_t = time.time()             # fell behind: do not try to catch up
            if not self.enrolled or self.tracker.robot_speaking:
                continue
            got = self.mic.peek_segment(C.SPK_WIN)
            if got is None:
                continue
            start, audio = got
            now = time.time()
            label, best, score, _ = self.profiles.tier(
                self.profiles.score(self.profiles.encoder.embed(audio)),
                self.outsiders, C.SPK_OUTSIDER_SCORE)
            with self.ticks_lock:
                self.ticks.setdefault(start, []).append((now, label, best, score))
                for k in [k for k in self.ticks if k < now - 120]:
                    del self.ticks[k]
            if label in self.participants:
                self.tracker.note_live(label)

    @property
    def pending(self):
        """True while speech is still being segmented, identified or transcribed."""
        return (self.mic.buf is not None or not self.mic.out.empty()
                or not self.segments.empty() or self.processing)

    def _worker(self):
        while True:
            t0, t1, audio = self.segments.get()
            self.processing = True
            try:
                self._process(t0, t1, audio)
            except Exception as e:
                self.log("voiceprint_error", repr(e))
            finally:
                self.processing = False

    def _process(self, t0, t1, audio):
        if self.tracker.robot_time(t0, t1) > 0.5 * (t1 - t0):
            self.log("utterance_dropped", f"{t1 - t0:.1f} s, overlaps robot speech")
            return
        seg_len = len(audio) / SR
        with self.ticks_lock:
            ticks = self.ticks.pop(t0, [])
        if ticks:
            rel = [(t - t0, lab) for t, lab, _, _ in ticks]
            runs = speaker_runs.runs(rel, seg_len, C.SPK_WIN, C.SPK_MIN_RUN, C.SPK_MIN_OUTSIDER_RUN)
            raw = " ".join(lab if lab in ("?", "x") else lab[:3] for _, lab in rel)
        else:                            # shorter than SPK_WIN: one voiceprint of it all
            if not self.profiles.names or seg_len < self.profiles.min_dur:
                label, best, score = "?", "?", 0.0
            else:
                label, best, score, _ = self.profiles.tier(
                    self.profiles.score(self.profiles.encoder.embed(audio)),
                    self.outsiders, C.SPK_OUTSIDER_SCORE)
            runs = [(0.0, seg_len, label)]
            raw = f"whole {label} ({best} {score:.2f})"
        for a, b, lab in runs:
            if lab in self.participants:
                self.tracker.add_speech(lab, t0 + a, t0 + min(b, t1 - t0))
        words, why = [], "no ASR"
        if self.asr:
            words, _, why = self.asr.transcribe_words(audio, prompt=self.prompt)
        lines = speaker_runs.lines(runs, words)
        kept = [ln for ln in lines if ln[2] in self.participants]
        dropped = [f'{lab}: "{text}"' for _, _, lab, text in lines if lab not in self.participants]
        self.log("segment", f"{t1 - t0:.1f} s | labels {raw} | runs "
                 + " ".join(f"{lab}:{a:.1f}-{b:.1f}" for a, b, lab in runs)
                 + (f" | dropped {'; '.join(dropped)}" if dropped else "")
                 + (f" | ASR {why}" if why else ""))
        for a, b, lab, text in kept:
            self.on_utterance(lab, t0 + a, t0 + b, text, f"{b - a:.1f} s")
        if not self.asr:                 # no text: still report who spoke
            for a, b, lab in runs:
                if lab in self.participants:
                    self.on_utterance(lab, t0 + a, t0 + b, "", f"{b - a:.1f} s")
