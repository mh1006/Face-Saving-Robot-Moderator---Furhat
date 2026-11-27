"""
Sense (voiceprint mode): one shared microphone -> utterances -> speaker label
from enrolled voiceprints (+ text from local faster-whisper) -> SpeechTracker.

  * every speech frame marks "someone is speaking" at once (group silence, nods);
  * while an utterance is in progress, its last GAZE_LIVE_WINDOW s are matched
    every 0.4 s, so Furhat can look at the speaker before they finish;
  * when the utterance ends it is identified (split at voice changes) and its
    time is credited to the speaker(s); then on_utterance(...) is called.
"""

import os
import queue
import threading
import time

import numpy as np

import config as C
from mic_segmenter import SR, MicSegmenter


class VoiceprintSource:
    def __init__(self, participants, tracker, log, on_utterance, local_asr=False):
        if local_asr:
            from asr_local import LocalAsr  # sets up CUDA paths before torch is imported
        from speaker_id import SpeakerEncoder, VoiceProfiles
        self.participants = participants
        self.tracker = tracker
        self.log = log
        self.on_utterance = on_utterance
        print("Loading voiceprint model" + (" and speech recognition..." if local_asr else "..."))
        self.asr = LocalAsr(C.LOCAL_ASR_MODEL, cpu=C.LOCAL_ASR_CPU) if local_asr else None
        self.profiles = VoiceProfiles(SpeakerEncoder(), min_score=C.SPK_MIN_SCORE,
                                      min_margin=C.SPK_MIN_MARGIN)
        self.prompt = f"Participants: {', '.join(participants)}. Furhat."
        self.segments = queue.Queue()
        self.processing = False
        self.mic = MicSegmenter(C.SHARED_MIC, on_segment=lambda *s: self.segments.put(s),
                                factor=C.NOISE_FACTOR, end_silence=C.SEGMENT_END_SILENCE,
                                calib=C.CALIBRATION_S, preroll=0.5,
                                mute=lambda: tracker.robot_speaking,
                                on_voice=tracker.mark_voice)
        tracker.live_within = 1.0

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

    def enroll_robot(self, speak):
        """Record the robot's own voice while it speaks, enroll it as ROBOT_LABEL."""
        self.mic.start_recording()
        speak()
        _, speech = self.mic.stop_recording()
        if len(speech) >= SR * 2:
            self.enroll(C.ROBOT_LABEL, speech)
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
        while True:
            time.sleep(0.4)
            if not self.enrolled or self.tracker.robot_speaking:
                continue
            audio = self.mic.peek(C.GAZE_LIVE_WINDOW)
            if audio is None:
                continue
            emb = self.profiles.encoder.embed(audio)
            label = self.profiles.decide(self.profiles.score(emb))[0]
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
        ident = self.profiles.identify(audio) if self.profiles.names else \
            {"label": "?", "score": 0.0, "margin": 0.0, "reason": "not enrolled",
             "scores": {}, "turns": []}
        label = ident["label"]
        if label == C.ROBOT_LABEL:
            self.log("utterance_dropped", f"{t1 - t0:.1f} s, robot voice (score {ident['score']:.2f})")
            return
        turns = ident["turns"] or [(0.0, t1 - t0, label)]
        for i, (a, b, lab) in enumerate(turns):
            end = turns[i + 1][0] if i + 1 < len(turns) else t1 - t0
            if lab in self.participants:
                self.tracker.add_speech(lab, t0 + a, t0 + end)
        text = ""
        if self.asr:
            text, _, dropped = self.asr.transcribe(audio, prompt=self.prompt)
            if dropped:
                text = ""
        self.on_utterance(label, t0, t1, text, ident)
