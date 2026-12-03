"""
Local speech recognition with faster-whisper, with filters against Whisper's
habit of inventing text ("Thank you.") on noise.
"""

import glob
import os
import sys

# Windows: make the pip-installed CUDA libraries (nvidia-cublas-cu12, nvidia-cudnn-cu12) findable.
for _d in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
    os.add_dll_directory(_d)
    os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
# ctranslate2 and torch each ship an OpenMP runtime.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402

SR = 16000
TASK_PROMPT = "Furhat, boat trip, cooking class, escape room, price, date, location."
HALLUCINATIONS = {"thank you", "thank you for watching", "thanks for watching", "you",
                  "bye", "thank you very much", "subtitles by the amaraorg community"}


class LocalAsr:
    def __init__(self, model="large-v3-turbo", cpu=False, min_logprob=-0.8):
        from faster_whisper import WhisperModel
        device, compute = ("cpu", "int8") if cpu else ("cuda", "float16")
        self.model = WhisperModel(model, device=device, compute_type=compute)
        self.min_logprob = min_logprob
        self.model.transcribe(np.zeros(SR, dtype=np.float32), language="en")

    def transcribe_words(self, audio, prompt=TASK_PROMPT):
        """Like transcribe(), with word timestamps. Returns (words, logprob,
        dropped_reason or ""); words = [(start s, end s, text)] from the start
        of `audio`, each text with its leading space, empty if dropped."""
        segs, _ = self.model.transcribe(audio, language="en", beam_size=5, word_timestamps=True,
                                        condition_on_previous_text=False, initial_prompt=prompt)
        segs = list(segs)
        text = " ".join(s.text.strip() for s in segs).strip()
        logprob = float(np.mean([s.avg_logprob for s in segs])) if segs else -9.0
        norm = "".join(c for c in text.lower() if c.isalnum() or c == " ").strip()
        if not text:
            return [], logprob, "empty"
        if norm in HALLUCINATIONS:
            return [], logprob, "hallucination list"
        if logprob < self.min_logprob:
            return [], logprob, f"low confidence {logprob:.2f}"
        words = [(float(w.start), float(w.end), w.word) for s in segs for w in (s.words or [])]
        return words, logprob, ""

    def transcribe(self, audio, prompt=TASK_PROMPT):
        """audio: 16 kHz float32. Returns (text, logprob, dropped_reason or "")."""
        segs, _ = self.model.transcribe(audio, language="en", beam_size=5,
                                        condition_on_previous_text=False, initial_prompt=prompt)
        segs = list(segs)
        text = " ".join(s.text.strip() for s in segs).strip()
        logprob = float(np.mean([s.avg_logprob for s in segs])) if segs else -9.0
        norm = "".join(c for c in text.lower() if c.isalnum() or c == " ").strip()
        if not text:
            return text, logprob, "empty"
        if norm in HALLUCINATIONS:
            return text, logprob, "hallucination list"
        if logprob < self.min_logprob:
            return text, logprob, f"low confidence {logprob:.2f}"
        return text, logprob, ""
