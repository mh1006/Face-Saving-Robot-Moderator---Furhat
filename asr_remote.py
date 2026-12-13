"""
Speech recognition on another computer: each utterance is sent to
asr_server.py (running where the NVIDIA GPU is) and the words come back.
Same method as asr_local.LocalAsr.transcribe_words, so voiceprint_source.py
can use either one. Use it with:  python moderator.py --voice voiceprint --asr remote

    python asr_remote.py                  # check the connection and the delay
    python asr_remote.py talk.wav         # ... and transcribe a 16 kHz mono WAV

Address: config.REMOTE_ASR_URL. Password: REMOTE_ASR_TOKEN_ENV ("ASR_TOKEN"),
the same on both computers, in api_keys.py (ASR_TOKEN = "...") or the environment.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

import config as C

SR = 16000


def asr_token():
    """Password from api_keys.py (git-ignored), else from the environment."""
    try:
        import api_keys
    except ImportError:
        api_keys = None
    tok = str(getattr(api_keys, C.REMOTE_ASR_TOKEN_ENV, "") or "").strip()
    return tok or os.environ.get(C.REMOTE_ASR_TOKEN_ENV, "").strip()


class RemoteAsr:
    def __init__(self, url=None, timeout=None):
        self.url = (url or C.REMOTE_ASR_URL).rstrip("/")
        self.timeout = timeout or C.REMOTE_ASR_TIMEOUT
        self.token = asr_token()
        if not self.token:
            raise SystemExit(f"No password for the ASR server: put {C.REMOTE_ASR_TOKEN_ENV} = \"...\" "
                             f"in api_keys.py (or set the environment variable).")
        self.last_ms = None              # round trip of the last request
        try:
            ms = self.ping()
        except ValueError as e:
            raise SystemExit(f"ASR server {self.url}: {e}")
        except (urllib.error.URLError, OSError) as e:
            raise SystemExit(f"ASR server {self.url} not reachable: {e}\n"
                             f"Is asr_server.py running there, and is the port forwarded?")
        print(f"Remote speech recognition at {self.url}: {ms:.0f} ms round trip")

    def _request(self, path, body=None, headers=None):
        h = {"X-ASR-Token": self.token}
        h.update(headers or {})
        req = urllib.request.Request(self.url + path, data=body, headers=h,
                                     method="GET" if body is None else "POST")
        t = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                reply = json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise ValueError("wrong password (ASR_TOKEN differs between the computers)")
            raise
        self.last_ms = (time.time() - t) * 1000
        return reply

    def ping(self):
        self._request("/ping")
        return self.last_ms

    def transcribe_words(self, audio, prompt=""):
        """audio: 16 kHz float32. Returns (words, logprob, dropped_reason or ""),
        words = [(start s, end s, text)], as LocalAsr.transcribe_words. On a
        network error: no words and the reason, so the session goes on."""
        pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype("<i2").tobytes()
        try:
            r = self._request("/transcribe_words", pcm,
                              {"Content-Type": "application/octet-stream",
                               "X-ASR-Prompt": urllib.parse.quote(prompt or "")})
        except (urllib.error.URLError, OSError, ValueError) as e:
            return [], -9.0, f"remote error: {e}"
        words = [(float(a), float(b), str(t)) for a, b, t in r.get("words", [])]
        return words, float(r.get("logprob", -9.0)), r.get("why", "")


def main():
    asr = RemoteAsr()
    pings = [asr.ping() for _ in range(5)]
    print(f"ping: {min(pings):.0f}-{max(pings):.0f} ms")
    if len(sys.argv) > 1:
        import wave
        with wave.open(sys.argv[1]) as w:
            if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise SystemExit("needs a 16 kHz mono 16-bit WAV")
            audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    else:
        audio = np.zeros(3 * SR, dtype=np.float32)       # 3 s of silence: tests the whole path
    t = time.time()
    words, logprob, why = asr.transcribe_words(audio)
    print(f"{len(audio) / SR:.1f} s of audio -> {(time.time() - t) * 1000:.0f} ms "
          f"(model + network) | {why or ''.join(w for _, _, w in words).strip()}")


if __name__ == "__main__":
    main()
