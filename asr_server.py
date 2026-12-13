"""
Speech recognition server: runs faster-whisper (asr_local.LocalAsr) on this
computer's GPU for a moderator that runs on another computer (asr_remote.py).

    python asr_server.py                  # port config.ASR_SERVER_PORT, model config.LOCAL_ASR_MODEL
    python asr_server.py --port 8765 --cpu

The router must forward the port to this computer. Requests without the right
password (header X-ASR-Token = ASR_TOKEN from api_keys.py or the environment,
the same on both computers) are refused. Audio is not saved here.
"""

import argparse
import hmac
import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config as C
from asr_local import SR, LocalAsr       # sets up the CUDA paths first
from asr_remote import asr_token

import numpy as np  # noqa: E402

MAX_SECONDS = 60                         # longer bodies are refused (segments end after 15 s)


def make_handler(asr, token):
    lock = threading.Lock()              # one GPU: one utterance at a time

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            if hmac.compare_digest(self.headers.get("X-ASR-Token", ""), token):
                return True
            self._reply(403, {"error": "wrong password"})
            print(f"{time.strftime('%H:%M:%S')} refused {self.client_address[0]} (wrong password)")
            return False

        def do_GET(self):
            if self.path != "/ping":
                return self._reply(404, {"error": "unknown path"})
            if self._authorized():
                self._reply(200, {"ok": True})

        def do_POST(self):
            if self.path != "/transcribe_words":
                return self._reply(404, {"error": "unknown path"})
            if not self._authorized():
                return
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > MAX_SECONDS * SR * 2:
                return self._reply(413, {"error": f"audio must be 0-{MAX_SECONDS} s"})
            audio = np.frombuffer(self.rfile.read(n), "<i2").astype(np.float32) / 32768
            prompt = urllib.parse.unquote(self.headers.get("X-ASR-Prompt", ""))
            t = time.time()
            with lock:
                words, logprob, why = (asr.transcribe_words(audio, prompt=prompt) if prompt
                                       else asr.transcribe_words(audio))
            ms = (time.time() - t) * 1000
            print(f"{time.strftime('%H:%M:%S')} {len(audio) / SR:4.1f} s audio, {ms:4.0f} ms, "
                  f"{len(words)} words{' | ' + why if why else ''}")
            self._reply(200, {"words": words, "logprob": logprob, "why": why, "ms": round(ms)})

        def log_message(self, *args):    # quiet: one line per request is printed above
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=C.ASR_SERVER_PORT)
    ap.add_argument("--model", default=C.LOCAL_ASR_MODEL)
    ap.add_argument("--cpu", action="store_true", help="no NVIDIA GPU (use a small model)")
    args = ap.parse_args()
    token = asr_token()
    if not token:
        raise SystemExit(f"No password: put {C.REMOTE_ASR_TOKEN_ENV} = \"...\" in api_keys.py "
                         f"(or set the environment variable), the same on both computers.")
    print(f"Loading {args.model} ...")
    asr = LocalAsr(args.model, cpu=args.cpu)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(asr, token))
    print(f"ASR server listening on port {args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
