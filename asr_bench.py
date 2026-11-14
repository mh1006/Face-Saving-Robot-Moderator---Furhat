"""
Compare local faster-whisper models on your own audio: speed, GPU memory, text.

    python asr_bench.py logs/asr_test/jfk.flac
    python asr_bench.py --record 30 --device-in 7           # record a test with your headset
    python asr_bench.py talk.wav --models small,large-v3-turbo --ref "what was said"
    python asr_bench.py talk.wav --cpu                       # int8 on CPU (no GPU laptops)
"""

import argparse
import glob
import os
import subprocess
import sys
import time

# Windows: make the pip-installed CUDA libraries (nvidia-cublas-cu12, nvidia-cudnn-cu12) findable.
for d in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
    os.add_dll_directory(d)
    os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel, decode_audio  # noqa: E402

SR = 16000
PROMPT = "Furhat, boat trip, cooking class, escape room, price, date, location."


def record(seconds, device):
    import sounddevice as sd
    import wave
    import numpy as np
    print(f"Recording {seconds} s from device {device}... speak now.")
    x = sd.rec(int(seconds * SR), samplerate=SR, channels=1, device=device, dtype="float32")
    sd.wait()
    os.makedirs("logs/asr_test", exist_ok=True)
    path = f"logs/asr_test/rec_{time.strftime('%Y%m%d_%H%M%S')}.wav"
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x[:, 0], -1, 1) * 32767).astype(np.int16).tobytes())
    print("Saved", path)
    return path


def gpu_mem_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def wer(ref, hyp):
    norm = lambda s: "".join(c.lower() if c.isalnum() or c == "'" else " " for c in s).split()
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def transcribe(model, audio, prompt):
    t0 = time.time()
    segs, _ = model.transcribe(audio, language="en", beam_size=5, vad_filter=False,
                               condition_on_previous_text=False, initial_prompt=prompt)
    segs = list(segs)
    return segs, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--models", default="small,medium,large-v3-turbo")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--record", type=float)
    ap.add_argument("--device-in", default=None, help="input device for --record")
    ap.add_argument("--ref", help="reference transcript, to compute word error rate")
    ap.add_argument("--no-prompt", action="store_true")
    args = ap.parse_args()

    files = list(args.files)
    if args.record:
        dev = int(args.device_in) if args.device_in and args.device_in.isdigit() else args.device_in
        files.append(record(args.record, dev))
    if not files:
        ap.error("give audio files or --record SECONDS")

    device, compute = ("cpu", "int8") if args.cpu else ("cuda", "float16")
    prompt = None if args.no_prompt else PROMPT
    results = []
    for name in args.models.split(","):
        mem0 = gpu_mem_mb()
        t0 = time.time()
        model = WhisperModel(name, device=device, compute_type=compute)
        load = time.time() - t0
        mem = (gpu_mem_mb() - mem0) if mem0 is not None and not args.cpu else None
        transcribe(model, decode_audio(files[0], SR)[:SR * 2], prompt)  # warm-up
        print(f"\n=== {name} ({device}/{compute}) load {load:.1f} s"
              + (f", GPU memory +{mem} MB" if mem else ""))
        for f in files:
            audio = decode_audio(f, SR)
            dur = len(audio) / SR
            segs, t = transcribe(model, audio, prompt)
            short, t_short = transcribe(model, audio[:SR * 3], prompt)
            text = " ".join(s.text.strip() for s in segs)
            line = (f"{os.path.basename(f)}: {dur:.1f} s audio in {t:.2f} s (RTF {t / dur:.2f}); "
                    f"3 s utterance in {t_short:.2f} s")
            if args.ref:
                line += f"; WER {wer(args.ref, text):.1%}"
            print(line)
            for s in segs:
                print(f"  [{s.start:5.1f}-{s.end:5.1f}] logprob {s.avg_logprob:5.2f} "
                      f"no_speech {s.no_speech_prob:.2f} | {s.text.strip()}")
            results.append((name, os.path.basename(f), t / dur, t_short))
        del model

    print("\nmodel             file                     RTF   3s-utterance latency")
    for name, f, rtf, ts in results:
        print(f"{name:<17} {f:<24} {rtf:5.2f}   {ts:.2f} s")


if __name__ == "__main__":
    main()
