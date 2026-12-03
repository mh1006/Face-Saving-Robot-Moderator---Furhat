"""
Test of "who said what" with ONE microphone, no robot:
  1. enrollment: each person talks about themselves (~20 s) -> voiceprint
     (--check-name also looks for their name in the transcript);
  2. live: every utterance -> speaker label (voiceprint) + text (faster-whisper).

    python voice_id_test.py --names Alex,Sam
    python voice_id_test.py --names Alex,Sam --mic 7 --save
    python voice_id_test.py --profiles logs/voiceprints/profiles_xxx.npz    # skip enrollment
    python voice_id_test.py --names Alex,Sam --enroll-file Furhat=furhat.wav
    python voice_id_test.py --list-devices

Ctrl+C ends the live part and prints speaking time per person.
"""

import argparse
import csv
import difflib
import os
import queue
import threading
import time
import wave

from asr_local import TASK_PROMPT, LocalAsr  # sets up CUDA paths first
import numpy as np
import sounddevice as sd

from mic_segmenter import SR, MicSegmenter
from speaker_id import SpeakerEncoder, VoiceProfiles

OUT_DIR = os.path.join("logs", "voice_id")


def save_wav(path, audio):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def name_in_text(name, text):
    words = "".join(c.lower() if c.isalnum() else " " for c in text).split()
    target = name.lower()
    return any(w == target or difflib.SequenceMatcher(None, w, target).ratio() >= 0.75
               for w in words)


def enroll_person(mic, asr, profiles, name, names, args):
    while True:
        input(f"\n>>> {name}: press Enter, then talk about yourself, anything goes "
              f"(~{args.enroll_seconds:.0f} s of speech)... ")
        mic.start_recording()
        t_start = time.time()
        while True:
            total, voiced, tail = mic.recording_stats()
            bar = "#" * min(30, int(mic.level))
            print(f"\r    speech {voiced:4.1f}/{args.enroll_seconds:.0f} s   level {bar:<30}",
                  end="", flush=True)
            if (voiced >= args.enroll_seconds and tail >= 1.5) or total >= args.enroll_max:
                break
            time.sleep(0.2)
        full, speech = mic.stop_recording()
        print(f"\r    recorded {time.time() - t_start:.0f} s, {len(speech) / SR:.1f} s of speech"
              + " " * 30)
        if len(speech) < SR * 3:
            print("    Too little speech picked up. Speak louder / closer, or lower --factor.")
            continue
        text, _, _ = asr.transcribe(full, prompt=f"My name is {name}. Participants: {', '.join(names)}.")
        meta = profiles.enroll(name, speech)
        print(f"    heard: \"{text}\"")
        if args.check_name:
            found = name_in_text(name, text)
            print(f"    name check: {'OK, said ' + name if found else 'name not heard (check who spoke)'}")
        print(f"    voiceprint: {meta['windows']} windows, {meta['dropped']} dropped as outliers, "
              f"self-similarity {meta['self_sim']:.2f}")
        if args.save:
            save_wav(os.path.join(OUT_DIR, f"enroll_{name}.wav"), full)
        if input("    Enter = accept, r = redo: ").strip().lower() != "r":
            return


def print_matrix(profiles):
    names = profiles.names
    m = profiles.similarity_matrix()
    print("\nVoiceprint similarity (1 = identical; different people are usually < 0.4):")
    print("          " + "".join(f"{n[:8]:>9}" for n in names))
    for a in names:
        print(f"{a[:8]:>9} " + "".join(f"{m[(a, b)]:9.2f}" for b in names))
    for w in profiles.warnings():
        print("  WARNING:", w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", help="comma-separated, in enrollment (seat) order")
    ap.add_argument("--mic", default=None, help="input device index or name substring")
    ap.add_argument("--profiles", help="load voiceprints instead of enrolling")
    ap.add_argument("--enroll-file", action="append", default=[], help="NAME=path.wav (e.g. the robot)")
    ap.add_argument("--enroll-seconds", type=float, default=20.0)
    ap.add_argument("--enroll-max", type=float, default=45.0)
    ap.add_argument("--check-name", action="store_true",
                    help="look for the person's name in the enrollment transcript")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--factor", type=float, default=3.0)
    ap.add_argument("--end-silence", type=float, default=0.6)
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--min-margin", type=float, default=0.08)
    ap.add_argument("--save", action="store_true", help="save audio + transcript to logs/voice_id")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return
    if not (args.names or args.profiles):
        ap.error("--names or --profiles is required")
    if args.save:
        os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading speech recognition and voiceprint models...")
    asr = LocalAsr(args.model, cpu=args.cpu)
    profiles = VoiceProfiles(SpeakerEncoder(), min_score=args.min_score, min_margin=args.min_margin)

    live = threading.Event()
    segments = queue.Queue()
    dev = int(args.mic) if args.mic and args.mic.isdigit() else args.mic
    mic = MicSegmenter(dev, on_segment=lambda t0, t1, a: live.is_set() and segments.put((t0, t1, a)),
                       factor=args.factor, end_silence=args.end_silence)
    print(f"Microphone: '{mic.label}' @ {mic.rate} Hz. Stay quiet for 2 s...")
    mic.start()
    while not mic.calibrated:
        time.sleep(0.1)
    print(f"Noise level {mic.noise:.4f}")

    # ---- enrollment ----
    if args.profiles:
        profiles.load(args.profiles)
        print(f"Loaded voiceprints for {', '.join(profiles.names)} from {args.profiles}")
    else:
        names = args.names.split(",")
        for name in names:
            enroll_person(mic, asr, profiles, name, names, args)
    for spec in args.enroll_file:
        from faster_whisper import decode_audio
        name, _, path = spec.partition("=")
        meta = profiles.enroll(name, decode_audio(path, SR))
        print(f"Enrolled {name} from {path}: {meta}")
    print_matrix(profiles)
    if not args.profiles:
        path = os.path.join("logs", "voiceprints", f"profiles_{time.strftime('%Y%m%d_%H%M%S')}.npz")
        profiles.save(path)
        print(f"Voiceprints saved to {path} (biometric data: delete after testing)")

    # ---- live ----
    writer = None
    if args.save:
        f = open(os.path.join(OUT_DIR, f"transcript_{time.strftime('%Y%m%d_%H%M%S')}.csv"),
                 "w", newline="", encoding="utf-8")
        writer = csv.writer(f)
        writer.writerow(["t_start", "t_end", "speaker", "score", "margin", "reason",
                         "scores", "text", "asr_dropped", "audio"])
    prompt = f"Participants: {', '.join(profiles.names)}. {TASK_PROMPT}"
    talk = {}
    input("\nEnrollment done. Press Enter to start the live test, then talk freely "
          "(Ctrl+C to stop)... ")
    live.set()
    print("Listening.\n")
    n = 0
    try:
        while True:
            try:
                t0, t1, audio = segments.get(timeout=0.5)
            except queue.Empty:
                continue
            ident = profiles.identify(audio)
            text, logprob, dropped = asr.transcribe(audio, prompt=prompt)
            ready = time.time() - t1
            lab = ident["label"]
            talk[lab] = talk.get(lab, 0.0) + (t1 - t0)
            clock = time.strftime("%H:%M:%S", time.localtime(t0))
            who = f"{lab:<8}" if lab != "?" else f"{'?':<8}"
            conf = (f"({ident['score']:.2f}, margin {ident['margin']:+.2f})" if ident["scores"]
                    else "")
            said = text if not dropped else f"(asr dropped: {dropped}) '{text}'"
            print(f"[{clock}] {who} {conf:<24} | {said}")
            details = "  ".join(f"{k} {v:.2f}" for k, v in ident["scores"].items())
            extra = f"   {t1 - t0:.1f} s, ready {ready:.1f} s after speech end"
            if ident["reason"]:
                extra += f", {ident['reason']}"
            print(f"{'':11}scores: {details}{extra}")
            if ident["turns"]:
                print(f"{'':11}voice changes inside: "
                      + " | ".join(f"{a:.0f}-{b:.0f} s {l}" for a, b, l in ident["turns"]))
            if writer:
                n += 1
                wav = f"seg_{n:04d}_{lab if lab != '?' else 'unknown'}.wav"
                save_wav(os.path.join(OUT_DIR, wav), audio)
                writer.writerow([f"{t0:.3f}", f"{t1:.3f}", lab, f"{ident['score']:.3f}",
                                 f"{ident['margin']:.3f}", ident["reason"], details, text,
                                 dropped, wav])
    except KeyboardInterrupt:
        pass
    finally:
        mic.stop()
        total = sum(talk.values()) or 1.0
        print("\nSpeaking time by label:")
        for lab, t in sorted(talk.items(), key=lambda kv: -kv[1]):
            print(f"  {lab:<8} {t:6.1f} s  {t / total:5.0%}")


if __name__ == "__main__":
    main()
