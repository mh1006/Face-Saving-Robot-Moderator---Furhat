"""
DD2413 Lab 1 - single-user version of the intervention policies
(aligned with Proposal.docx Section 3; all robot lines pre-written, no LLM).

Sense : Furhat detects the user (camera / virtual user); laptop or headset
        microphone measures the user's speaking share over a rolling window.
Plan  : rule-based trigger (share below threshold, cooldown, silence first);
        policy A / B / C switched live by key; Wizard-of-Oz key for C credit.
Act   : Furhat greets, gazes, nods, and says the B or C lines.

Setup (Windows cmd, once):
    pip install furhat-remote-api sounddevice numpy
Run (simulator + Remote API running, one user in the Dashboard):
    python lab1_furhat.py

Keys (press in this terminal window):
    a / b / c   switch policy A (passive) / B (direct) / C (face-saving)
    1 / 2 / 3   experimenter selects topic (see TOPICS)
    r           experimenter marks: the user raised a point about the topic
    q           quit

All numbers marked (proposed) are starting values, to be tuned in the pilot.
"""

import csv
import sys
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
from furhat_remote_api import FurhatRemoteAPI

try:
    import msvcrt  # Windows: non-blocking key presses
except ImportError:
    msvcrt = None

# ---- settings ---------------------------------------------------------------
FURHAT_IP = "localhost"         # lab robot: change to its IP
USER_NAME = "Alex"              # entered before the session

WINDOW = 60.0                   # rolling window for speaking share, s (proposed)
THRESHOLD = 0.20                # trigger when share below this (proposed)
COOLDOWN = 60.0                 # min time between interventions, s (proposed)
SILENCE_BEFORE = 1.5            # silence required before intervening, s (proposed)
MIN_DENOM = 20.0                # no trigger if (window - Furhat speech) < this, s (proposed)
B_WAIT = 8.0                    # B waits up to this long for an answer, s
C_PAUSE = 4.0                   # C leaves this pause after the invite, s
CREDIT_EXPIRES = 10.0           # a pending C credit is dropped after this, s (proposed)
USER_GONE_AFTER = 3.0           # user counted as left after this, s (proposed)
NOD_EVERY = 8.0                 # nod at most this often while the user speaks, s (proposed)

SAMPLE_RATE = 16000
FRAME = 0.03                    # 30 ms audio frames
NOISE_FACTOR = 3.0              # speech = RMS above noise level x this (proposed)

TOPICS = {"1": "the price", "2": "the date", "3": "the location"}

LINES = {
    "greet": "Hi {name}, nice to meet you. I am Furhat, and I may join in.",
    "scenario": (
        "Imagine your team is planning a day out. There are three plans: "
        "a boat trip, a cooking class, or an escape room. "
        "Please think aloud about which plan you would choose and why."
    ),
    "B_topic": "{name}, what do you think about {topic}?",
    "B_plain": "{name}, what do you think?",
    "C_invite": "I would like to hear any other angles, take your time.",
    # Single-user line. The three-person study uses:
    # "I heard {name} raise a point about {topic}. How do the others see that?"
    "C_credit": "I heard you raise a point about {topic}. "
                "Let's look at how each plan handles that.",
    "welcome_back": "Welcome back.",
    "bye": "Thank you, goodbye.",
}
# -----------------------------------------------------------------------------


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.frames = deque()            # (time, is_user_speech)
        self.furhat_speech = []          # (start, end) intervals
        self.furhat_speaking = False
        self.last_user_speech = 0.0
        self.noise_rms = None
        self.policy = "A"
        self.policy_start = time.time()
        self.last_intervention = -1e9
        self.topic = None
        self.pending_credit = None       # time the experimenter pressed r
        self.last_nod = 0.0


S = State()
LOG_FILE = f"lab1_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"


def log(event, detail=""):
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {event} {detail}")
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([f"{t:.3f}", S.policy, event, detail])


# ---- Sense: microphone ---------------------------------------------------------
def audio_callback(indata, frames, time_info, status):
    rms = float(np.sqrt(np.mean(indata[:, 0] ** 2)))
    now = time.time()
    with S.lock:
        if S.noise_rms is None:          # still calibrating
            S.frames.append((now, rms))
            return
        # Ignore the microphone while Furhat speaks, so its own voice
        # is not counted as user speech (limitation: no barge-in yet).
        is_speech = (not S.furhat_speaking) and rms > S.noise_rms * NOISE_FACTOR
        S.frames.append((now, is_speech))
        if is_speech:
            S.last_user_speech = now
        while S.frames and S.frames[0][0] < now - WINDOW - 5:
            S.frames.popleft()


def calibrate(seconds=3.0):
    print(f"Calibrating microphone: stay quiet for {seconds:.0f} s...")
    time.sleep(seconds)
    with S.lock:
        levels = [v for _, v in S.frames]
        S.noise_rms = max(float(np.median(levels)) if levels else 0.005, 0.002)
        S.frames.clear()
    log("calibrated", f"noise_rms={S.noise_rms:.4f}")


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def speaking_share(now):
    """User speech time / (window - Furhat speech time). None if not computable."""
    start = now - WINDOW
    with S.lock:
        user_t = sum(FRAME for t, s in S.frames if t >= start and s)
        furhat_t = sum(overlap(a, b, start, now) for a, b in S.furhat_speech)
    denom = WINDOW - furhat_t
    if denom < MIN_DENOM:
        return None
    return user_t / denom


# ---- Act ---------------------------------------------------------------------------
def speak(furhat, key, **kw):
    text = LINES[key].format(name=USER_NAME, **kw)
    log("say", f"{key}: {text}")
    with S.lock:
        S.furhat_speaking = True
    t0 = time.time()
    try:
        furhat.say(text=text, blocking=True)
    finally:
        t1 = time.time()
        with S.lock:
            S.furhat_speaking = False
            S.furhat_speech.append((t0, t1))
            S.furhat_speech = [(a, b) for a, b in S.furhat_speech if b > t1 - WINDOW - 5]


def intervene_B(furhat):
    furhat.attend(user="CLOSEST")
    if S.topic:
        speak(furhat, "B_topic", topic=S.topic)
    else:
        speak(furhat, "B_plain")
    t_end = time.time()
    while time.time() - t_end < B_WAIT:          # wait, do not repeat
        if S.last_user_speech > t_end:
            log("B_answered", f"after {S.last_user_speech - t_end:.1f} s")
            return
        time.sleep(0.1)
    log("B_no_answer")


def intervene_C(furhat, now):
    credit_ok = S.pending_credit is not None and now - S.pending_credit <= CREDIT_EXPIRES
    if credit_ok and S.topic:
        speak(furhat, "C_credit", topic=S.topic)
    else:
        speak(furhat, "C_invite")
        time.sleep(C_PAUSE)
    S.pending_credit = None


# ---- Plan --------------------------------------------------------------------------
def ready_to_intervene(now):
    if S.policy == "A":
        return False, "policy A"
    if now - S.policy_start < WINDOW:
        return False, "window not full"
    if now - S.last_intervention < COOLDOWN:
        return False, "cooldown"
    if now - S.last_user_speech < SILENCE_BEFORE:
        return False, "user speaking"
    return True, ""


def handle_key(k, now):
    if k in ("a", "b", "c"):
        S.policy = k.upper()
        S.policy_start = now                      # policy switch resets window
        S.last_intervention = -1e9                # and cooldown (decision for Lab 1)
        S.pending_credit = None
        log("policy", S.policy)
    elif k in TOPICS:
        S.topic = TOPICS[k]
        log("topic", S.topic)
    elif k == "r":
        if S.policy == "C":
            S.pending_credit = now
            log("credit_marked", S.topic or "(no topic selected)")
        else:
            log("credit_ignored", f"policy {S.policy}")
    elif k == "q":
        return False
    return True


def read_key():
    if msvcrt and msvcrt.kbhit():
        return msvcrt.getwch().lower()
    return None


def main():
    if msvcrt is None:
        print("Warning: key presses only work on Windows (msvcrt).")

    furhat = FurhatRemoteAPI(FURHAT_IP)
    stream = sd.InputStream(channels=1, samplerate=SAMPLE_RATE,
                            blocksize=int(SAMPLE_RATE * FRAME), callback=audio_callback)
    stream.start()
    calibrate()

    print("Waiting for a user (simulator: double-click in the Dashboard)...")
    while not furhat.get_users():
        time.sleep(0.5)
    log("user_detected")
    furhat.attend(user="CLOSEST")
    speak(furhat, "greet")
    speak(furhat, "scenario")
    S.policy_start = time.time()
    log("policy", S.policy)

    user_present = True
    last_seen = time.time()
    last_gaze = 0.0
    last_status = 0.0

    try:
        while True:
            now = time.time()

            k = read_key()
            if k and not handle_key(k, now):
                break

            # user present / left
            if now - last_gaze > 0.5:
                last_gaze = now
                if furhat.get_users():
                    last_seen = now
                    if not user_present:
                        user_present = True
                        log("user_returned")
                        speak(furhat, "welcome_back")
                    furhat.attend(user="CLOSEST")
                elif user_present and now - last_seen > USER_GONE_AFTER:
                    user_present = False
                    log("user_left")

            # nodding while the user speaks (same rule in all policies)
            if now - S.last_user_speech < 0.3 and now - S.last_nod > NOD_EVERY:
                S.last_nod = now
                try:
                    furhat.gesture(name="Nod")
                except Exception as e:
                    log("gesture_error", str(e))

            share = speaking_share(now)
            if now - last_status > 5:
                last_status = now
                s = "n/a" if share is None else f"{share:.0%}"
                print(f"   policy {S.policy} | share {s} | topic {S.topic}")

            if user_present and share is not None and share < THRESHOLD:
                ok, why = ready_to_intervene(now)
                if ok:
                    S.last_intervention = now
                    log("trigger", f"share={share:.2f}")
                    if S.policy == "B":
                        intervene_B(furhat)
                    else:
                        intervene_C(furhat, now)

            time.sleep(0.05)
    finally:
        speak(furhat, "bye")
        stream.stop()
        log("end")
        print("Log saved to", LOG_FILE)


if __name__ == "__main__":
    main()