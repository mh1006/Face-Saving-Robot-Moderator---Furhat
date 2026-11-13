"""
DD2413 Lab 1 - multi-party face-saving moderator (Proposal Section 3).

Sense : Furhat camera tracks the members (Realtime API); per-person voice
        activity from local mics, extra laptops (mic_client.py) or simulation;
        Furhat ASR.
Plan  : a member whose share is below THRESHOLD and the lowest in the group
        triggers policy B or C (cooldown, group silence first).
Act   : greeting, gaze to the speaker, nods, B / C lines, barge-in stop.

    python moderator.py                      # real robot, mics from config.py
    python moderator.py --dry-run --sim-voice --window 40 --min-elapsed 20 --cooldown 20
    python moderator.py --list-devices
"""

import argparse
import atexit
import csv
import os
import queue
import signal
import sys
import threading
import time

import config as C
import readchar
from robot import FakeFurhat, FurhatAsr, FurhatRealtime, Robot
from voice import LocalMicSource, SimSource, SpeechTracker, UdpSource

try:
    import termios
except ImportError:
    termios = None

HELP = """
Keys:  a/b/c policy     7/8/9 scenario     w warm-up   s start round   e end phase
       1/2/3 topic      j/k/l member       r mark C credit (member + topic)
       f say neutral fact (Furhat was addressed)       x stop robot speech
       m calibrate seats (all members in view)         h help   q quit
"""
MEMBER_KEYS = "jkl"


class Session:
    def __init__(self, robot, tracker, participants, logfile):
        self.robot = robot
        self.tracker = tracker
        self.participants = participants
        self.logfile = logfile
        self.phase = "idle"
        self.phase_start = time.time()
        self.policy = "A"
        self.scenario = C.DEFAULT_SCENARIO
        self.topic = None
        self.member = None
        self.pending_credit = None       # (time, member, topic)
        self.last_intervention = -1e9
        self.fact_idx = 0
        self.answer_requested = False
        self.worker = None

    # ---- logging --------------------------------------------------------------
    def log(self, event, detail=""):
        t = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {event} {detail}")
        with open(self.logfile, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([f"{t:.3f}", self.phase, self.policy,
                                    C.SCENARIOS[self.scenario]["name"], event, detail])

    @property
    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def run_async(self, fn, *args, **kwargs):
        self.worker = threading.Thread(target=fn, args=args, kwargs=kwargs, daemon=True)
        self.worker.start()

    # ---- phases ---------------------------------------------------------------
    def start_phase(self, phase):
        self.phase = phase
        self.phase_start = time.time()
        self.last_intervention = -1e9
        self.pending_credit = None
        self.topic = None
        self.log("phase_start", phase)
        if phase == "warmup":
            self.run_async(self.robot.speak, "warmup")
        else:
            self.run_async(self.robot.speak, "round_start",
                           intro=C.SCENARIOS[self.scenario]["intro"])

    def end_phase(self, say=True):
        self.log("phase_end", f"{self.phase} after {time.time() - self.phase_start:.0f} s")
        was_round = self.phase == "round"
        self.phase = "idle"
        if say and was_round:
            self.run_async(self.robot.speak, "time_up")

    # ---- plan -----------------------------------------------------------------
    def choose_target(self, now):
        """Return (member, share) to intervene on, or (None, reason)."""
        if self.phase != "round" or self.policy == "A":
            return None, "inactive"
        if now - self.phase_start < C.MIN_ELAPSED:
            return None, "too early"
        if now - self.last_intervention < C.COOLDOWN:
            return None, "cooldown"
        if now - self.tracker.last_any_speech() < C.SILENCE_BEFORE:
            return None, "someone speaking"
        shares = {p: s for p, s in self.tracker.shares(now, self.phase_start).items()
                  if s is not None}
        if not shares:
            return None, "no share"
        target = min(shares, key=shares.get)
        low = shares[target]
        if low >= C.THRESHOLD:
            return None, "no low share"
        if C.REQUIRE_LOWEST and list(shares.values()).count(low) > 1:
            return None, "tie"
        return target, low

    def credit(self, now):
        if self.pending_credit and now - self.pending_credit[0] <= C.CREDIT_EXPIRES:
            return self.pending_credit
        return None

    # ---- act ------------------------------------------------------------------
    def intervene_B(self, target):
        self.robot.attend_participant(target)
        if self.topic:
            done = self.robot.speak("B_topic", name=target, topic=self.topic)
        else:
            done = self.robot.speak("B_plain", name=target)
        if not done:
            return
        t_end = time.time()
        while time.time() - t_end < C.B_WAIT:
            first = [p for p in self.participants if self.tracker.last_speech[p] > t_end]
            if first:
                self.log("B_answered", f"{','.join(first)} after "
                                       f"{max(self.tracker.last_speech[p] for p in first) - t_end:.1f} s")
                return
            time.sleep(0.1)
        self.log("B_no_answer", target)

    def intervene_C(self, credit):
        if credit:
            _, member, topic = credit
            self.pending_credit = None
            self.robot.speak("C_credit", name=member, topic=topic)
        else:
            if self.robot.speak("C_invite"):
                time.sleep(C.C_PAUSE)

    def say_fact(self):
        facts = C.SCENARIOS[self.scenario]["facts"]
        fact = facts[self.fact_idx % len(facts)]
        self.fact_idx += 1
        self.robot.speak("answer", fact=fact)

    # ---- keys -----------------------------------------------------------------
    def handle_key(self, k, now):
        topics = C.SCENARIOS[self.scenario]["topics"]
        if k in "abc":
            self.policy = k.upper()
            self.last_intervention = -1e9
            self.pending_credit = None
            self.log("policy", self.policy)
        elif k in C.SCENARIOS:
            self.scenario = k
            self.topic = None
            self.log("scenario", C.SCENARIOS[k]["name"])
        elif k in "123" and int(k) <= len(topics):
            self.topic = topics[int(k) - 1]
            self.log("topic", self.topic)
        elif k in MEMBER_KEYS and MEMBER_KEYS.index(k) < len(self.participants):
            self.member = self.participants[MEMBER_KEYS.index(k)]
            self.log("member", self.member)
        elif k == "r":
            if self.policy != "C":
                self.log("credit_ignored", f"policy {self.policy}")
            elif not (self.member and self.topic):
                self.log("credit_ignored", "select member (j/k/l) and topic (1/2/3) first")
            else:
                self.pending_credit = (now, self.member, self.topic)
                self.log("credit_marked", f"{self.member}: {self.topic}")
        elif k == "w":
            self.start_phase("warmup")
        elif k == "s":
            self.start_phase("round")
        elif k == "e" and self.phase != "idle":
            self.end_phase()
        elif k == "f":
            self.answer_requested = True
            self.log("answer_wizard")
        elif k == "x":
            self.robot.stop("experimenter")
        elif k == "m":
            self.robot.calibrate_seats(self.participants)
        elif k == "h":
            print(HELP)
        elif k == "q":
            return False
        return True

    def on_asr(self, text, t0, t1):
        who = self.tracker.dominant_speaker(t0, t1) or "?"
        self.log("asr", f"{who}: {text}")
        if C.ANSWER_WHEN_ADDRESSED and any(w in text.lower() for w in C.WAKE_WORDS):
            self.answer_requested = True


class KeyboardReader:
    """Read single keys in a background thread on Windows, Linux, and macOS."""

    def __init__(self):
        self.keys = queue.Queue()
        self.stop_event = threading.Event()
        self._terminal_settings = None
        if termios is not None:
            self._terminal_settings = (sys.stdin.fileno(), termios.tcgetattr(sys.stdin.fileno()))
        self.thread = threading.Thread(target=self._read, daemon=True)

    def start(self):
        self.thread.start()

    def _read(self):
        try:
            while not self.stop_event.is_set():
                key = readchar.readkey()
                if len(key) == 1:
                    self.keys.put(key.lower())
        except KeyboardInterrupt:
            pass
        finally:
            self.restore()

    def restore(self):
        if self._terminal_settings is not None:
            fd, settings = self._terminal_settings
            termios.tcsetattr(fd, termios.TCSADRAIN, settings)

    def stop(self):
        self.stop_event.set()
        self.restore()

    def get(self):
        try:
            return self.keys.get_nowait()
        except queue.Empty:
            return None


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="no robot, print robot actions")
    ap.add_argument("--sim-voice", action="store_true", help="simulated voices instead of mics")
    ap.add_argument("--names", help="comma-separated participants, seat order left to right")
    ap.add_argument("--ip", default=C.FURHAT_IP)
    ap.add_argument("--window", type=float)
    ap.add_argument("--min-elapsed", type=float)
    ap.add_argument("--cooldown", type=float)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--list-devices", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    for opt in ("window", "min_elapsed", "cooldown", "threshold"):
        if getattr(args, opt) is not None:
            setattr(C, opt.upper(), getattr(args, opt))
    participants = args.names.split(",") if args.names else list(C.PARTICIPANTS)
    keyboard = KeyboardReader()
    keyboard.start()
    atexit.register(keyboard.restore)

    def handle_sigterm(signum, frame):
        keyboard.stop()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_sigterm)

    os.makedirs("logs", exist_ok=True)
    logfile = os.path.join("logs", f"session_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    with open(logfile, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["t", "phase", "policy", "scenario", "event", "detail"])

    tracker = SpeechTracker(participants)
    session = Session(None, tracker, participants, logfile)
    if args.dry_run:
        furhat = FakeFurhat(len(participants))
    else:
        try:
            furhat = FurhatRealtime(args.ip, C.FURHAT_KEY, log=session.log)
        except Exception as e:
            keyboard.stop()
            sys.exit(f"Cannot reach the Furhat Realtime API at {args.ip}:{C.FURHAT_PORT} ({e}). "
                     "Is it enabled in the web interface settings?")
    robot = Robot(furhat, tracker, session.log)
    session.robot = robot
    session.log("config", f"participants={participants} window={C.WINDOW} "
                          f"min_elapsed={C.MIN_ELAPSED} cooldown={C.COOLDOWN} "
                          f"threshold={C.THRESHOLD} mute={C.MUTE_WHILE_ROBOT_SPEAKS} "
                          f"barge_in={C.BARGE_IN}")

    # ---- sense: voice sources ----
    mics = []
    if args.sim_voice:
        SimSource(participants, tracker.push, tracker, C.SIM_WEIGHTS).start()
    else:
        for p, dev in C.LOCAL_MICS.items():
            if p in participants:
                mics.append(LocalMicSource(p, dev, tracker.push,
                                           "logs" if C.RECORD_AUDIO else None))
        if C.UDP_ENABLED:
            UdpSource(tracker.push).start()
            session.log("udp_listening", f"port {C.UDP_PORT}")
        missing = [p for p in participants if p not in C.LOCAL_MICS]
        if missing:
            session.log("waiting_remote_mics", ",".join(missing))
        for m in mics:
            m.start()
        print(f"Stay quiet for {C.CALIBRATION_S:.0f} s...")
        while not all(m.calibrated for m in mics):
            time.sleep(0.1)

    if C.USE_FURHAT_ASR and not args.no_asr and not args.dry_run:
        FurhatAsr(furhat, tracker, session.on_asr, lambda: session.phase != "idle").start()

    # ---- engage ----
    print("Waiting for people in front of Furhat...")
    while not robot.users():
        time.sleep(0.5)
    deadline = time.time() + C.SEAT_WAIT_S
    while len(robot.users()) < len(participants) and time.time() < deadline:
        time.sleep(0.5)
    n_users = len(robot.users())
    session.log("users_detected", str(n_users))
    if not robot.calibrate_seats(participants):
        print("Not everyone is in view; press m to calibrate seats later.")
    robot.attend_closest()
    robot.speak("greet")
    print(HELP)

    max_seen = n_users
    last_seen = time.time()
    present = True
    last_look = last_status = last_nod = 0.0

    try:
        while True:
            now = time.time()
            k = keyboard.get()
            if k and not session.handle_key(k, now):
                break

            # presence, and greeting newcomers between rounds
            if now - last_look > 0.5:
                last_look = now
                users = robot.users()
                if users:
                    last_seen = now
                    if not present:
                        present = True
                        session.log("users_returned", str(len(users)))
                    if len(users) > max_seen:
                        max_seen = len(users)
                        session.log("new_user", str(len(users)))
                        if session.phase == "idle" and not session.busy:
                            session.run_async(robot.speak, "greet_new")
                elif present and now - last_seen > C.USER_GONE_AFTER:
                    present = False
                    session.log("users_left")

            # gaze follows the current speaker; nods (same in all policies)
            speaking = tracker.speaking_now(now)
            if not session.busy and not robot.speaking and C.GAZE_FOLLOWS_SPEAKER \
                    and len(speaking) == 1 and speaking[0] != robot.gaze_target:
                robot.attend_participant(speaking[0])
            if speaking and now - last_nod > C.NOD_EVERY and not robot.speaking:
                last_nod = now
                threading.Thread(target=robot.nod, daemon=True).start()

            # barge-in
            if C.BARGE_IN and robot.speaking and now - robot.speak_start > C.BARGE_IN_GRACE:
                t0 = robot.speak_start + C.BARGE_IN_GRACE
                talkers = [p for p in participants
                           if tracker.speech_time(p, t0, now) >= C.BARGE_IN_MIN_SPEECH]
                if talkers:
                    robot.stop(f"barge_in by {','.join(talkers)}")

            # phase timer
            if session.phase != "idle":
                limit = C.WARMUP_S if session.phase == "warmup" else C.ROUND_S
                if now - session.phase_start > limit and not session.busy:
                    session.end_phase()

            # status
            if now - last_status > 5:
                last_status = now
                shares = tracker.shares(now, session.phase_start if session.phase != "idle" else 0)
                txt = " ".join(f"{p}={'n/a' if s is None else f'{s:.0%}'}"
                               for p, s in shares.items())
                print(f"   {session.phase} {now - session.phase_start:4.0f}s | policy "
                      f"{session.policy} | {txt} | topic {session.topic} | member {session.member}")
                if session.phase == "round":
                    session.log("shares", txt)

            if session.busy:
                time.sleep(0.05)
                continue

            # answer when addressed
            if session.answer_requested and now - tracker.last_any_speech() >= 0.5:
                session.answer_requested = False
                session.run_async(session.say_fact)
                continue

            # interventions
            if present and session.phase == "round":
                credit = session.credit(now)
                if session.policy == "C" and credit and C.CREDIT_ASAP \
                        and now - tracker.last_any_speech() >= C.SILENCE_BEFORE:
                    session.last_intervention = now
                    session.log("trigger", "credit_asap")
                    session.run_async(session.intervene_C, credit)
                    continue
                target, why = session.choose_target(now)
                if target:
                    session.last_intervention = now
                    session.log("trigger", f"{target} share={why:.2f}")
                    if session.policy == "B":
                        session.run_async(session.intervene_B, target)
                    else:
                        session.run_async(session.intervene_C, credit)

            time.sleep(0.05)
    finally:
        keyboard.stop()
        robot.stop("quit")
        if session.worker:
            session.worker.join(timeout=3)
        robot.speak("bye")
        furhat.close()
        for m in mics:
            m.stop()
        session.log("end")
        print("Log saved to", logfile)


if __name__ == "__main__":
    main()
