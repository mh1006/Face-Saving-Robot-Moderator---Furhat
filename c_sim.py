"""
Policy C on a scripted discussion, offline: the real chat model and the real
policy-C code of moderator.py (requests every C_LLM_INTERVAL s, candidate
checks, pool, speak rolls, wordings, answers when addressed), but no robot,
microphone or speech recognition, and a simulated clock.

  * Each script line takes len(words) / 2.6 s; it reaches the transcript
    ASR_DELAY s after it ends, like a transcribed utterance.
  * A model reply arrives as many seconds after its request as the request
    really took.
  * When Furhat speaks (or thinks before an answer), the rest of the script is
    pushed back: the group listens. The script does not react to what Furhat
    says, so read the result for WHEN and WHAT Furhat says, not for its effect.

    python c_sim.py                                  # sim_scripts/club_activity.json
    python c_sim.py --script sim_scripts/x.json --seed 3
    python c_sim.py --transcript group1_new_v2.csv --round 2

With --transcript, the lines come from a replay CSV (replay.py: round, t0, t1,
speaker, text; times from the round start) with their real timing instead of
a script; the scenario follows the round (1 = club activity, 2 = restaurant, 3 = seaside trip)
unless --scenario is given. Each line is shown with its time in the recording.

Writes logs/csim_<time>.csv (events, simulated seconds), logs/llm_csim_<time>.jsonl
(every prompt and reply) and logs/csim_<time>.txt (the timeline printed below).
Takes about as long as the requests themselves (a 6-minute script: 2-4 min).
"""

import argparse
import csv
import json
import os
import random
import time

import config as C
import moderator as M
from dialogue import Utterance


def load_transcript(path, round_no, scenario=None):
    """A replay CSV -> a script with timed lines: [t0, t1, who, text] (s from
    the round start, as recorded). Participants in order of first appearance."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if str(r["round"]).strip() == str(round_no)]
    if not rows:
        raise SystemExit(f"no lines for round {round_no} in {path}")
    timed, people = [], []
    for r in rows:
        who, text = r["speaker"].strip(), r["text"].strip()
        if not text:
            continue
        timed.append([float(r["t0"]), float(r["t1"]), who, text])
        if who not in people:
            people.append(who)
    return {"participants": people, "scenario": scenario or str(round_no),
            "timed_lines": sorted(timed)}

WORDS_PER_S = 2.6
ASR_DELAY = 0.8          # s from the end of a line to its text in the transcript
STEP = 0.05              # s, like the moderator's main loop
_real_time = time.time


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0     # any fixed start
        self.start = self.t

    def __call__(self):
        return self.t

    def rel(self, t=None):
        return (self.t if t is None else t) - self.start


class Tracker:
    """Group silence from the script: someone speaks while a line is running."""

    def __init__(self, clock):
        self.clock = clock
        self.last = clock() - 60.0

    def last_any_speech(self):
        return self.last

    def shares(self, now, start):
        return {}


class Robot:
    """Records what Furhat says; speech takes simulated time."""

    def __init__(self, sim):
        self.sim = sim
        self.on_said = None

    def speak(self, key, **kw):
        text = C.LINES[key].format(**kw)
        t0 = self.sim.clock() + self.sim.thinking
        dur = 0.4 + len(text.split()) / WORDS_PER_S
        self.sim.robot_until = t0 + dur
        self.sim.say(t0, key, text)
        if self.on_said:
            self.on_said(key, text, t0, t0 + dur, True)
        return True

    def stop(self, reason):
        pass

    def attend_participant(self, name):
        self.sim.note(self.sim.clock(), f"(Furhat looks at {name})")

    def attend_closest(self):
        pass


class SyncThread:
    """moderator.threading.Thread stand-in: runs the target on start()."""

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self.target, self.args, self.kwargs = target, args, kwargs or {}

    def start(self):
        self.target(*self.args, **self.kwargs)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass


class Sim:
    def __init__(self, script, seed, stamp):
        self.script = script
        self.clock = Clock()
        self.thinking = 0.0              # real latency of an answer, added before speech
        self.robot_until = 0.0
        self.timeline = []
        self.events = []                 # (sim time, callback): model replies arriving
        self.latencies = []              # real seconds per candidate request
        random.seed(seed)
        time.time = self.clock           # every time.time() in moderator / dialogue
        M.threading.Thread = SyncThread
        os.makedirs("logs", exist_ok=True)
        self.csv_path = os.path.join("logs", f"csim_{stamp}.csv")
        self.csv = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv)
        self.writer.writerow(["t", "event", "detail"])

        names = script["participants"]
        self.tracker = Tracker(self.clock)
        session = M.Session(None, self.tracker, names, os.path.join("logs", f"session_csim_{stamp}.csv"))
        session.generator.path = os.path.join("logs", f"llm_csim_{stamp}.jsonl")
        session.log = self.log
        session.generator.log = self.log
        session.robot = Robot(self)
        session.robot.on_said = session.on_said
        session.run_async = lambda fn, *a, **k: fn(*a, **k)
        session._generate = self.generate
        session.scenario = script.get("scenario", C.DEFAULT_SCENARIO)
        session.policy = script.get("policy", "C")
        self.session = session

    # ---- output ------------------------------------------------------------
    def log(self, event, detail=""):
        self.writer.writerow([f"{self.clock.rel():.2f}", event, detail])
        if event in ("llm_error", "answer_source", "C_waiting"):
            self.note(self.clock(), f"[{event}] {detail}")

    def note(self, t, text):
        self.timeline.append((self.clock.rel(t), text))

    def say(self, t0, key, text):
        self.note(t0, f"FURHAT ({key}): {text}")

    # ---- the model, with its real latency ----------------------------------------
    def generate(self, history, policy, phase):
        s = self.session
        t = _real_time()
        cands, info = s.generator.generate(s.participants, C.SCENARIOS[s.scenario],
                                           history, phase, policy)
        latency = _real_time() - t
        info["latency_s"] = round(latency, 3)
        self.latencies.append(latency)
        self.events.append((self.clock() + latency,
                            lambda: s.accept_batch(cands, info, policy)))

    def deliver_events(self):
        now = self.clock()
        due = [e for e in self.events if e[0] <= now]
        self.events = [e for e in self.events if e[0] > now]
        for _, fn in due:
            fn()

    # ---- run -------------------------------------------------------------------
    def run(self):
        s, clock = self.session, self.clock
        s.start_phase("round")                       # Furhat reads the intro
        lines = []                                   # t0, t1, who, text, heard, sent, recorded t0
        if "timed_lines" in self.script:             # real timing from a recording
            first = self.script["timed_lines"][0][0]
            shift = max(0.0, self.robot_until + 0.5 - (s.phase_start + first))
            for t0, t1, who, text in self.script["timed_lines"]:
                a = s.phase_start + t0 + shift
                lines.append([a, a + max(0.3, t1 - t0), who, text, False, False, t0])
        else:
            t = self.robot_until + 1.5
            for gap, who, text in self.script["lines"]:
                t += gap
                dur = max(1.0, len(text.split()) / WORDS_PER_S)
                lines.append([t, t + dur, who, text, False, False, None])
                t += dur
        i = 0
        while i < len(lines) or self.events or clock() < lines[-1][1] + 15:
            now = clock()
            if now - s.phase_start > C.ROUND_S:
                s.end_phase(timeout=True)
                break
            self.deliver_events()
            # lines being spoken / ending
            for ln in lines:
                if ln[0] <= now and not ln[4]:
                    if not ln[5]:
                        ln[5] = True
                        rec = f"[rec {ln[6]:6.1f}s] " if ln[6] is not None else ""
                        self.note(ln[0], f"{rec}{ln[2]}: {ln[3]}")
                    self.tracker.last = min(now, ln[1])
                    if now >= ln[1] + ASR_DELAY:
                        ln[4] = True
                        s.transcript.add(Utterance(ln[2], ln[0], ln[1], ln[3], "round", "script"))
                        s.check_addressed(ln[2], ln[3], ln[0])
            while i < len(lines) and lines[i][4]:
                i += 1
            s.schedule_llm(now)
            if now >= self.robot_until:
                spoke = False
                if s.answer_requested and now - self.tracker.last >= C.ANSWER_SILENCE:
                    s.answer_requested = False
                    # the answer's latency delays the speech: measure it, then speak
                    t0 = _real_time()
                    text = s.responder.reply(s.context())
                    self.thinking = _real_time() - t0
                    s.addressed = (None, 0.0)
                    s.log("answer_source", f"{s.responder.name} {self.thinking:.1f} s"
                          + (f" (fallback: {s.responder.last_error})"
                             if getattr(s.responder, "last_error", "") else ""))
                    if text:
                        s.robot.speak("answer", fact=text)
                    self.thinking = 0.0
                    spoke = True
                elif s.warn_due(now, self.tracker.last):
                    s.time_warned = True
                    s.log("time_warn", f"{now - s.phase_start:.0f} s into the round")
                    s.robot.speak("time_warn")
                    spoke = True
                elif s.tick_c(now, True):
                    spoke = True
                if spoke:                            # the group listens: push the script back
                    shift = self.robot_until - now + 0.6
                    for ln in lines:
                        if ln[0] > now:
                            ln[0] += shift
                            ln[1] += shift
            clock.t += STEP
        if s.phase == "round":
            s.end_phase()
        self.csv.close()
        return s


def summary(sim):
    s = sim.session
    said = [d for _, e, d in csv.reader(open(sim.csv_path, encoding="utf-8")) if e == "C_say"]
    rows = [json.loads(x) for x in open(s.generator.path, encoding="utf-8")]
    lat = sim.latencies
    ok = sum(len(r["candidates"]) for r in rows)
    rej = sum(len(r["rejected"]) for r in rows)
    cut = sum(1 for r in rows if r.get("stop_reason") == "max_tokens")
    err = sum(1 for r in rows if r.get("error"))
    tin = sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in rows)
    tout = sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rows)
    lines = [f"model {C.LLM_MODEL}: {len(rows)} requests, latency "
             + (f"{min(lat):.1f}-{max(lat):.1f} s (mean {sum(lat) / len(lat):.1f})" if lat else "-")
             + f", {ok} candidates passed the checks, {rej} rejected, {cut} cut off, {err} errors",
             f"tokens {tin} in / {tout} out",
             f"Furhat said {len(said)} policy-{s.policy} sentences"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default=os.path.join("sim_scripts", "club_activity.json"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--transcript", help="replay CSV (round,t0,t1,speaker,text) instead of --script")
    ap.add_argument("--round", type=int, default=2, help="round in --transcript (default 2)")
    ap.add_argument("--scenario", help="scenario key; default: the round number with --transcript")
    ap.add_argument("--policy", choices=["B", "C"], default="C", help="B names people, C does not")
    args = ap.parse_args()
    if args.transcript:
        script = load_transcript(args.transcript, args.round, args.scenario)
    else:
        with open(args.script, encoding="utf-8") as f:
            script = json.load(f)
        if args.scenario:
            script["scenario"] = args.scenario
    script["policy"] = args.policy
    stamp = time.strftime("%Y%m%d_%H%M%S")
    sim = Sim(script, args.seed, stamp)
    n = len(script.get("timed_lines") or script["lines"])
    print(f"Policy {sim.session.policy}, scenario {C.SCENARIOS[sim.session.scenario]['name']}, {n} lines, "
          f"seed {args.seed}, model {C.LLM_MODEL}. Running (each request takes real time)...")
    sim.run()
    out = [f"{t:6.1f}s  {text}" for t, text in sorted(sim.timeline, key=lambda x: x[0])]
    out += ["", summary(sim)]
    txt = os.path.join("logs", f"csim_{stamp}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nfiles: {txt}, {sim.csv_path}, {sim.session.generator.path}")


if __name__ == "__main__":
    main()
