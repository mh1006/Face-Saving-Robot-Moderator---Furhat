"""
DD2413 Lab 1 - multi-party face-saving moderator (Proposal Section 3).

Sense : Furhat camera tracks the members (Realtime API); who speaks comes from
        one mic per person (local mics / mic_client.py) or from one shared mic
        plus voiceprints enrolled in robot-led introductions; speech
        recognition by Furhat or locally (faster-whisper).
Plan  : a member whose share is below THRESHOLD and the lowest in the group
        triggers policy B or C (cooldown, group silence first).
Act   : greeting, gaze to the speaker, nods after turns, B / C lines, barge-in stop.

    python moderator.py                      # real robot, mics from config.py
    python moderator.py --voice voiceprint --asr local --shared-mic 1
    python moderator.py --dry-run --voice voiceprint --asr local     # no robot
    python moderator.py ... --responder llm        # answers from a chat model (dialogue.py)
    python moderator.py ... --c-mode rules         # policy C without the chat model
    python moderator.py --dry-run --sim-voice --window 40 --min-elapsed 20 --cooldown 20
    python moderator.py --list-devices
"""

import argparse
import atexit
import csv
import os
import queue
import random
import signal
import sys
import threading
import time

import config as C
import readchar
from dialogue import (Candidate, CandidateGenerator, Context, Transcript, Utterance, api_key,
                      describe, make_responder, render, wording_list,
                      wordings)
from robot import FakeFurhat, FurhatAsr, FurhatRealtime, Robot
from voice import LocalMicSource, SimSource, SpeechTracker, UdpSource

try:
    import termios
except ImportError:
    termios = None

HELP = """
Keys:  a/b/c policy     {scenario_keys} scenario (scenarios/*.json)
       w introductions (voiceprints)       s start round      e end round
       u/i/o topic      j/k/l member       r mark C credit (member + topic)
       f answer as if addressed (--responder)          x stop robot speech
       m calibrate seats (all members in view)         h help   q quit
       v (voiceprint mode) redo the introductions / voiceprint enrollment
Policies B and C with C_MODE = "llm": the chat model fills the templates every
C_LLM_INTERVAL s and rates each candidate's eagerness (0-1); C_GAP s after Furhat
last spoke, once the group has been silent for 1.5 - E s (E: the candidates'
eagerness, leaning to the high ones), Furhat speaks with probability p every
C_SPEAK_TICK s. B names the person and looks at them; C does not name anyone
(keys j/k/l, u/i/o, r not used).
""".replace("{scenario_keys}", "/".join(sorted(C.SCENARIOS)))
MEMBER_KEYS = "jkl"
TOPIC_KEYS = "uio"                 # C_MODE = "rules" / policy B: the scenario's topics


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
        self.answer_requested = False
        self.addressed = (None, 0.0)     # (speaker, start time) of the last wake-word utterance
        self.answer_since = 0.0          # when the answer was requested
        self.worker = None
        self.voiceprint = None           # VoiceprintSource in voiceprint mode
        self.enrolling = False
        name = os.path.basename(logfile).replace("session_", "transcript_")
        self.transcript = Transcript(os.path.join(C.TRANSCRIPT_DIR, name))
        self.responder = make_responder()
        # policy C with the chat model (C_MODE = "llm")
        self.last_robot_end = 0.0        # when Furhat last finished speaking
        self.c_pool = []                 # Candidates ready to be said
        self.c_lock = threading.Lock()
        self.c_inflight = False          # a request to the model is running
        self.c_last_request = 0.0
        self.c_last_heard = 0.0          # end time of the newest utterance already sent
        self.c_waiting_logged = False
        self.c_said = set()              # Candidate.key of C sentences said in this round
        self.c_low_batch = False         # the newest batch had only candidates below C_MIN_EAGERNESS
        self.c_last_variant = {}         # (policy, template) -> wording index used last
        self.c_next_roll = None          # time of the next speak/no-speak roll
        self.c_roll_silence = 0.0        # start of the silence the rolls belong to
        self.c_rolls = 0
        self.c_p = C.C_SPEAK_P           # current speak probability per roll (adapted)
        self.c_adapt_start = None        # start of the current adaptation window
        self.c_window_said = 0           # C sentences said in that window
        llm_log = os.path.basename(logfile).replace("session_", "llm_").replace(".csv", ".jsonl")
        self.generator = CandidateGenerator(self.log, os.path.join(C.LLM_LOG_DIR, llm_log))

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
        self.time_warned = False
        self.reset_c("phase_start")
        self.log("phase_start", f"{phase} (policy {self.policy}, "
                                f"scenario {C.SCENARIOS[self.scenario]['name']})")
        self.run_async(self.robot.speak, "round_start",
                       intro=C.SCENARIOS[self.scenario]["intro"])

    def enroll(self):
        self.enrolling = True
        try:
            self._enroll()
        finally:
            self.enrolling = False

    def _enroll(self):
        """Robot-led introductions: Furhat looks at each seat in turn; that
        member's speech becomes their voiceprint (name <-> seat <-> voice)."""
        vp = self.voiceprint
        self.log("enroll_start", ",".join(self.participants))
        self.robot.attend_closest()
        self.robot.speak("enroll_intro")
        for name in self.participants:
            self.robot.attend_participant(name)
            self.log("enroll_turn", name)
            self.robot.speak("enroll_ask", name=name)
            speech = vp.record_turn(ask_more=lambda: self.robot.speak("enroll_more", name=name))
            vp.enroll_async(name, speech)    # computed in the background; Furhat goes on
        self.robot.attend_closest()
        vp.enroll_robot(lambda: self.robot.speak("enroll_done"))
        vp.wait_enrollments()
        vp.report()
        if C.SAVE_VOICEPRINTS:
            vp.save()
        if not vp.enrolled:
            self.log("enroll_incomplete", "press v (idle) to redo the introductions")

    def warn_due(self, now, last_speech):
        """True once per round: ROUND_WARN_S s in, at the first group silence of
        ROUND_WARN_SILENCE s, or ROUND_WARN_MAX_WAIT s later at the latest."""
        if self.phase != "round" or C.ROUND_WARN_S is None or getattr(self, "time_warned", False):
            return False
        t = now - self.phase_start
        if t < C.ROUND_WARN_S:
            return False
        return now - last_speech >= C.ROUND_WARN_SILENCE \
            or t >= C.ROUND_WARN_S + C.ROUND_WARN_MAX_WAIT

    def warn_time(self):
        self.time_warned = True
        self.log("time_warn", f"{time.time() - self.phase_start:.0f} s into the round")
        self.run_async(self.robot.speak, "time_warn")

    def end_phase(self, say=True, timeout=False):
        """End the round: "time_up" when ROUND_S ran out, "thanks" when the
        experimenter ends it (key e). A sentence Furhat is saying is cut off
        first, and a pending answer is dropped."""
        self.log("phase_end", f"{self.phase} after {time.time() - self.phase_start:.0f} s"
                              + (" (time limit)" if timeout else ""))
        was_round = self.phase == "round"
        self.phase = "idle"
        self.answer_requested = False
        if self.busy:
            self.robot.stop("round ended")
            self.worker.join(timeout=5)
        if say and was_round:
            self.run_async(self.robot.speak, "time_up" if timeout else "thanks")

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

    # ---- policy C with the chat model (C_MODE = "llm") -------------------------
    def c_llm_active(self):
        return C.C_MODE == "llm" and self.policy in ("B", "C") and self.phase == "round"

    def reset_c(self, why):
        """Drop the candidates; the next request comes C_LLM_INTERVAL s from now."""
        with self.c_lock:
            dropped = len(self.c_pool)
            self.c_pool = []
        self.c_last_request = time.time()
        self.c_last_heard = 0.0
        self.c_waiting_logged = False
        self.c_said = set()
        self.c_low_batch = False
        self.c_next_roll = None
        self.c_p = C.C_SPEAK_P
        self.c_adapt_start = None
        self.c_window_said = 0
        if dropped:
            self.log("llm_pool_cleared", f"{dropped} candidates ({why})")

    def schedule_llm(self, now):
        """Every C_LLM_INTERVAL s send the round's transcript to the model, in the
        background. Skipped if nothing new was recognized since the last request."""
        if not self.c_llm_active() or self.c_inflight \
                or now - self.c_last_request < C.C_LLM_INTERVAL:
            return
        self.c_last_request = now
        since = self.phase_start if C.C_CONTEXT_S is None \
            else max(self.phase_start, now - C.C_CONTEXT_S)
        history = self.transcript.recent(since=since)
        heard = [u for u in history if not u.robot and u.text]
        if not heard:
            self.log("llm_skip", "no recognized speech in this round yet")
            return
        newest = max(u.t1 for u in heard)
        if newest <= self.c_last_heard:
            self.log("llm_skip", "no new speech since the last request")
            return
        self.c_last_heard = newest
        self.c_inflight = True
        self.log("llm_request", f"batch {self.generator.batches + 1}: {len(history)} utterances "
                                f"({len(heard)} from members) over {now - since:.0f} s")
        threading.Thread(target=self._generate, args=(history, self.policy, self.phase),
                         daemon=True).start()

    def _generate(self, history, policy, phase):
        try:
            cands, info = self.generator.generate(self.participants, C.SCENARIOS[self.scenario],
                                                  history, phase, policy)
        except Exception as e:           # never let the background thread die silently
            self.log("llm_error", f"{type(e).__name__}: {e}")
            self.c_inflight = False
            return
        self.accept_batch(cands, info, policy)

    def accept_batch(self, cands, info, policy):
        """Log a reply from the model and, if it has new candidates, make them
        the pool (c_sim.py calls this at the simulated arrival time)."""
        if info["error"]:
            self.log("llm_error", f"batch {info['batch']} after {info['latency_s']:.1f} s: "
                                  f"{info['error']}")
            self.c_last_heard = 0.0      # retry the same transcript at the next interval
        else:
            u = info.get("usage") or {}
            tokens = (f", tokens {u.get('prompt_tokens')} in / {u.get('completion_tokens')} out"
                      if u else "")
            self.log("llm_reply", f"batch {info['batch']} after {info['latency_s']:.1f} s: "
                                  f"{len(cands)} usable, {len(info['rejected'])} rejected{tokens}"
                                  + (" -- CUT OFF at C_LLM_MAX_TOKENS, raise it"
                                     if info.get("stop_reason") == "max_tokens" else ""))
        for r in info["rejected"]:
            self.log("llm_rejected", f"batch {info['batch']}: {r['reason']} | {r['item']}")
        repeats = [c for c in cands if c.key in self.c_said]
        cands = [c for c in cands if c.key not in self.c_said]
        for c in repeats:
            self.log("llm_rejected", f"batch {info['batch']}: already said in this round | "
                                     f"{describe(c.template, c.slots, c.eagerness)}")
        unfit = [c for c in cands if not wordings(c.template, c.slots, policy)]
        cands = [c for c in cands if wordings(c.template, c.slots, policy)]
        for c in unfit:                  # e.g. template 2 without a name in policy B
            self.log("llm_rejected", f"batch {info['batch']}: no policy-{policy} wording "
                                     f"for these slots | {describe(c.template, c.slots, c.eagerness)}")
        for c in cands:
            low = c.eagerness < C.C_MIN_EAGERNESS
            self.log("llm_candidate", f"batch {info['batch']} "
                                      f"{describe(c.template, c.slots, c.eagerness)}"
                                      + (" (below C_MIN_EAGERNESS: not said)" if low else ""))
        if cands and self.c_llm_active() and policy == self.policy:
            usable = [c for c in cands if c.eagerness >= C.C_MIN_EAGERNESS]
            with self.c_lock:
                old = len(self.c_pool)
                self.c_pool = usable
                # only low candidates: nothing fits now, and the group invite neither
                self.c_low_batch = not usable
            if old:
                self.log("llm_pool_replaced", f"{old} unused candidates dropped")
            if not usable:
                self.log("C_quiet", f"batch {info['batch']}: all {len(cands)} candidates "
                                    f"below eagerness {C.C_MIN_EAGERNESS}")
        self.c_waiting_logged = False
        self.c_inflight = False

    def c_ready(self, now):
        """C may start rolling: MIN_ELAPSED s into the round and C_GAP s since
        Furhat last spoke. (Answers to the wake word do not wait for this.)"""
        return (now - self.phase_start >= C.MIN_ELAPSED
                and now - self.last_robot_end >= C.C_GAP)

    def fresh_pool(self, now):
        """Drop candidates older than C_CANDIDATE_MAX_AGE; return the rest."""
        with self.c_lock:
            fresh = [c for c in self.c_pool if now - c.created <= C.C_CANDIDATE_MAX_AGE]
            expired = len(self.c_pool) - len(fresh)
            self.c_pool = fresh
        if expired:
            self.log("llm_expired", f"{expired} candidates older than {C.C_CANDIDATE_MAX_AGE:.0f} s")
        return list(fresh)

    @staticmethod
    def pool_eagerness(pool):
        """The pool's eagerness E: sum e^2 / sum e, a mean that leans to the high
        values (the expected eagerness of the candidate picked)."""
        total = sum(c.eagerness for c in pool)
        return sum(c.eagerness ** 2 for c in pool) / total if total > 0 else 0.0

    @staticmethod
    def roll_start(e):
        """Seconds of group silence before the rolls start, for eagerness e."""
        return C.C_START_SLOW - (C.C_START_SLOW - C.C_START_FAST) * e

    def pick_candidate(self, now):
        """A candidate picked at random weighted by its eagerness (uniformly if
        all are 0), the group invite if there is none, or None while the model is
        still working on the first batch."""
        with self.c_lock:
            fresh = [c for c in self.c_pool if now - c.created <= C.C_CANDIDATE_MAX_AGE]
            self.c_pool = fresh
            if fresh:
                weights = [c.eagerness for c in fresh]
                c = random.choices(fresh, weights=weights if sum(weights) > 0 else None)[0]
                fresh.remove(c)
                left = len(fresh)
            else:
                c, left = None, 0
        if c:
            return c, left
        if self.c_inflight:
            if not self.c_waiting_logged:
                self.c_waiting_logged = True
                self.log("C_waiting", "silence, but the model has not replied yet")
            return None, 0
        return Candidate(C.LINES["C_invite"], "fallback", {}, now,
                         eagerness=C.C_FALLBACK_EAGERNESS), 0

    def say_candidate(self, c, left, why=""):
        if c.template == "fallback":
            text, variant = c.text, None
        else:
            fits = wordings(c.template, c.slots, self.policy)
            last = self.c_last_variant.get((self.policy, c.template))
            choices = [i for i in fits if i != last] or fits
            variant = random.choice(choices)
            self.c_last_variant[(self.policy, c.template)] = variant
            text = render(c.template, c.slots, variant, self.policy)
            self.c_said.add(c.key)
        self.log("C_say", f"template {c.template}"
                          + (f" wording {variant + 1}" if variant is not None else "")
                          + f" e={c.eagerness:.2f}"
                          + f" (batch {c.batch}, {time.time() - c.created:.1f} s old, {left} left"
                          + (f", {why}" if why else "") + f"): {text}")
        # look at the person when the wording addresses them ("{name}, ...")
        if variant is not None and wording_list(c.template, self.policy)[variant].startswith("{name},"):
            self.robot.attend_participant(c.slots["name"])
        done = self.robot.speak("C_llm", text=text)
        if done and c.template == "fallback":
            time.sleep(C.C_PAUSE)

    def adapt_p(self, now):
        """Every C_ADAPT_EVERY s: nothing said -> p up, C_ADAPT_DOWN_AT or more
        sentences -> p down, otherwise unchanged. The first window starts the
        first time C may speak in the round (after the intro and C_GAP)."""
        if self.c_adapt_start is None:
            self.c_adapt_start, self.c_window_said = now, 0
            return
        if now - self.c_adapt_start < C.C_ADAPT_EVERY:
            return
        old, n = self.c_p, self.c_window_said
        if n == 0:
            self.c_p = min(C.C_SPEAK_P_MAX, self.c_p + C.C_SPEAK_P_STEP_UP)
        elif n >= C.C_ADAPT_DOWN_AT:
            self.c_p = max(C.C_SPEAK_P_MIN, self.c_p - C.C_SPEAK_P_STEP_DOWN)
        self.c_p = round(self.c_p, 2)
        self.log("C_adapt", f"{n} said in the last {now - self.c_adapt_start:.0f} s: "
                            f"p {old:.2f} -> {self.c_p:.2f}")
        self.c_adapt_start, self.c_window_said = now, 0

    def tick_c(self, now, present):
        """Main-loop step for C_MODE = "llm". Returns True if Furhat starts speaking.
        Once C may speak and the group has been silent for roll_start(E) s (E:
        the pool's eagerness), roll every C_SPEAK_TICK s; each roll speaks with
        probability p. The rolls go on until someone speaks (a new silence starts
        new rolls). A new batch changes E, so the start can move during a silence."""
        if not (present and self.c_llm_active()):
            self.c_next_roll = None
            return False
        ready = self.c_ready(now)
        if ready or self.c_adapt_start is not None:
            self.adapt_p(now)
        if not ready:
            self.c_next_roll = None
            return False
        last = self.tracker.last_any_speech()
        silence = now - last
        pool = self.fresh_pool(now)
        if not pool and self.c_low_batch:   # the newest batch found nothing that fits
            self.c_next_roll = None
            return False
        # no candidate: the group invite (or nothing, while the first batch is on its way)
        e = self.pool_eagerness(pool) if pool else C.C_FALLBACK_EAGERNESS
        start = self.roll_start(e)
        if silence < start:
            self.c_next_roll = None
            return False
        if self.c_next_roll is None or last > self.c_roll_silence + 0.1:
            self.c_roll_silence = last
            self.c_next_roll = now
            self.c_rolls = 0
        while now >= self.c_next_roll:   # one roll per tick, catching up if the loop lagged
            self.c_next_roll += C.C_SPEAK_TICK
            self.c_rolls += 1
            if random.random() >= self.c_p:
                continue
            c, left = self.pick_candidate(now)
            if not c:                    # model still working on the first batch
                return False
            why = (f"pool E {e:.2f} -> start {start:.2f} s, silence {silence:.1f} s, "
                   f"roll {self.c_rolls}, p {self.c_p:.2f}")
            self.c_window_said += 1
            self.c_next_roll = None
            self.last_intervention = now
            self.run_async(self.say_candidate, c, left, why)
            return True
        return False

    def context(self):
        who, t0 = self.addressed
        asked = " ".join(u.text for u in self.transcript.recent(since=t0)
                         if who and u.speaker == who and u.t0 >= t0 and not u.robot)
        start = self.phase_start if self.phase != "idle" else 0
        return Context(participants=self.participants, phase=self.phase, policy=self.policy,
                       scenario=C.SCENARIOS[self.scenario],
                       shares=self.tracker.shares(time.time(), start),
                       history=self.transcript.recent(C.LLM_CONTEXT_S, since=start),
                       addressed_by=who, addressed_text=asked)

    def answer_ready(self, now):
        """Answer once the group is quiet and the question is fully transcribed."""
        if now - self.tracker.last_any_speech() < C.ANSWER_SILENCE:
            return False
        waiting = self.voiceprint is not None and self.voiceprint.pending
        return not waiting or now - self.answer_since > C.ANSWER_MAX_WAIT

    def answer(self):
        """Furhat was addressed (wake word or key f): the responder decides the line."""
        t = time.time()
        text = self.responder.reply(self.context())
        self.addressed = (None, 0.0)
        err = getattr(self.responder, "last_error", "")
        self.log("answer_source", f"{self.responder.name} {time.time() - t:.1f} s"
                                  + (f" (fallback: {err})" if err else ""))
        if text:
            self.robot.speak("answer", fact=text)

    # ---- keys -----------------------------------------------------------------
    def handle_key(self, k, now):
        topics = C.SCENARIOS[self.scenario]["topics"]
        if self.enrolling and k in "wsev":
            self.log("key_ignored", f"{k}: introductions still running, wait for 'voiceprints'")
            return True
        if self.phase == "round" and (k in "abc" or k in C.SCENARIOS):
            self.log("key_ignored", f"{k}: policy and scenario are fixed during a round "
                                    "(press e to end it first)")
            return True
        if k in "abc":
            self.policy = k.upper()
            self.last_intervention = -1e9
            self.pending_credit = None
            self.reset_c("policy change")
            self.log("policy", self.policy)
        elif k in C.SCENARIOS:
            self.scenario = k
            self.topic = None
            self.log("scenario", C.SCENARIOS[k]["name"])
        elif k in TOPIC_KEYS and TOPIC_KEYS.index(k) < len(topics):
            self.topic = topics[TOPIC_KEYS.index(k)]
            self.log("topic", self.topic)
        elif k in MEMBER_KEYS and MEMBER_KEYS.index(k) < len(self.participants):
            self.member = self.participants[MEMBER_KEYS.index(k)]
            self.log("member", self.member)
        elif k == "r":
            if C.C_MODE == "llm":
                self.log("credit_ignored", "C_MODE is llm (the chat model chooses)")
            elif self.policy != "C":
                self.log("credit_ignored", f"policy {self.policy}")
            elif not (self.member and self.topic):
                self.log("credit_ignored", "select member (j/k/l) and topic (u/i/o) first")
            else:
                self.pending_credit = (now, self.member, self.topic)
                self.log("credit_marked", f"{self.member}: {self.topic}")
        elif k == "w" and self.voiceprint and self.voiceprint.enrolled:
            self.log("enroll_ignored", "everyone has a voiceprint already (v redoes the introductions)")
        elif k in "wv":
            if not self.voiceprint:
                self.log("enroll_ignored", "not in voiceprint mode")
            elif self.phase != "idle" or self.busy:
                self.log("enroll_ignored", "only when idle (press e to end the round first)")
            else:
                self.run_async(self.enroll)
        elif k == "s" and self.phase == "round":
            self.log("key_ignored", "s: a round is running (press e to end it first)")
        elif k == "s":
            self.start_phase("round")
        elif k == "e" and self.phase != "idle":
            self.end_phase()
        elif k == "f":
            self.answer_since = time.time()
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
        self.transcript.add(Utterance(who, t0, t1, text, self.phase, "furhat_asr"))
        self.check_addressed(who, text, t0)

    def on_utterance(self, label, t0, t1, text, info=""):
        """Voiceprint mode: one participant line after smoothing (text if local
        ASR is on). The raw labels are in the "segment" event before it."""
        self.log("utterance", f"{label} [{info or f'{t1 - t0:.1f} s'}]" + (f": {text}" if text else ""))
        if text:
            self.transcript.add(Utterance(label, t0, t1, text, self.phase, "voiceprint"))
        if text and self.phase != "idle":
            self.check_addressed(label, text, t0)

    def on_said(self, key, text, t0, t1, completed):
        self.last_robot_end = t1
        self.transcript.add(Utterance(C.ROBOT_LABEL, t0, t1, text if completed else text + " [cut off]",
                                      self.phase, key, robot=True))

    def check_addressed(self, who, text, t0):
        if C.ANSWER_WHEN_ADDRESSED and any(w in text.lower() for w in C.WAKE_WORDS):
            if not self.answer_requested:
                self.addressed = (who, t0)
                self.answer_since = time.time()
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
    ap.add_argument("--voice", choices=["per_mic", "voiceprint"], default=C.VOICE_MODE)
    ap.add_argument("--shared-mic", help="voiceprint mode: input device index or name substring")
    ap.add_argument("--profiles", help="voiceprint mode: load saved voiceprints, skip introductions")
    ap.add_argument("--asr", choices=["furhat", "local", "remote", "none"], default=C.ASR_BACKEND)
    ap.add_argument("--no-asr", action="store_true", help="same as --asr none")
    ap.add_argument("--responder", choices=["facts", "llm"], default=C.RESPONDER,
                    help="what Furhat says when addressed (dialogue.py)")
    ap.add_argument("--c-mode", choices=["llm", "rules"],
                    help=f"policy C: chat-model templates or the original rules "
                         f"(default {C.C_MODE})")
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
    if args.shared_mic is not None:
        C.SHARED_MIC = int(args.shared_mic) if args.shared_mic.isdigit() else args.shared_mic
    asr_backend = "none" if args.no_asr else args.asr
    if asr_backend in ("local", "remote") and args.voice != "voiceprint":
        print(f"{asr_backend.capitalize()} ASR runs on the shared-mic utterances: "
              f"use it with --voice voiceprint.")
        asr_backend = "none"
    if args.voice == "voiceprint" and C.BARGE_IN:
        print("Barge-in is off in voiceprint mode (the shared mic also hears the robot).")
        C.BARGE_IN = False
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
    robot.on_said = session.on_said
    session.robot = robot
    session.responder = make_responder(args.responder)
    if args.c_mode:
        C.C_MODE = args.c_mode
    session.log("config", f"participants={participants} voice={args.voice} asr={asr_backend} "
                          f"responder={args.responder} c_mode={C.C_MODE} "
                          f"llm={C.LLM_MODEL}@{C.LLM_URL} key_env={C.LLM_API_KEY_ENV} "
                          f"key_set={bool(api_key())} "
                          f"c_interval={C.C_LLM_INTERVAL} c_context={C.C_CONTEXT_S} c_gap={C.C_GAP} "
                          f"c_start={C.C_START_SLOW}-{C.C_START_FAST} "
                          f"c_speak_tick={C.C_SPEAK_TICK} "
                          f"c_speak_p={C.C_SPEAK_P} ({C.C_SPEAK_P_MIN}-{C.C_SPEAK_P_MAX} "
                          f"+{C.C_SPEAK_P_STEP_UP}/-{C.C_SPEAK_P_STEP_DOWN} every "
                          f"{C.C_ADAPT_EVERY:.0f} s) "
                          f"silence_before={C.SILENCE_BEFORE} "
                          f"window={C.WINDOW} min_elapsed={C.MIN_ELAPSED} cooldown={C.COOLDOWN} "
                          f"threshold={C.THRESHOLD} mute={C.MUTE_WHILE_ROBOT_SPEAKS} "
                          f"barge_in={C.BARGE_IN}")

    # ---- sense: voice sources ----
    mics = []
    vp = None
    if args.voice == "voiceprint":
        from voiceprint_source import VoiceprintSource
        vp = VoiceprintSource(participants, tracker, session.log, session.on_utterance,
                              local_asr=asr_backend == "local",
                              remote_asr=asr_backend == "remote")
        session.voiceprint = vp
        if args.profiles:
            vp.load(args.profiles)
        print(f"Stay quiet for {C.CALIBRATION_S:.0f} s...")
        vp.start()
        while not vp.mic.calibrated:
            time.sleep(0.1)
        session.log("shared_mic_noise", f"{vp.mic.noise:.4f}")
        if not vp.enrolled:
            print("No voiceprints yet: press w for the robot-led introductions.")
    elif args.sim_voice:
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

    if asr_backend == "furhat" and not args.dry_run:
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
    turn_start, turn_last = None, 0.0
    seen_segment = 0.0                   # voiceprint mode: end time of the last segment nodded to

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

            # gaze follows the current speaker (same in all policies)
            speaking = tracker.speaking_now(now)
            if not session.busy and not robot.speaking and C.GAZE_FOLLOWS_SPEAKER \
                    and len(speaking) == 1 and speaking[0] != robot.gaze_target:
                robot.attend_participant(speaking[0])

            # nod shortly after a member ends a turn (same in all policies)
            if session.voiceprint:       # nod when a long enough segment ends
                ended, length = session.voiceprint.last_segment
                if ended > seen_segment:
                    seen_segment = ended
                    if (length >= C.NOD_MIN_TALK and not robot.speaking and not session.busy
                            and now - last_nod > C.NOD_EVERY):
                        last_nod = now
                        threading.Thread(target=robot.nod, daemon=True).start()
            elif robot.speaking or session.busy:
                turn_start = None
            elif now - tracker.last_any_speech() < 0.2:
                turn_start = turn_start or now
                turn_last = now
            elif turn_start is not None and now - turn_last >= C.NOD_AFTER:
                if turn_last - turn_start >= C.NOD_MIN_TALK and now - last_nod > C.NOD_EVERY:
                    last_nod = now
                    threading.Thread(target=robot.nod, daemon=True).start()
                turn_start = None

            # barge-in
            if C.BARGE_IN and robot.speaking and now - robot.speak_start > C.BARGE_IN_GRACE:
                t0 = robot.speak_start + C.BARGE_IN_GRACE
                talkers = [p for p in participants
                           if tracker.speech_time(p, t0, now) >= C.BARGE_IN_MIN_SPEECH]
                if talkers:
                    robot.stop(f"barge_in by {','.join(talkers)}")

            # phase timer
            if session.phase != "idle":
                limit = C.ROUND_S
                if now - session.phase_start > limit and not session.busy:
                    session.end_phase(timeout=True)
                elif not session.busy and session.warn_due(now, tracker.last_any_speech()):
                    session.warn_time()
                    continue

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
                if session.c_llm_active():
                    print(f"   C/llm: {len(session.c_pool)} candidates, "
                          f"{'request running' if session.c_inflight else 'idle'}, "
                          f"next request in {max(0, C.C_LLM_INTERVAL - (now - session.c_last_request)):.0f} s, "
                          f"may roll in {max(0, C.C_GAP - (now - session.last_robot_end)):.0f} s")

            # policy C / llm: background request every C_LLM_INTERVAL s (also while busy)
            session.schedule_llm(now)

            if session.busy:
                time.sleep(0.05)
                continue

            # answer when addressed
            if session.answer_requested and session.answer_ready(now):
                session.answer_requested = False
                session.run_async(session.answer)
                continue

            # interventions
            if session.policy in ("B", "C") and C.C_MODE == "llm":
                session.tick_c(now, present)
            elif present and session.phase == "round":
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
        if vp:
            vp.stop()
        session.log("end")
        print("Log saved to", logfile)


if __name__ == "__main__":
    main()
