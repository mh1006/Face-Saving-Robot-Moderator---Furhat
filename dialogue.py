"""
Who said what, and what Furhat says back.

Transcript : every recognized utterance (speaker, time, text), kept in memory
             and appended to logs/transcript_<session>.csv.
Responder  : turns a Context (transcript, shares, scenario, ...) into one line
             for Furhat. Add a new behavior by subclassing Responder and
             registering it in make_responder(); the moderator only calls
             reply(ctx) and speaks the result.
"""

import csv
import json
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field

import config as C


@dataclass
class Utterance:
    speaker: str          # participant name, or "?" if unknown
    t0: float
    t1: float
    text: str
    phase: str = ""
    source: str = ""      # "voiceprint+local", "furhat", ...
    robot: bool = False   # True for Furhat's own lines


class Transcript:
    def __init__(self, path=None):
        self.items = []
        self.lock = threading.Lock()
        self.path = path
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["t0", "t1", "phase", "speaker", "source", "text"])

    def add(self, u):
        with self.lock:
            self.items.append(u)
        if self.path:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([f"{u.t0:.3f}", f"{u.t1:.3f}", u.phase,
                                        C.ROBOT_LABEL if u.robot else u.speaker,
                                        u.source, u.text])

    def recent(self, seconds=None, since=None):
        now = time.time()
        with self.lock:
            return [u for u in self.items
                    if (seconds is None or u.t1 >= now - seconds)
                    and (since is None or u.t1 >= since)]

    @staticmethod
    def format(items):
        return "\n".join(f"{C.ROBOT_LABEL if u.robot else u.speaker}: {u.text}"
                         for u in items if u.text)


@dataclass
class Context:
    participants: list
    phase: str
    policy: str
    scenario: dict        # config.SCENARIOS entry (name, intro, topics, facts)
    shares: dict          # name -> speaking share or None
    history: list         # recent Utterances, oldest first
    addressed_by: str = None
    addressed_text: str = ""
    extra: dict = field(default_factory=dict)


class Responder:
    name = "base"

    def reply(self, ctx):
        """Return one line for Furhat to say, or None to stay silent."""
        raise NotImplementedError


class FactResponder(Responder):
    """Cycle through the scenario's neutral facts (the proposal's policy A rule)."""
    name = "facts"

    def __init__(self):
        self.idx = 0

    def reply(self, ctx):
        facts = ctx.scenario["facts"]
        fact = facts[self.idx % len(facts)]
        self.idx += 1
        return fact


class LlmResponder(Responder):
    """Chat model over an OpenAI-compatible HTTP API; facts as fallback."""
    name = "llm"

    SYSTEM = (
        "You are Furhat, a social robot sitting with a small group of people who "
        "discuss a decision task. You are a participant who may join in, not the "
        "leader. Someone has just addressed you. Reply in English with one or two "
        "short spoken sentences (under 30 words), no lists or markup. Stay neutral: "
        "never recommend or vote for an option and never reveal information the "
        "group has not mentioned; you may restate the task or the neutral facts, "
        "summarize what was said, or hand the question back to the group."
    )

    def __init__(self, url=C.LLM_URL, model=C.LLM_MODEL, key_env=C.LLM_API_KEY_ENV,
                 timeout=C.LLM_TIMEOUT):
        self.url, self.model, self.timeout = url, model, timeout
        self.key = os.environ.get(key_env, "")
        self.fallback = FactResponder()
        self.last_error = ""

    def messages(self, ctx):
        sc = ctx.scenario
        shares = ", ".join(f"{p} {'n/a' if s is None else f'{s:.0%}'}"
                           for p, s in ctx.shares.items())
        situation = (f"Task: {sc['intro']}\nNeutral facts: {' '.join(sc['facts'])}\n"
                     f"Participants: {', '.join(ctx.participants)}. "
                     f"Speaking shares so far: {shares}.")
        talk = Transcript.format(ctx.history) or "(nothing recognized yet)"
        ask = (f"{ctx.addressed_by or 'Someone'} said to you: \"{ctx.addressed_text}\""
               if ctx.addressed_text else "You were asked to say something.")
        return [{"role": "system", "content": self.SYSTEM + "\n\n" + situation},
                {"role": "user", "content": f"Conversation so far:\n{talk}\n\n{ask}\n"
                                            "What do you say?"}]

    def complete(self, messages):
        body = json.dumps({"model": self.model, "messages": messages,
                           "temperature": 0.3, "max_tokens": 80}).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.url, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)["choices"][0]["message"]["content"].strip()

    def reply(self, ctx):
        try:
            text = self.complete(self.messages(ctx))
            self.last_error = ""
            return text or self.fallback.reply(ctx)
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return self.fallback.reply(ctx)


def make_responder(name=C.RESPONDER):
    return {"facts": FactResponder, "llm": LlmResponder}[name]()
