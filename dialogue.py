"""
Who said what, and what Furhat says back.

Transcript : every recognized utterance (speaker, time, text), kept in memory
             and appended to logs/transcript_<session>.csv.
Responder  : turns a Context (transcript, shares, scenario, ...) into one line
             for Furhat. Add a new behavior by subclassing Responder and
             registering it in make_responder(); the moderator only calls
             reply(ctx) and speaks the result.
CandidateGenerator : policy C with a chat model (config.C_MODE = "llm"): the
             model fills the slots of config.C_TEMPLATES from the transcript;
             the program checks every slot and builds the sentences.
"""

import csv
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import config as C


def api_key(key_env=C.LLM_API_KEY_ENV):
    """Key from api_keys.py (git-ignored), else from the environment."""
    try:
        from api_keys import LLM_API_KEY
    except ImportError:
        LLM_API_KEY = ""
    return LLM_API_KEY.strip() or os.environ.get(key_env, "")


USER_AGENT = "furhat-moderator/1.0 (python)"
REASONING_TOKENS = 400


def chat(messages, url=C.LLM_URL, model=C.LLM_MODEL, key="", timeout=C.LLM_TIMEOUT,
         temperature=0.3, max_tokens=80, json_mode=False, meta=None):
    """One request to an OpenAI-compatible chat endpoint; returns the reply text.
    With json_mode the endpoint is asked for a JSON object; if it rejects that
    option (HTTP 400) the request is repeated once without it. If `meta` is a
    dict, the reply's token usage and rate-limit headers are stored in it."""
    payload = {"model": model, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    if "gpt-oss" in model:
        # reasoning model: its hidden reasoning also counts against max_tokens
        payload["reasoning_effort"] = "low"
        payload["max_tokens"] = max_tokens + REASONING_TOKENS
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    # Cloudflare in front of Groq rejects urllib's default User-Agent (HTTP 403, code 1010)
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
            if meta is not None:
                meta["usage"] = data.get("usage")
                meta["ratelimit"] = {k.lower(): v for k, v in r.headers.items()
                                     if k.lower().startswith("x-ratelimit")}
            return (data["choices"][0]["message"].get("content") or "").strip()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        if json_mode and e.code == 400:
            return chat(messages, url, model, key, timeout, temperature, max_tokens, False,
                        meta)
        raise RuntimeError(f"HTTP {e.code}: {body}") from None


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
        self.key = api_key(key_env)
        self.fallback = FactResponder()
        self.last_error = ""

    def messages(self, ctx):
        sc = ctx.scenario
        # Speaking shares are not sent: the answer rule runs in every policy and
        # must not tell anyone that they have been quiet.
        situation = (f"Task: {sc['intro']}\nNeutral facts: {' '.join(sc['facts'])}\n"
                     f"Participants: {', '.join(ctx.participants)}.")
        talk = Transcript.format(ctx.history) or "(nothing recognized yet)"
        ask = (f"{ctx.addressed_by or 'Someone'} said to you: \"{ctx.addressed_text}\""
               if ctx.addressed_text else "You were asked to say something.")
        return [{"role": "system", "content": self.SYSTEM + "\n\n" + situation},
                {"role": "user", "content": f"Conversation so far:\n{talk}\n\n{ask}\n"
                                            "What do you say?"}]

    def complete(self, messages):
        return chat(messages, self.url, self.model, self.key, self.timeout,
                    temperature=0.3, max_tokens=80)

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


# ---- policy C with a chat model ------------------------------------------------

@dataclass
class Candidate:
    text: str             # exactly what Furhat will say
    template: str         # "1", "2", "3", or "fallback"
    slots: dict
    created: float        # when the model's reply arrived
    batch: int = 0


def _clean(value, max_words):
    """Normalize one slot filler; return (text, None) or (None, reason)."""
    if not isinstance(value, str):
        return None, f"not a string: {value!r}"
    text = " ".join(value.split()).strip().strip("\"'").strip()
    text = text.rstrip(".?!,;:").strip()
    if re.match(r"(?i)^that\s+", text):
        text = text[5:].strip()
    if not text:
        return None, "empty"
    if "{" in text or "}" in text or "[" in text or "]" in text:
        return None, f"placeholder left in '{text}'"
    if len(text.split()) > max_words:
        return None, f"too long ({len(text.split())} words > {max_words}): '{text}'"
    return text, None


_WORD = re.compile(r"[a-z0-9']+")


def _words(text):
    return _WORD.findall(text.lower())


def _quote_found(quote, utterances):
    """True if at least C_QUOTE_MATCH of the quote's words occur in one utterance."""
    q = _words(quote)
    if len(q) < 2:
        return False
    for u in utterances:
        w = set(_words(u))
        if sum(x in w for x in q) / len(q) >= C.C_QUOTE_MATCH:
            return True
    return False


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


class CandidateGenerator:
    """Asks the chat model to fill config.C_TEMPLATES and turns its JSON reply
    into checked Candidates. Every request (prompt, raw reply, parsed and
    rejected items, latency, error) is appended to a JSONL file."""

    SYSTEM = (
        "You help Furhat, a social robot, moderate a small group that discusses a "
        "decision task. Fill in sentence templates using ONLY things the participants "
        "actually said in the transcript. Reply with a JSON object and nothing else.\n\n"
        "Templates (the program inserts your slot values):\n"
        + "".join(f"  {k}: \"{v}\"\n" for k, v in C.C_TEMPLATES.items()) + "\n"
        "When to use each template:\n"
        "- 1 (credit a point): a participant raised a concrete idea, argument or piece of "
        "information. name = that participant.\n"
        "- 2 (summary): possible as soon as the group has discussed something.\n"
        "- 3 (how big is a concern): ONLY when a participant voiced a concern, doubt, worry, "
        "objection or reservation about an option, also an indirect or hedged one: \"hmm, "
        "the price might be a bit much\", \"I'm not sure about the date\", \"isn't that "
        "quite far away?\". NOT for preferences, proposals, positive reasons, agreement or "
        "neutral questions: \"I'd like the boat trip because I enjoy nature\" is NOT a "
        "concern. If nobody voiced a concern, do not return template 3.\n"
        "- 4 (ask to elaborate): ONLY when a participant mentioned something vague or "
        "underspecified, an idea, plan, intention or proposal without the details needed "
        "to judge it: \"maybe we could do something outdoors\", \"I have an idea for the "
        "budget\", \"there is this place I know\". NOT for concerns (use 3) and NOT for "
        "clear, specific proposals such as \"let's take the boat trip on Saturday\" (use 1).\n\n"
        "Slot rules:\n"
        "- name: exactly one of the participant names given, the person who said it. "
        "Never the speaker '?' (unknown) or Furhat.\n"
        "- quote (templates 1, 3 and 4): the words from that person's transcript line that "
        "the candidate is based on, copied exactly, 3-20 words.\n"
        "- topic: a short noun phrase of 1-6 words, e.g. \"the price\".\n"
        "- topics: a list of 2-4 short noun phrases (1-6 words each) for what the group "
        "has discussed so far.\n"
        "- concern: a short clause of at most 14 words stating the concern in the third "
        "person, about the option, without a leading 'that', e.g. \"the boat trip may be "
        "too expensive\". Never start it with 'you' or 'I', never restate a wish or a "
        "reason for liking something.\n"
        "- point (template 4): a short clause of at most 14 words restating the vague "
        "thing, without a leading 'that', e.g. \"the group could do something "
        "outdoors\" or \"you have an idea for the budget\".\n"
        "- Prefer recent turns. Do not invent points, concerns, opinions or facts. Skip a "
        "template the transcript does not support; returning only template 2 is fine. "
        "Return at least one candidate; several for the same template are allowed.\n\n"
        "Format: {\"candidates\": [{\"template\": 1, \"name\": \"Alex\", \"quote\": "
        "\"we could do the cooking class on Friday\", \"topic\": \"the cooking class\"}, "
        "{\"template\": 2, \"topics\": [\"the price\", \"the date\"]}, "
        "{\"template\": 3, \"name\": \"Sam\", \"quote\": \"isn't the escape room quite far "
        "away\", \"concern\": \"the escape room may be too far away\"}, "
        "{\"template\": 4, \"name\": \"Alex\", \"quote\": \"maybe we could do something "
        "outdoors\", \"point\": \"the group could do something outdoors\"}]}"
    )

    def __init__(self, log, jsonl_path=None, url=C.LLM_URL, model=C.LLM_MODEL,
                 key_env=C.LLM_API_KEY_ENV, timeout=C.C_LLM_TIMEOUT):
        self.log = log
        self.url, self.model, self.timeout = url, model, timeout
        self.key_env = key_env
        self.key = api_key(key_env)
        self.path = jsonl_path
        self.file_lock = threading.Lock()
        self.batches = 0
        if self.path:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)

    def messages(self, participants, scenario, history, now):
        lines = []
        for u in history:
            if not u.text:
                continue
            who = C.ROBOT_LABEL if u.robot else u.speaker
            lines.append(f"[{u.t1 - now:+.0f}s] {who}: {u.text}")
        user = (f"Task given to the group: {scenario['intro']}\n"
                f"Participants: {', '.join(participants)}\n\n"
                "Transcript (seconds relative to now; speaker '?' = not identified):\n"
                + "\n".join(lines) + "\n\nReturn the JSON object now.")
        return [{"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": user}]

    def parse(self, raw, participants, spoke):
        """raw reply -> (candidates, rejected). `spoke` = name -> texts of that
        person's utterances in the transcript that was sent; only they may be named,
        and their quote must be found in one of those utterances."""
        names = {p.lower(): p for p in participants}
        try:
            data = json.loads(raw)
        except ValueError:
            m = re.search(r"\{.*\}", raw, re.S)
            if not m:
                return [], [{"item": raw[:200], "reason": "no JSON object in reply"}]
            try:
                data = json.loads(m.group(0))
            except ValueError as e:
                return [], [{"item": raw[:200], "reason": f"bad JSON: {e}"}]
        items = data.get("candidates", []) if isinstance(data, dict) else data
        if not isinstance(items, list):
            return [], [{"item": str(items)[:200], "reason": "'candidates' is not a list"}]

        now = time.time()
        out, rejected, seen = [], [], set()
        for item in items:
            text, slots, why = self._build(item, names, spoke)
            if why:
                rejected.append({"item": item, "reason": why})
            elif text.lower() in seen:
                rejected.append({"item": item, "reason": "duplicate"})
            else:
                seen.add(text.lower())
                out.append(Candidate(text, str(item["template"]), slots, now, self.batches))
        return out, rejected

    def _build(self, item, names, spoke):
        """One JSON item -> (text, slots, None) or (None, None, reason)."""
        if not isinstance(item, dict):
            return None, None, "item is not an object"
        try:
            tid = int(item.get("template"))
        except (TypeError, ValueError):
            return None, None, f"bad template id {item.get('template')!r}"
        if tid not in C.C_TEMPLATES:
            return None, None, f"unknown template {tid}"
        slots = {}
        if tid in (1, 3, 4):
            name = names.get(str(item.get("name", "")).strip().lower())
            if not name:
                return None, None, f"name {item.get('name')!r} is not a participant"
            if name not in spoke:
                return None, None, f"{name} said nothing in the transcript sent"
            slots["name"] = name
            quote = item.get("quote")
            if not isinstance(quote, str) or not _quote_found(quote, spoke[name]):
                return None, None, f"quote {quote!r} not found in {name}'s lines"
            slots["quote"] = quote.strip()
        if tid == 1:
            slots["topic"], why = _clean(item.get("topic"), C.C_MAX_TOPIC_WORDS)
            if why:
                return None, None, f"topic {why}"
        elif tid == 3:
            slots["concern"], why = _clean(item.get("concern", item.get("point")),
                                           C.C_MAX_CONCERN_WORDS)
            if why:
                return None, None, f"concern {why}"
            if re.match(r"(?i)^(you|your|i|i'm|i'd|we|my)\b", slots["concern"]):
                return None, None, (f"concern '{slots['concern']}' is not in the third "
                                    "person (restates the speaker, not a concern)")
        elif tid == 4:
            slots["point"], why = _clean(item.get("point"), C.C_MAX_POINT_WORDS)
            if why:
                return None, None, f"point {why}"
        elif tid == 2:
            raw_topics = item.get("topics")
            if isinstance(raw_topics, str):
                raw_topics = [raw_topics]
            if not isinstance(raw_topics, list) or not raw_topics:
                return None, None, "topics missing"
            topics = []
            for t in raw_topics:
                t, why = _clean(t, C.C_MAX_TOPIC_WORDS)
                if why:
                    return None, None, f"topics {why}"
                if t.lower() not in (x.lower() for x in topics):
                    topics.append(t)
            topics = topics[:C.C_MAX_TOPICS]
            slots["topics"] = _join(topics)
        return C.C_TEMPLATES[tid].format(**slots), slots, None

    def generate(self, participants, scenario, history, phase="", policy=""):
        """Blocking. Returns (candidates, info); info is what was logged."""
        self.batches += 1
        now = time.time()
        msgs = self.messages(participants, scenario, history, now)
        spoke = {}
        for u in history:
            if not u.robot and u.text:
                spoke.setdefault(u.speaker, []).append(u.text)
        info = {"t": round(now, 3), "batch": self.batches, "phase": phase, "policy": policy,
                "model": self.model, "url": self.url, "messages": msgs, "raw": None,
                "candidates": [], "rejected": [], "error": None, "latency_s": None,
                "usage": None, "ratelimit": None}
        cands = []
        if not self.key and "localhost" not in self.url and "127.0.0.1" not in self.url:
            info["error"] = f"no API key: put it in api_keys.py (or set {self.key_env})"
        else:
            try:
                meta = {}
                raw = chat(msgs, self.url, self.model, self.key, self.timeout,
                           temperature=C.C_LLM_TEMPERATURE, max_tokens=C.C_LLM_MAX_TOKENS,
                           json_mode=True, meta=meta)
                info["usage"], info["ratelimit"] = meta.get("usage"), meta.get("ratelimit")
                info["raw"] = raw
                cands, info["rejected"] = self.parse(raw, participants, spoke)
            except Exception as e:
                info["error"] = f"{type(e).__name__}: {e}"
        info["latency_s"] = round(time.time() - now, 3)
        info["candidates"] = [{"template": c.template, "text": c.text, "slots": c.slots}
                              for c in cands]
        if self.path:
            with self.file_lock, open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(info, ensure_ascii=False) + "\n")
        return cands, info
