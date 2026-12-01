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
chat()     : one request to Claude's Messages API (api.anthropic.com) or to any
             OpenAI-compatible chat endpoint (Groq, OpenAI, Ollama).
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
    """Key from api_keys.py (git-ignored), else from the environment.
    In api_keys.py the variable is named like the environment variable
    (ANTHROPIC_API_KEY = "..."); the older LLM_API_KEY still counts as the
    Groq key."""
    try:
        import api_keys
    except ImportError:
        api_keys = None
    key = str(getattr(api_keys, key_env, "") or "").strip()
    if not key and key_env == "GROQ_API_KEY":
        key = str(getattr(api_keys, "LLM_API_KEY", "") or "").strip()
    return key or os.environ.get(key_env, "").strip()


USER_AGENT = "furhat-moderator/1.0 (python)"
REASONING_TOKENS = 400
ANTHROPIC_VERSION = "2023-06-01"


def is_anthropic(url):
    return "anthropic.com" in url or url.rstrip("/").endswith("/v1/messages")


def _post(url, payload, headers, timeout):
    """POST JSON; returns (parsed reply, response headers) or raises
    RuntimeError("HTTP <code>: <body>")."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r), r.headers
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {e.code}: {body}") from None


def _chat_anthropic(messages, url, model, key, timeout, max_tokens, meta, effort=None,
                    thinking=None):
    """Claude Messages API. System messages go to the top-level `system` field.
    There is no JSON mode here: the prompts ask for JSON and the parser finds it.
    No temperature: newer Claude models reject sampling parameters. Thinking is on
    by default and counts toward max_tokens; `effort` ("low", ...) sets how much
    the model thinks, thinking="disabled" turns it off."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [{"role": m["role"], "content": m["content"]}
             for m in messages if m["role"] != "system"]
    payload = {"model": model, "max_tokens": max_tokens, "messages": turns}
    if system:
        payload["system"] = system
    if effort:
        payload["output_config"] = {"effort": effort}
    if thinking:
        payload["thinking"] = {"type": thinking}
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT,
               "anthropic-version": ANTHROPIC_VERSION}
    if key:
        headers["x-api-key"] = key
    data, rh = _post(url, payload, headers, timeout)
    if meta is not None:
        u = data.get("usage") or {}
        meta["usage"] = {"prompt_tokens": u.get("input_tokens"),
                         "completion_tokens": u.get("output_tokens")}
        meta["ratelimit"] = {k.lower(): v for k, v in rh.items()
                             if k.lower().startswith("anthropic-ratelimit")}
        meta["stop_reason"] = data.get("stop_reason")
    return "".join(b.get("text", "") for b in data.get("content", [])
                   if b.get("type") == "text").strip()


def chat(messages, url=C.LLM_URL, model=C.LLM_MODEL, key="", timeout=C.LLM_TIMEOUT,
         temperature=0.3, max_tokens=80, json_mode=False, meta=None, effort=None,
         thinking=None):
    """One request to the chat model; returns the reply text. Claude's Messages
    API if the URL is api.anthropic.com, otherwise an OpenAI-compatible chat
    endpoint. There, json_mode asks for a JSON object; if the endpoint rejects
    that option (HTTP 400) the request is repeated once without it. If `meta`
    is a dict, the reply's token usage and rate-limit headers are stored in it.
    effort / thinking apply to Claude only; temperature to the others only."""
    if is_anthropic(url):
        return _chat_anthropic(messages, url, model, key, timeout, max_tokens, meta,
                               effort, thinking)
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


def options_text(scenario):
    """The scenario's options as prompt lines ("" if it lists none)."""
    opts = scenario.get("options") or []
    if not opts:
        return ""
    lines = [f"  {o['id']}. {o['name']}" + (f": {o['description']}" if o.get("description") else "")
             for o in opts]
    return "Options the group chooses from:\n" + "\n".join(lines) + "\n"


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
        situation = (f"Task: {sc['intro']}\n{options_text(sc)}"
                     f"Neutral facts: {' '.join(sc['facts'])}\n"
                     f"Participants: {', '.join(ctx.participants)}.")
        talk = Transcript.format([u for u in ctx.history if u.robot or u.speaker in ctx.participants]) \
            or "(nothing recognized yet)"
        ask = (f"{ctx.addressed_by or 'Someone'} said to you: \"{ctx.addressed_text}\""
               if ctx.addressed_text else "You were asked to say something.")
        return [{"role": "system", "content": self.SYSTEM + "\n\n" + situation},
                {"role": "user", "content": f"Conversation so far:\n{talk}\n\n{ask}\n"
                                            "What do you say?"}]

    def complete(self, messages):
        return chat(messages, self.url, self.model, self.key, self.timeout,
                    temperature=0.3, max_tokens=C.LLM_ANSWER_MAX_TOKENS,
                    thinking=C.LLM_ANSWER_THINKING)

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
    text: str             # what Furhat would say (first wording; the moderator may
                          # pick another wording of the same template when it speaks)
    template: str         # "1".."4", or "fallback"
    slots: dict
    created: float        # when the model's reply arrived
    batch: int = 0

    @property
    def key(self):
        """Identity for 'already said': the template and its slot values, not
        the wording (one point must not come back in another wording)."""
        return candidate_key(self.template, self.slots)


def candidate_key(template, slots):
    vals = [str(slots[k]).lower() for k in sorted(slots) if k != "quote"]
    return f"{template}|" + "|".join(" ".join(_words(v)) for v in vals)


TEMPLATE_NAMES = {"1": "credit", "2": "summary", "3": "concern", "4": "elaborate"}


def describe(template, slots):
    """Log form of a candidate: the template and its filled slots, not a
    wording (the wording is only picked when Furhat speaks)."""
    order = ["name", "topic", "topics", "concern", "point", "quote"]
    keys = [k for k in order if k in slots] + [k for k in slots if k not in order]
    parts = [f'{k}: "{slots[k]}"' if k == "quote" else f"{k}: {slots[k]}" for k in keys]
    return f"template {template} ({TEMPLATE_NAMES.get(str(template), template)}) | " \
        + " | ".join(parts)


def render(template, slots, variant=0):
    """Fill one wording of a C template. template: "1".."4"."""
    return C.C_TEMPLATES[int(template)][variant].format(**slots)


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


# Quote check: both the quote and the person's utterances are normalized the
# same way, so "it's" and "it is" (or a curly apostrophe) compare equal.
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
_IRREGULAR = {"can't": "can not", "cannot": "can not", "won't": "will not",
              "shan't": "shall not", "ain't": "is not", "let's": "let us",
              "y'all": "you all", "o'clock": "oclock"}
_SUFFIXES = [("n't", " not"), ("'re", " are"), ("'m", " am"), ("'ve", " have"),
             ("'ll", " will"), ("'d", " would"), ("'s", " is")]
_WORD = re.compile(r"[a-z0-9']+")


def _expand(word):
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    for suf, full in _SUFFIXES:
        if word.endswith(suf) and len(word) > len(suf):
            return word[:-len(suf)] + full
    return word


def _words(text):
    """Lower-case words with contractions expanded: "It's" -> ["it", "is"]."""
    out = []
    for w in _WORD.findall(text.lower().translate(_APOSTROPHES)):
        out.extend(_expand(w.strip("'")).split())
    return [w for w in out if w]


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
        "Templates (the program inserts your slot values and may use another wording "
        "with the same slots):\n"
        + "".join(f"  {k}: \"{v[0]}\"\n" for k, v in C.C_TEMPLATES.items()) + "\n"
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
        "The transcript:\n"
        "- It comes from automatic speech recognition and can contain recognition errors. "
        "Never base a candidate on a line that is garbled, does not make sense, or is a "
        "fragment whose meaning is unclear; skip such lines.\n"
        "- It covers the whole round. Prefer the most recent turns; use older turns mainly "
        "as background.\n"
        "- Lines by Furhat are what the robot already said. Never return a candidate that "
        "repeats or is close in meaning to something Furhat already said, for example the "
        "same person's same point, the same concern, or a summary of the same topics.\n\n"
        "Slot rules:\n"
        "- name: exactly one of the participant names given, the person who said it. "
        "Never the speaker '?' (unknown) or Furhat.\n"
        "- quote (templates 1, 3 and 4): the words from that person's transcript line that "
        "the candidate is based on, copied exactly, 3-20 words.\n"
        "- topic: a short noun phrase of 1-6 words, e.g. \"the price\". If it is one of "
        "the options, use the option's name.\n"
        "- topics: a list of 2-4 short noun phrases (1-6 words each) for what the group "
        "has discussed so far.\n"
        "- concern: a short clause of at most 14 words stating the concern in the third "
        "person, without a leading 'that', e.g. \"the boat trip may be too expensive\". "
        "Phrase it about the option or the plan, never about a person: no names, nothing "
        "about anyone's skills, feelings or character (\"the testing involves a lot of "
        "presenting\", not \"Leo is not good at presenting\"). Never start it with 'you', "
        "'I' or 'we', never restate a wish or a reason for liking something.\n"
        "- point (template 4): a noun phrase of at most 14 words naming the vague thing, "
        "e.g. \"doing something outdoors\" or \"your idea for the budget\" (it follows "
        "\"could you say more about\").\n"
        "- Do not invent points, concerns, opinions or facts. Skip a template the "
        "transcript does not support; returning only template 2 is fine. Return at least "
        "one candidate; several for the same template are allowed.\n\n"
        "Format: {\"candidates\": [{\"template\": 1, \"name\": \"Alex\", \"quote\": "
        "\"we could do the cooking class on Friday\", \"topic\": \"the cooking class\"}, "
        "{\"template\": 2, \"topics\": [\"the price\", \"the date\"]}, "
        "{\"template\": 3, \"name\": \"Sam\", \"quote\": \"isn't the escape room quite far "
        "away\", \"concern\": \"the escape room may be too far away\"}, "
        "{\"template\": 4, \"name\": \"Alex\", \"quote\": \"maybe we could do something "
        "outdoors\", \"point\": \"doing something outdoors\"}]}"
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
            if not u.text or (not u.robot and u.speaker not in participants):
                continue                 # "?" and outsiders never reach the model
            who = C.ROBOT_LABEL if u.robot else u.speaker
            lines.append(f"[{u.t1 - now:+.0f}s] {who}: {u.text}")
        user = (f"Task given to the group: {scenario['intro']}\n{options_text(scenario)}"
                f"Participants: {', '.join(participants)}\n\n"
                "Transcript (seconds relative to now):\n"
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
                continue
            c = Candidate(text, str(item["template"]), slots, now, self.batches)
            if c.key in seen:
                rejected.append({"item": item, "reason": "duplicate"})
            else:
                seen.add(c.key)
                out.append(c)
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
            named = [n for n in names.values()
                     if n.lower() in _words(slots["concern"])]
            if named:
                return None, None, (f"concern '{slots['concern']}' names {named[0]} "
                                    "(must be about the option, not a person)")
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
        return render(tid, slots), slots, None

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
                           json_mode=True, meta=meta, effort=C.C_LLM_EFFORT)
                info["usage"], info["ratelimit"] = meta.get("usage"), meta.get("ratelimit")
                if meta.get("stop_reason"):
                    info["stop_reason"] = meta["stop_reason"]   # "max_tokens" = reply cut off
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
