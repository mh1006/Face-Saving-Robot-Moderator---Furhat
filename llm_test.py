"""
Quick check of the chat-model API before an experiment (no robot, no mic).

    python llm_test.py                 # endpoint / model from config.py (Claude by default)
    python llm_test.py --url https://api.groq.com/openai/v1/chat/completions \
        --model openai/gpt-oss-120b --key-env GROQ_API_KEY
    python llm_test.py --c-script       # also replay a scripted 3-person discussion
                                        # through policy C (one request per C_LLM_INTERVAL s)

Steps: key loaded? -> host resolves? -> TCP 443 reachable? -> one real chat
request (prints the reply and the latency). Each failure prints the likely cause.
With --c-script: every C_LLM_INTERVAL s of the script, the transcript so far
(the whole script, or the last C_CONTEXT_S s) goes to the model with the real policy-C prompt; the
accepted and rejected candidates and the token usage are printed, and every
request is saved to logs/llm_script_<time>.jsonl.
"""

import argparse
import json
import os
import re
import socket
import sys
import time
import urllib.request
from urllib.parse import urlparse

import config as C
from dialogue import ANTHROPIC_VERSION, USER_AGENT, CandidateGenerator, Utterance, api_key, chat, is_anthropic

# ---- scripted discussion for --c-script ------------------------------------
# Scenario "8" (splitting a course project), about 120 s, three members with
# their own wishes and worries. Only who said what is sent to the model.
SCRIPT_SCENARIO = "8"
SCRIPT_PEOPLE = ["Mia", "Leo", "Noah"]
SCRIPT = [
    (0, "Furhat", C.SCENARIOS["8"]["intro"]),
    (6, "Mia", "I think splitting by role makes the most sense. I'd really like to do the coding part, I want to get better at it."),
    (13, "Noah", "I'd rather we do everything together, like in a few long sessions. Then everyone knows the whole project."),
    (20, "Leo", "Hmm, yeah, both could work."),
    (24, "Mia", "Together takes forever though. If we split by role we can work in parallel."),
    (30, "Noah", "But then the coding part is way bigger than the rest. Someone ends up doing twice the work."),
    (37, "Leo", "And if we split by role, someone has to do the presentation. I'm not sure I'm the best person for that."),
    (44, "Mia", "I can present too, it's not a big deal."),
    (48, "Leo", "Maybe. I was thinking we could do it a bit differently, kind of mixing things."),
    (55, "Noah", "Mixing how?"),
    (58, "Leo", "Like, not fixed roles. I don't know exactly yet."),
    (63, "Mia", "The deadline is the week after exams, so I won't have much time at the end."),
    (70, "Noah", "I have a sort of system for planning this, it worked well last year."),
    (76, "Mia", "Okay, what is it?"),
    (79, "Noah", "Basically small weekly goals, and we check in every Monday."),
    (86, "Leo", "Also, the grading is per person, right? I just wonder how they will know who did what."),
    (93, "Mia", "We can write it in the report."),
    (97, "Leo", "Mm, okay. I guess that works."),
    (101, "Noah", "If we go by chapters, at least each person has their own part to show."),
    (108, "Mia", "Chapters are fine for writing, but the code doesn't split into chapters."),
    (114, "Leo", "Maybe we could take a bit of each idea."),
    (118, "Noah", "Okay, so roles for the code and chapters for the report?"),
]


def run_c_script(url, model, key_env, fast=False):
    """Replay SCRIPT through the real policy-C generator, one request per
    C_LLM_INTERVAL s of script time (and of real time unless fast)."""
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"llm_script_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    gen = CandidateGenerator(print, path, url=url, model=model, key_env=key_env)
    step_s = C.C_LLM_INTERVAL
    n_steps = int(max(t for t, _, _ in SCRIPT) // step_s) + 1
    totals = {"in": 0, "out": 0, "ok": 0, "rej": 0, "err": 0}
    by_template = {}
    print(f"\n[C] scripted discussion ({C.SCENARIOS[SCRIPT_SCENARIO]['name']}): "
          f"{len(SCRIPT)} lines, request every {step_s:.0f} s, "
          + ("whole transcript" if C.C_CONTEXT_S is None
             else f"last {C.C_CONTEXT_S:.0f} s of transcript") + " per request"
          + ("" if fast else f" (takes about {n_steps * step_s / 60:.0f} min)"))
    last_heard = -1.0
    for k in range(1, n_steps + 1):
        t_now = k * step_s
        t_wall = time.time()
        base = t_wall - t_now                   # script second 0 in wall-clock time
        history, new = [], []
        for t, who, text in SCRIPT:
            t1 = t + 0.35 * len(text.split())   # rough speaking time
            if t1 > t_now or (C.C_CONTEXT_S is not None and t1 < t_now - C.C_CONTEXT_S):
                continue
            history.append(Utterance(who, base + t, base + t1, text, "round", "script",
                                     robot=(who == "Furhat")))
            if who != "Furhat" and t1 > last_heard:
                new.append((who, text))
        print(f"\n--- t = {t_now:.0f} s " + "-" * 50)
        for who, text in new:
            print(f"   new  {who:5s} {text}")
        if not new:
            print("   (no new speech: the moderator would skip this request)")
        else:
            last_heard = max(t + 0.35 * len(x.split()) for t, w, x in SCRIPT
                             if w != "Furhat" and t + 0.35 * len(x.split()) <= t_now)
            cands, info = gen.generate(SCRIPT_PEOPLE, C.SCENARIOS[SCRIPT_SCENARIO], history,
                                       "round", "C")
            u = info.get("usage") or {}
            totals["in"] += u.get("prompt_tokens") or 0
            totals["out"] += u.get("completion_tokens") or 0
            rl = info.get("ratelimit") or {}
            print(f"   model: {info['latency_s']:.1f} s, tokens {u.get('prompt_tokens')} in / "
                  f"{u.get('completion_tokens')} out"
                  + (f", remaining this minute {rl['x-ratelimit-remaining-tokens']} tokens"
                     if "x-ratelimit-remaining-tokens" in rl else "")
                  + (" -- CUT OFF at C_LLM_MAX_TOKENS" if info.get("stop_reason") == "max_tokens"
                     else ""))
            if info["error"]:
                totals["err"] += 1
                print(f"   ERROR {info['error']}")
            for c in cands:
                totals["ok"] += 1
                by_template[c.template] = by_template.get(c.template, 0) + 1
                q, who = c.slots.get("quote"), c.slots.get("name")
                said = f'   <- {who}: "{q}"' if q else ""
                print(f"   OK  {c.template}: {c.text}{said}")
            for r in info["rejected"]:
                totals["rej"] += 1
                print(f"   REJ {r['reason']}")
        if not fast and k < n_steps:
            time.sleep(max(0.0, step_s - (time.time() - t_wall)))
    print(f"\n[C] done: {totals['ok']} candidates accepted "
          f"({', '.join(f'template {t}: {n}' for t, n in sorted(by_template.items()))}), "
          f"{totals['rej']} rejected, {totals['err']} errors; "
          f"tokens {totals['in']} in / {totals['out']} out in total")
    print(f"    every prompt and reply: {path}")

HINTS = {
    "401": "the key is wrong or revoked: check api_keys.py (no spaces, whole key, "
           "the variable named like LLM_API_KEY_ENV)",
    "credit balance": "the Claude organization has no credit left (Console > Billing)",
    "529": "Claude is overloaded right now: try again in a minute",
    "403": "blocked before reaching the model. 'error code: 1010' = Cloudflare refused "
           "the client signature; other 403s = network/region block (try a phone hotspot)",
    "404": "wrong URL or model name: check LLM_URL / LLM_MODEL in config.py",
    "429": "rate limit or monthly spend limit: wait a minute, or raise C_LLM_INTERVAL",
    "timed out": "no answer in time: firewall or captive portal on this network "
                 "(eduroam / lab LAN), or the service is slow; try a phone hotspot",
    "CERTIFICATE": "TLS intercepted (proxy / antivirus / campus firewall); try a phone hotspot",
    "getaddrinfo": "DNS failed: no internet on this network, or the host name is wrong",
}


def hint(err):
    for k, v in HINTS.items():
        if k in err:
            return v
    return "unexpected error, see the message above"


def list_models(url, key):
    """GET .../models next to .../chat/completions (or .../messages for Claude)."""
    if is_anthropic(url):
        req = urllib.request.Request(url.rsplit("/messages", 1)[0] + "/models",
                                     headers={"x-api-key": key, "User-Agent": USER_AGENT,
                                              "anthropic-version": ANTHROPIC_VERSION})
    else:
        req = urllib.request.Request(url.rsplit("/chat/completions", 1)[0] + "/models",
                                     headers={"Authorization": f"Bearer {key}",
                                              "User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            ids = sorted(m["id"] for m in json.load(r)["data"])
        print("   models available to this key (set one as LLM_MODEL):")
        for i in ids:
            print(f"      {i}")
    except Exception as e:
        print(f"   (could not list models: {e})")


def step(n, title):
    print(f"\n[{n}] {title}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=C.LLM_URL)
    ap.add_argument("--model", default=C.LLM_MODEL)
    ap.add_argument("--key-env", default=C.LLM_API_KEY_ENV,
                    help="name of the key in api_keys.py / the environment")
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--c-script", action="store_true",
                    help="after the checks, replay a scripted discussion through policy C")
    ap.add_argument("--fast", action="store_true",
                    help="with --c-script: do not wait between requests (may hit the TPM limit)")
    args = ap.parse_args()
    host = urlparse(args.url).hostname
    local = host in ("localhost", "127.0.0.1")
    print(f"endpoint {args.url}\nmodel    {args.model}\nAPI      "
          f"{'Claude Messages API' if is_anthropic(args.url) else 'OpenAI-compatible'}")

    step(1, "API key")
    key = api_key(args.key_env)
    if key:
        print(f"   ok: {key[:4]}...{key[-4:]} ({len(key)} chars)")
    elif local:
        print("   none (not needed for a local server)")
    else:
        print(f"   MISSING: put {args.key_env} = \"...\" in api_keys.py")
        sys.exit(1)
    proxies = {k: v for k, v in urllib.request.getproxies().items() if k in ("http", "https")}
    if proxies:
        print(f"   note: system proxy in use {proxies}")

    step(2, f"DNS {host}")
    try:
        ip = socket.getaddrinfo(host, None)[0][4][0]
        print(f"   ok: {ip}")
    except OSError as e:
        print(f"   FAILED: {e}\n   -> {hint('getaddrinfo')}")
        sys.exit(1)

    port = urlparse(args.url).port or (443 if args.url.startswith("https") else 80)
    step(3, f"TCP connect {host}:{port}")
    try:
        t = time.time()
        socket.create_connection((host, port), timeout=5).close()
        print(f"   ok: {1000 * (time.time() - t):.0f} ms")
    except OSError as e:
        print(f"   FAILED: {e}\n   -> port blocked by a firewall, or the server is not running")
        sys.exit(1)

    step(4, "chat request")
    msgs = [{"role": "system", "content": "You are Furhat, a social robot. Answer in one short sentence."},
            {"role": "user", "content": "Say hello to the group."}]
    try:
        t = time.time()
        text = chat(msgs, args.url, args.model, key, args.timeout,
                    max_tokens=C.LLM_ANSWER_MAX_TOKENS, thinking=C.LLM_ANSWER_THINKING)
        print(f"   ok: {time.time() - t:.2f} s\n   reply: {text}")
        if not text:
            print("   FAILED: empty reply (thinking used up max_tokens? raise LLM_ANSWER_MAX_TOKENS)")
            sys.exit(1)
        t = time.time()
        js = chat([{"role": "user", "content": 'Return {"greeting": "<one short hello>"} as JSON.'}],
                  args.url, args.model, key, args.timeout, max_tokens=C.C_LLM_MAX_TOKENS,
                  json_mode=True, effort=C.C_LLM_EFFORT)
        m = re.search(r"\{.*\}", js, re.S)        # Claude has no JSON mode; the parser
        json.loads(m.group(0) if m else js)      # finds the object, as here
        print(f"   JSON mode (policy C): ok, {time.time() - t:.2f} s: {js}")
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(f"   FAILED: {err}\n   -> {hint(err)}")
        if "model" in err:
            list_models(args.url, key)
        sys.exit(1)
    if time.time() - t > C.LLM_TIMEOUT:
        print(f"   note: slower than LLM_TIMEOUT ({C.LLM_TIMEOUT} s); answers would fall back")
    print("\nAll good: the moderator can use the chat model on this network.")
    if args.c_script:
        run_c_script(args.url, args.model, args.key_env, fast=args.fast)


if __name__ == "__main__":
    main()
