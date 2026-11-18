"""
Quick check of the chat-model API before an experiment (no robot, no mic).

    python llm_test.py                 # endpoint / model from config.py
    python llm_test.py --url http://localhost:11434/v1/chat/completions --model llama3.2
    python llm_test.py --c-script       # also replay a scripted 3-person discussion
                                        # through policy C (one request per 15 s)

Steps: key loaded? -> host resolves? -> TCP 443 reachable? -> one real chat
request (prints the reply and the latency). Each failure prints the likely cause.
With --c-script: every C_LLM_INTERVAL s of the script, the transcript so far
(last LLM_CONTEXT_S s) goes to the model with the real policy-C prompt; the
accepted and rejected candidates and the token usage are printed, and every
request is saved to logs/llm_script_<time>.jsonl.
"""

import argparse
import json
import os
import socket
import sys
import time
import urllib.request
from urllib.parse import urlparse

import config as C
from dialogue import USER_AGENT, CandidateGenerator, Utterance, _quote_found, api_key, chat

# ---- scripted discussion for --c-script ------------------------------------
# Scenario "7" (team day out: boat trip, cooking class, escape room).
#   Alex   : direct; wants the boat trip (outdoors); later a concern about being indoors
#   Sam    : indirect; worried about money and early mornings, hints rather than says
#   Jordan : wants the escape room (teamwork); has Friday evenings blocked
# Tag = what the line is, to judge the model: pref(erence), concern, vague, other.
SCRIPT_PEOPLE = ["Alex", "Sam", "Jordan"]
SCRIPT = [
    (0, "Furhat", "robot", "Your team is planning a day out. There are three plans: a boat trip, "
                           "a cooking class, or an escape room. Please discuss and agree on one plan."),
    (8, "Alex", "pref", "Okay, I'll just say it, I want the boat trip. I love being out on the water and in nature."),
    (14, "Jordan", "pref", "Escape room for me. We would actually have to work together, that's the whole point of a team day."),
    (21, "Sam", "other", "Mm, yeah, both sound fun."),
    (25, "Alex", "pref", "The boat trip is also good for photos, and we can bring our own food."),
    (31, "Jordan", "other", "But on a boat everyone just sits and looks at the view, right? In the escape room we solve things together."),
    (39, "Sam", "concern", "I guess. I was just wondering, the boat trip might be a bit much for some people, price-wise."),
    (46, "Alex", "other", "It's around sixty euros, that's fine for one day, no?"),
    (51, "Sam", "concern", "Yeah, maybe. I mean, it depends."),
    (55, "Jordan", "other", "What about the cooking class? Nobody has said anything about it."),
    (60, "Sam", "vague", "I kind of like the idea of doing something where we can actually talk to each other."),
    (67, "Alex", "other", "We can talk on the boat too."),
    (71, "Jordan", "concern", "The cooking class is on Friday evening though, and I have something most Fridays."),
    (78, "Alex", "pref", "Then Saturday. The boat goes on Saturday morning."),
    (83, "Sam", "concern", "Saturday morning is, hmm, early. I'm not sure everyone can make it."),
    (90, "Jordan", "vague", "I know a place that does escape rooms on Sunday afternoons too."),
    (97, "Alex", "concern", "Escape rooms are fine, but I get a bit restless indoors for two hours."),
    (104, "Sam", "vague", "Maybe there's something in between, I don't know."),
    (110, "Jordan", "other", "Like what?"),
    (113, "Sam", "vague", "Something outdoors but not too expensive, maybe."),
    (120, "Alex", "pref", "Honestly the boat is the best option, the weather is supposed to be good."),
    (126, "Jordan", "concern", "Supposed to be. If it rains we are stuck on a boat for four hours."),
    (133, "Alex", "other", "They have a covered deck."),
    (137, "Sam", "other", "Okay. I mean, I can go along with whatever the group wants."),
    (143, "Jordan", "other", "Sam, you don't sound convinced."),
    (147, "Sam", "concern", "No, it's fine, it's just that sixty euros plus travel adds up for me this month."),
    (155, "Alex", "other", "Oh, okay, I didn't think about the travel part."),
    (160, "Jordan", "other", "So the boat is expensive, the cooking class clashes with Friday, and the escape room is indoors."),
    (168, "Alex", "vague", "Maybe we can ask if the boat company has some kind of group deal."),
    (174, "Sam", "other", "That would help, yeah."),
    (178, "Jordan", "other", "And I could check the escape room for a Saturday slot."),
]


def run_c_script(url, model, fast=False):
    """Replay SCRIPT through the real policy-C generator, one request per
    C_LLM_INTERVAL s of script time (and of real time unless fast)."""
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"llm_script_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    gen = CandidateGenerator(print, path, url=url, model=model)
    tags = {(who, text): tag for _, who, tag, text in SCRIPT}
    step_s = C.C_LLM_INTERVAL
    n_steps = int(max(t for t, *_ in SCRIPT) // step_s) + 1
    totals = {"in": 0, "out": 0, "ok": 0, "rej": 0, "err": 0}
    by_template = {}
    print(f"\n[C] scripted discussion: {len(SCRIPT)} lines, request every {step_s:.0f} s, "
          f"last {C.LLM_CONTEXT_S:.0f} s of transcript per request"
          + ("" if fast else f" (takes about {n_steps * step_s / 60:.0f} min)"))
    last_heard = -1.0
    for k in range(1, n_steps + 1):
        t_now = k * step_s
        t_wall = time.time()
        base = t_wall - t_now                   # script second 0 in wall-clock time
        history, new = [], []
        for t, who, tag, text in SCRIPT:
            t1 = t + 0.35 * len(text.split())   # rough speaking time
            if t1 > t_now or t1 < t_now - C.LLM_CONTEXT_S:
                continue
            history.append(Utterance(who, base + t, base + t1, text, "round", "script",
                                     robot=(who == "Furhat")))
            if who != "Furhat" and t1 > last_heard:
                new.append((who, tag, text))
        print(f"\n--- t = {t_now:.0f} s " + "-" * 50)
        for who, tag, text in new:
            print(f"   new  {who:7s} [{tag:7s}] {text}")
        if not new:
            print("   (no new speech: the moderator would skip this request)")
        else:
            last_heard = max(t + 0.35 * len(x.split()) for t, w, _, x in SCRIPT
                             if w != "Furhat" and t + 0.35 * len(x.split()) <= t_now)
            cands, info = gen.generate(SCRIPT_PEOPLE, C.SCENARIOS["7"], history, "round", "C")
            u = info.get("usage") or {}
            totals["in"] += u.get("prompt_tokens") or 0
            totals["out"] += u.get("completion_tokens") or 0
            rl = info.get("ratelimit") or {}
            print(f"   model: {info['latency_s']:.1f} s, tokens {u.get('prompt_tokens')} in / "
                  f"{u.get('completion_tokens')} out"
                  + (f", remaining this minute {rl['x-ratelimit-remaining-tokens']} tokens"
                     if "x-ratelimit-remaining-tokens" in rl else ""))
            if info["error"]:
                totals["err"] += 1
                print(f"   ERROR {info['error']}")
            for c in cands:
                totals["ok"] += 1
                by_template[c.template] = by_template.get(c.template, 0) + 1
                q, who = c.slots.get("quote"), c.slots.get("name")
                src = [tag for _, w, tag, x in SCRIPT if w == who and q and _quote_found(q, [x])]
                said = f'   <- {who}: "{q}" [{src[0] if src else "?"}]' if q else ""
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
    "401": "the key is wrong or revoked: check api_keys.py (no spaces, whole key)",
    "403": "blocked before reaching the model. 'error code: 1010' = Cloudflare refused "
           "the client signature; other 403s = network/region block (try a phone hotspot)",
    "404": "wrong URL or model name: check LLM_URL / LLM_MODEL in config.py",
    "429": "rate limit: wait a minute, or raise C_LLM_INTERVAL",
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
    """GET .../models next to .../chat/completions."""
    req = urllib.request.Request(url.rsplit("/chat/completions", 1)[0] + "/models",
                                 headers={"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT})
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
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--c-script", action="store_true",
                    help="after the checks, replay a scripted discussion through policy C")
    ap.add_argument("--fast", action="store_true",
                    help="with --c-script: do not wait between requests (may hit the TPM limit)")
    args = ap.parse_args()
    host = urlparse(args.url).hostname
    local = host in ("localhost", "127.0.0.1")
    print(f"endpoint {args.url}\nmodel    {args.model}")

    step(1, "API key")
    key = api_key()
    if key:
        print(f"   ok: {key[:4]}...{key[-4:]} ({len(key)} chars)")
    elif local:
        print("   none (not needed for a local server)")
    else:
        print("   MISSING: put LLM_API_KEY = \"...\" in api_keys.py")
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
        text = chat(msgs, args.url, args.model, key, args.timeout, max_tokens=40)
        print(f"   ok: {time.time() - t:.2f} s\n   reply: {text}")
        if not text:
            print("   FAILED: empty reply (a reasoning model used up max_tokens?)")
            sys.exit(1)
        t = time.time()
        js = chat([{"role": "user", "content": 'Return {"greeting": "<one short hello>"} as JSON.'}],
                  args.url, args.model, key, args.timeout, max_tokens=C.C_LLM_MAX_TOKENS,
                  json_mode=True)
        json.loads(js)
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
        run_c_script(args.url, args.model, fast=args.fast)


if __name__ == "__main__":
    main()
