"""
Quick check of the chat-model API before an experiment (no robot, no mic).

    python llm_test.py                 # endpoint / model from config.py
    python llm_test.py --url http://localhost:11434/v1/chat/completions --model llama3.2

Steps: key loaded? -> host resolves? -> TCP 443 reachable? -> one real chat
request (prints the reply and the latency). Each failure prints the likely cause.
"""

import argparse
import json
import socket
import sys
import time
import urllib.request
from urllib.parse import urlparse

import config as C
from dialogue import USER_AGENT, api_key, chat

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


if __name__ == "__main__":
    main()
