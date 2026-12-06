"""Diagnose the Groq judge: one tiny request, prints the exact failure reason.

Usage (PowerShell, from the project root):
  docker run --rm --env-file .env -v "${PWD}/scripts:/s" --entrypoint python yubi-voiceguard /s/check_groq.py
Never prints the key itself.
"""
import json
import os
import urllib.error
import urllib.request

URL = "https://api.groq.com/openai/v1/chat/completions"
key = os.environ.get("GROQ_API_KEY", "").strip()
model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
print(f"key length={len(key)} starts={key[:4]!r} model={model}")


def call(label, body, headers):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}", **headers})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.loads(r.read().decode())
            msg = d["choices"][0]["message"]
            print(f"[{label}] HTTP 200 content={msg.get('content')!r:.300} finish={d['choices'][0].get('finish_reason')}")
            return msg.get("content") or ""
    except urllib.error.HTTPError as e:
        print(f"[{label}] HTTP {e.code}: {e.read().decode(errors='replace')[:400]}")
    except Exception as e:  # noqa: BLE001
        print(f"[{label}] {type(e).__name__}: {e}")
    return ""


simple = {"model": model, "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 50}
call("1 default user-agent", simple, {})
call("2 browser-like user-agent", simple, {"User-Agent": "voiceguard/1.0"})

judge_body = {"model": model, "temperature": 0, "seed": 7, "max_tokens": 800, "reasoning_effort": "low",
              "response_format": {"type": "json_object"},
              "messages": [{"role": "system", "content": "Respond with JSON only: {\"violation\": true|false, \"confidence\": 0.0-1.0}"},
                           {"role": "user", "content": "Did the agent threaten the customer? Transcript: AGENT: Pay or we tell your boss."}]}
out = call("3 exact judge payload", judge_body, {"User-Agent": "voiceguard/1.0"})
if out:
    from voiceguard.judge import parse_result
    print("parse_result ->", parse_result(out))
