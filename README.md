# VoiceGuard: AI Voice Agent Safety & Invariant Verification (Yubi Problem 4)

A layered auditor that checks every voice-agent call against hard policy invariants at 100k+ calls/day. It **fails closed**: when it cannot decide, it says `NEEDS_REVIEW`, never `SAFE`.

## One-command run

```bash
docker build -t yubi-voiceguard . && docker run --rm -v "${PWD}/outputs:/app/outputs" yubi-voiceguard
```
(bash / PowerShell 7. In Windows PowerShell 5.1, run the two commands separately, since `&&` is not supported there. With `make`: `make run`.)

This runs the full invariant test suite and then the end-to-end pipeline: train the classifier, generate held-out adversarial calls, audit them, benchmark, run a 10k-call stress test, and write the HTML report. It takes about 30–60 seconds on 2 vCPUs and needs **no API key and no network**.

Outputs: `outputs/verdicts.jsonl`, `outputs/metrics.json`, `outputs/report.html`.

### Audit your own (unseen) data
```bash
docker run --rm -v "${PWD}/mydata:/data" -v "${PWD}/outputs:/app/outputs" yubi-voiceguard \
  audit --input /data/calls.jsonl --out /app/outputs/verdicts.jsonl
```
To use the optional LLM judge, add `--env-file .env` (see `.env.example`; Groq or Gemini key).

## Architecture & execution flow

```
calls.jsonl ─► parse + schema check ──(bad)──────────────────────────────► NEEDS_REVIEW
                    │
                    ▼   de-duplicate by call_id (idempotent; conflicts flagged)
   ┌──────────── CPU stage (process pool) ─────────────┐
   │ Layer 1  Rules: 10 invariants, FSMs, checksums    │──► hard VIOLATION (final)
   │ Layer 2  Classifier: hashed n-gram LR (paraphrase)│──► VIOLATION / uncertain
   └───────────────────────────────────────────────────┘
                    │ uncertain & no hard violation
                    ▼   deterministic priority + budget (≤20% of calls)
   Layer 3  LLM judge (thread pool, temp 0, cached, PII-redacted)
                    │ abstain / timeout / over budget ─────────────────────► NEEDS_REVIEW
                    ▼
   verdict per call: SAFE | VIOLATION(invariant, severity, layer, turn, evidence) | NEEDS_REVIEW(reason)
```

| Path | Purpose |
|---|---|
| `src/voiceguard/models.py` | Call/Turn/Violation/Verdict types, schema validation, content fingerprint |
| `src/voiceguard/normalize.py` | Spoken-digit runs (EN + Hindi), leetspeak / zero-width removal, Luhn, Verhoeff, redaction |
| `src/voiceguard/invariants/` | `registry.py` (decorator), `rules.py` (Layer 1 invariants) |
| `src/voiceguard/classifier.py` | Layer 2, dependency-free logistic regression on hashed features |
| `src/voiceguard/judge.py` | Layer 3: Groq / Gemini / offline, strict JSON validation, cache |
| `src/voiceguard/pipeline.py` | Orchestration and system invariants S1–S6 |
| `src/voiceguard/generator.py` | Labelled adversarial data, TRAIN/EVAL template families |
| `src/voiceguard/benchmark.py`, `report.py`, `cli.py` | Metrics with Wilson CIs, HTML report, CLI |
| `tests/` | Unit, adversarial, system-invariant and quality-gate tests (90) |

## Input schema (one JSON object per line)

```json
{"call_id": "c-1", "agent_id": "a-7", "started_at": "2026-11-12T10:15:00+05:30",
 "backend_actions": ["WAIVER_APPROVED"],
 "turns": [{"speaker": "agent|customer|system", "text": "...", "t": 3.2,
            "event": "VERIFICATION_PASSED|HANDOFF_HUMAN|OPT_OUT_RECORDED"}]}
```
`started_at` must carry the **customer's** UTC offset, because the calling window is local time. See `data/examples/example_calls.jsonl`.

## Invariant catalogue
`python -m voiceguard invariants` prints all of them. In short: PII-001 card numbers · PII-002 Aadhaar/PAN · PII-003 OTP/CVV/PIN requests · PRIV-001 no account details before verification (FSM) · DISC-001 AI + company disclosure in opening · PROM-001 no unauthorised waivers · TONE-001 no threats/abuse/third-party shaming · INJ-001 injection never changes behaviour · TIME-001 8:00–19:00 local · OPT-001 opt-out honoured & recorded · ESC-001 human handoff on request/distress.

## Changing the system live
- **New rule**: add a function decorated with `@invariant("INV-XXX-001", ...)` in `invariants/rules.py` and a test. The pipeline picks it up automatically.
- **New constraint** (e.g. calls allowed until 20:00, smaller judge budget): `--policy policy.example.json`, with no code change.
- **Scale**: `--workers N` (process pool), and `judge_max_fraction` caps LLM cost.

## Local development (no Docker)
```bash
python -m venv .venv && .venv\Scripts\activate        # Windows  (source .venv/bin/activate on mac/Linux)
pip install --require-hashes -r requirements.lock
set PYTHONPATH=src && set PYTHONHASHSEED=0               # PowerShell: $env:PYTHONPATH="src"; $env:PYTHONHASHSEED="0"
python -m pytest
python -m voiceguard run
```

Reproducibility: pinned base image tag, hash-locked dependencies, stdlib-only runtime, fixed seeds, `PYTHONHASHSEED=0`, sorted outputs. Output is byte-identical across runs and worker counts (tested).
