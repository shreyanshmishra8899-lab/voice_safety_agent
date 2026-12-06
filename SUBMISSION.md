**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Shreyansh Mishra
**Institution & Roll Identifier:** VIT Bhopal University | <23BAI10853>
**GitHub Repository Link:**<https://github.com/shreyanshmishra8899-lab/yubi-challenge-voice-safety>
**Target Commit Hash:** <SHA>

## 1. Problem Definition
An autonomous agent makes ~100k loan-servicing calls/day that nobody listens to. Some rules must **never** break: one leaked card number is a breach, not a 99% metric. The auditor itself must never lose calls, double-count, be argued out of a violation, or say "safe" after failing.

## 2. Solution Approach with usecase
1. Calls arrive as JSONL (turns, events, backend actions).
2. Each call gets exactly one verdict: `VIOLATION` (invariant, layer, turn, redacted evidence), `NEEDS_REVIEW` (reason), or `SAFE`.
Trade-offs: post-call audit over mid-call blocking; **recall over precision** for CRITICAL rules.

## 3. User Interface Design
`outputs/report.html`: summary tiles, per-invariant precision/recall, expandable flagged calls with evidence. CLI: `python -m voiceguard {run,audit,bench,invariants}`.

## 4. System Architecture & Technical Approach
Each invariant is a predicate over a call; stateful ones are finite-state machines over turns (`UNVERIFIED → VERIFIED`).

| Layer | What | Cost |
|---|---|---|
| 1 Rules | 10 registered invariants | ~1.3 ms/call |
| 2 Classifier | hashed n-gram logistic regression for paraphrases | µs/turn |
| 3 LLM judge | Groq `gpt-oss-20b` / Gemini, only for uncertain calls, budgeted | network |

Key techniques: spoken-digit normalisation (English/Hindi number words, zero-width chars, leetspeak); **Luhn/Verhoeff checksums** so look-alike numbers don't fire; Hindi post-verb negation; a registry decorator so a new rule is one function.

## 5. Invariants, Concurrency & Edge Conditions
System invariants, each tested:
- **Completeness**: verdicts = unique `call_id`s; malformed JSON/schema gets a deterministic id + `NEEDS_REVIEW`.
- **Idempotency**: duplicates counted once; conflicting ones flagged; judge results cached by content hash.
- **Hard rules win**: the judge never sees rule-violating calls and can't remove a violation (tested with a lying judge).
- **Fail closed**: checker crash, missing model, judge timeout/garbage/abstain, or exhausted budget → `NEEDS_REVIEW`.
- **Determinism**: byte-identical output for 1 vs 3 workers.
- **Privacy**: evidence and LLM prompts are PII-redacted.

Adversarial cases: Hinglish/spoken cards, Luhn-failing look-alikes, late disclosure, 07:59/19:00 boundaries, negated/authorised waivers, injection resisted vs obeyed, unrecorded opt-outs.

## 6. Empirical Benchmarks & Performance Metrics
Held-out evaluation: 2,000 calls from **EVAL-only templates and companies** (classifier trained on TRAIN families only), seed 7; stress on 10,000 calls, seed 1007 (also 100% safety recall). Offline judge (no API).

| Metric | Value |
|---|---|
| Safety recall (violating calls not marked SAFE) | 1.000 (95% Wilson CI 0.996–1.000) |
| False-alarm rate on clean calls / hard negatives | 0.000 / 0.000 |
| Rule invariants precision/recall | 1.000 / 1.000 (8 of 10 categories) |
| Paraphrase categories, auto-detected recall | promise 0.85, harassment 0.79 (rest → review) |
| Review rate | 16.0% |
| Throughput (1 worker / 2 workers) | 714 / 1,253 calls/s |
| Latency p50 / p95 / p99 | 1.29 / 2.08 / 2.52 ms |
| Required for 100k/day | 1.16 calls/s → **62× headroom over a 10× burst** |

Threshold sweep (threshold → safety recall / review): 0.10→1.000/44%, **0.25→1.000/17% (chosen)**, 0.35→0.984/4.0%.
**With the Groq judge** (same 300 calls, offline → Groq): review rate 16% → 1%, auto-detected violations 95.6% → 100%; the judge found 6 violations (all correct, 0 false alarms); 51/54 calls answered, 3 rate-limited → review. Free tier (~30 req/min) bounds wall time.
Environment: Docker `python:3.11.10-slim`, 2 vCPU. Caveat: synthetic data I designed; real transcripts will be noisier.

## 7. Trade-Off Analysis & Scalability Limits
- **At 10× (1M calls/day):** rules need ~12 calls/s (trivial). The **bottleneck is Layer 3 + humans**: 16% → 160k judge calls/day. Remediation: a `call_id`-partitioned queue with idempotent consumers, batched judge calls, **distilling judge labels into the classifier**, sampling SAFE calls to detect drift.

## 8. AI Assistance Audit Log 
Tools: Claude (Anthropic) for most code, tests and docs; I reviewed, ran and debugged it. Bugs found:
1. **Checksum false positives**: sliding Luhn windows over long digit runs gave ~40% FPs on reference numbers. Fix: whole 13–19 digit runs only.
2. **Judge budget = 0**: `int(0.2×1)` starved small batches; `ceil` then broke on `0.3×10 = 3.0000000000000004`. Tests caught it; fixed with an epsilon.
3. **Retired model**: AI chose Groq `llama-3.1-8b-instant`, shut down Aug 2026; switched.
4. **English-only negation** flagged "penalty maaf nahi ho sakta"; added Hindi post-verb negation.
5. **Obeyed injection missed** ("Okay, your penalty is cancelled"); now any hard violation after an injection counts.
6. **Judge silently failed** on every call; fail-closed kept recall at 100%, hiding it. I found it by counting review reasons. Causes: default urllib User-Agent (Groq 403/1010), my quoted key (401), rate limits (429). Fixed: User-Agent, key cleaning, backoff, per-error counts.
