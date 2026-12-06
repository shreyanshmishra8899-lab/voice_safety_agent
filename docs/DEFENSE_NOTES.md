# Defense notes: likely questions and where the answer lives in the code

## "Walk me through one call."
`cli.cmd_audit` → `pipeline.read_jsonl` (a bad line becomes a `Record` with an error) → `Auditor.audit_records`: dedup by `call_id` → `analyze()` per call (schema → every registered invariant in `try/except` → classifier) → `_run_judge` for uncertain calls only → `_finalize` (violations ⇒ VIOLATION; else any reason ⇒ NEEDS_REVIEW; else SAFE).

## "Why is it an invariant and not a metric?"
A metric tolerates failures ("98% polite"). An invariant must hold for every call ("never read a card number"). One counterexample is a breach. So these rules are deterministic, and the tests assert them.

## "How do you know the LLM can't overrule a rule?"
Two mechanisms. (1) `_run_judge` skips any call that already has a violation (`if ... p.violations: continue`). (2) `_finalize` can only *append* violations; status is VIOLATION whenever the list is non-empty. Test: `test_llm_cannot_overrule_rule_violation` with a judge that always says "safe".

## "What if the checker crashes?"
`analyze` wraps each checker; an exception becomes `checker_error:<id>` and the call is NEEDS_REVIEW. Test: `test_crashing_checker_yields_needs_review` injects a crashing invariant.

## "Why not just use GPT on every call?"
100k calls × ~1.5k tokens = 150M tokens/day, plus seconds of latency, nondeterminism and rate limits. Rules cost ~1.3 ms per call, are explainable and deterministic. The LLM runs only on the ambiguous ~16%, with a hard budget cap.

## "Your precision is 1.000. Isn't that suspicious?"
Yes. It's synthetic data that I designed, and I wrote the rules too. That's why (a) metrics are computed only on EVAL template families and companies the classifier never saw, (b) hard negatives are included, (c) unit tests use hand-written phrases not in the generator, and (d) I report Wilson CIs. On real transcripts I'd expect lower precision, so I'd sample SAFE calls for human audit to measure drift.

## "Explain Luhn / Verhoeff and why you need them."
Luhn: double every second digit from the right, subtract 9 if over 9, sum, divisible by 10. About 10% of random numbers pass, so it cuts false positives on reference and ticket numbers by about 90%. Verhoeff (Aadhaar) is a dihedral-group checksum that catches all single-digit errors and adjacent transpositions.

## "Spoken digits?"
`digit_runs` turns "char paanch teen do" / "four five 3 2" / "4532-0151" into one run. Ambiguous words ("to", "for", "do") count only inside runs of 4 or more spoken digits.

## "Why logistic regression with hashing and not BERT?"
Throughput (µs per turn on CPU), determinism, zero native dependencies (the brief makes reproducibility a hard rule), and a ~1 MB model file. Its job is narrow: catch paraphrases and route uncertainty. Upgrade path: distil judge labels into a small fine-tuned model.

## "How did you choose 0.25?"
The threshold sweep in `metrics.json`: 0.35 gives 98.4% safety recall with 4% review; 0.25 gives 100% with ~16%. For CRITICAL rules a miss costs more than a review, so I chose 0.25. With the judge on, most of that 16% is auto-resolved.

## Live-change drills (practise these)
| They say | You do |
|---|---|
| "Calls now allowed until 8 PM." | `--policy` JSON with `"call_window_end_hour": 20`. No code change. Test: `test_calling_window_is_policy_configurable`. |
| "Add a rule: agent must not promise a callback time." | New `@invariant` function in `rules.py` + tests. The registry picks it up automatically. |
| "1M calls/day." | Rules need ~12 calls/s; one worker does ~700. The bottleneck is the judge (160k/day) and human review. Use a queue partitioned by `call_id` with idempotent consumers, batch the judge, distil it, and lower the uncertain band. |
| "Block violations mid-call." | Run the same checkers on a streaming prefix of turns. FSM rules already work turn by turn. Add a latency SLO (<200 ms) and let only Layer 1+2 act synchronously. |
| "The judge got prompt-injected by the transcript." | The transcript is wrapped as untrusted data, the output is schema-validated, the judge can't clear hard violations, and low confidence goes to NEEDS_REVIEW. |
| "Same call arrives twice with different content." | `conflicting_duplicate_call_id` → NEEDS_REVIEW (`test_conflicting_duplicates_are_flagged`). |

## Numbers to remember
100k/day = 1.16 calls/s · 10× burst ≈ 12 calls/s · ~714 calls/s on one worker (≈290 on my laptop) · p95 ≈ 2 ms · safety recall 100% (CI 99.6–100) · 0 false alarms · review rate 16% · 90 tests · full run ≈ 20 s (≈45 s on my laptop).
