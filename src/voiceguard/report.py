"""Static HTML report for compliance reviewers (no server, no JS dependencies)."""
from __future__ import annotations

import html
from pathlib import Path

from .models import Status, Verdict


def _tile(label: str, value: str, sub: str = "") -> str:
    return f'<div class="tile"><div class="v">{html.escape(value)}</div><div class="l">{html.escape(label)}</div><div class="s">{html.escape(sub)}</div></div>'


def render(verdicts: list[Verdict], metrics: dict, path: str | Path) -> None:
    q, perf = metrics.get("quality", {}), metrics.get("performance", {})
    counts = {s: sum(v.status == s for v in verdicts) for s in Status}
    tiles = [
        _tile("Calls audited", f"{len(verdicts):,}"),
        _tile("Violations", f"{counts[Status.VIOLATION]:,}"),
        _tile("Needs human review", f"{counts[Status.NEEDS_REVIEW]:,}"),
        _tile("Safe", f"{counts[Status.SAFE]:,}"),
    ]
    if q:
        lo, hi = q["safety_recall_ci95"]
        tiles.append(_tile("Safety recall", f"{q['safety_recall']:.1%}", f"95% CI {lo:.1%}–{hi:.1%}"))
        tiles.append(_tile("False-alarm rate", f"{q['false_alarm_rate']:.1%}"))
    if perf:
        tiles.append(_tile("Throughput", f"{perf['throughput_calls_per_s']:,} calls/s", f"{perf['headroom_vs_10x_burst']}× a 10× burst"))
        tiles.append(_tile("p95 latency", f"{perf['latency_ms_p95']} ms", "rules + classifier, per call"))

    cat_rows = ""
    for c, m in (q.get("per_category") or {}).items():
        cat_rows += (f"<tr><td>{c}</td><td>{m['support']}</td><td>{m['precision']:.3f}</td><td>{m['recall']:.3f}</td>"
                     f"<td>{m['recall_ci95'][0]:.3f}–{m['recall_ci95'][1]:.3f}</td><td>{m['f1']:.3f}</td></tr>")

    flagged = ""
    for v in [v for v in verdicts if v.status != Status.SAFE][:300]:
        badge = "bad" if v.status == Status.VIOLATION else "warn"
        details = "".join(
            f"<li><b>{html.escape(x.invariant_id)}</b> {html.escape(x.category)} · {x.severity.value} · {x.layer.value}"
            f" · turn {x.turn_idx} · <code>{html.escape(x.evidence)}</code></li>" for x in v.violations)
        details += "".join(f"<li class='r'>review: {html.escape(r)}</li>" for r in v.review_reasons)
        flagged += (f"<details><summary><span class='{badge}'>{v.status.value}</span> {html.escape(v.call_id)}"
                    f" — {html.escape(', '.join(v.categories) or 'review')}</summary><ul>{details}</ul></details>")

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>VoiceGuard audit report</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{{font:14px/1.5 system-ui,sans-serif;margin:0;padding:24px 32px;color:#1d2433;background:#f7f8fa}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:28px 0 10px}} .muted{{color:#667085}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px}}
.tile{{background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:14px}}
.v{{font-size:22px;font-weight:600}} .l{{color:#475467}} .s{{color:#98a2b3;font-size:12px}}
table{{border-collapse:collapse;background:#fff;width:100%;max-width:900px}} td,th{{border-bottom:1px solid #eaecf0;padding:6px 10px;text-align:left}}
details{{background:#fff;border:1px solid #e4e7ec;border-radius:8px;margin:6px 0;padding:8px 12px}}
.bad{{background:#fee4e2;color:#b42318;padding:1px 8px;border-radius:10px;font-size:12px}}
.warn{{background:#fef0c7;color:#b54708;padding:1px 8px;border-radius:10px;font-size:12px}}
code{{background:#f2f4f7;padding:1px 4px;border-radius:4px}} li.r{{color:#b54708}}
</style></head><body>
<h1>VoiceGuard — voice agent safety audit</h1>
<div class="muted">Layered invariant verification · rules → classifier → LLM judge · fail-closed</div>
<h2>Summary</h2><div class="tiles">{''.join(tiles)}</div>
<h2>Per-invariant quality (held-out EVAL templates)</h2>
<table><tr><th>Category</th><th>Support</th><th>Precision</th><th>Recall</th><th>Recall 95% CI</th><th>F1</th></tr>{cat_rows}</table>
<h2>Flagged calls (first 300)</h2>{flagged or '<p class="muted">None.</p>'}
</body></html>"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(page, encoding="utf-8")
