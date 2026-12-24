"""README results (step 16): docs/results.json and the two charts, all from the results store.

`onset charts` runs on the laptop. The charts are drawn from results.json, and tests/test_readme.py checks the
README's numbers against it. The README shows the cost chart; the training chart is for the write-up. Each chart is one light and one dark SVG; GitHub shows the one that fits the reader.
"""

import json
import math

from onset.eval.compare import load, table

NAMES = {"opus": "Claude Opus 5.5", "haiku": "Claude Haiku 5.5", "sonnet": "Claude Sonnet 5.5",
         "gpt-oss-120b": "gpt-oss-120b", "qwen35-35b-a3b": "Qwen3.5-35B", "qwen35-9b": "Same 9B before training",
         "qwen35-9b-sft": "9B after learning from examples", "qwen35-9b-grpo": "Onset 9B (trained)",
         "baro": "BARO (statistics, no AI model)"}
OURS = "qwen35-9b-grpo"
STAGES = [("qwen35-9b", "Before training"), ("qwen35-9b-sft", "+ learning from examples"), (OURS, "+ reinforcement learning")]
THEMES = {"light": dict(bg="#ffffff", ink="#191919", soft="#666666", grid="#e6e6e6", mute="#a3a3a3", main="#257de0"),
          "dark": dict(bg="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#2b3036", mute="#737a82", main="#338ced")}
W = 820


def results(cfg):
    """{mode: {model: numbers}} for the test split. usd: Claude's API price, or GPU time at the first [compare] price."""
    price, out = cfg["compare"]["gpu_usd_per_hour"][0], {}
    for mode in ("oncall", "widedelay"):
        t = table(cfg, load(cfg, "test", mode, list(NAMES)))
        for model, r in t.iterrows():
            gpu = r.get(f"usd@{price}")
            out.setdefault(mode, {})[model] = {
                "name": NAMES[model], "cases": int(r["n"]), "runs": int(r["runs"]), "service": round(r["ac1"], 4),
                "low": round(r["lo"], 4), "high": round(r["hi"], 4), "fault_type": round(r["ind1"], 4),
                "backed": round(r["backed"], 4), "tool_calls": float(r["calls_med"]),
                "usd": round(float(r["usd"] if gpu is None or math.isnan(gpu) else gpu), 5)}
    return {"gpu_usd_per_hour": price, "modes": out}


def text(x, y, s, fill, size=14, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def line(x1, y1, x2, y2, color, width=1, dash=""):
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"'
            + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")


def svg(height, title, body, c):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" role="img" '
            f'aria-label="{title}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">'
            f'<rect width="{W}" height="{height}" fill="{c["bg"]}"/>' + "".join(body) + "</svg>\n")


def cost_chart(res, c):
    """Four models, one row each: how often they are right, and what 1,000 runs cost. Our model in color."""
    rows, acc_x, cost_x, wide, top, step, bar = ["opus", "haiku", OURS, "qwen35-9b"], 250, 550, 190, 84, 46, 20
    models = [res["modes"]["oncall"][m] for m in rows]
    most = max(r["usd"] for r in models)
    b = [text(acc_x, 40, "Found the right service", c["ink"], 15, weight=600),
         text(cost_x, 40, "Cost of 1,000 runs", c["ink"], 15, weight=600)]
    for i, (m, r) in enumerate(zip(rows, models)):
        y, ours, usd = top + i * step, m == OURS, 1000 * r["usd"]
        color, weight = (c["main"], 600) if ours else (c["mute"], 400)
        b.append(text(20, y + 5, r["name"], c["ink"], 15, weight=weight))
        for x, share, label in ((acc_x, r["service"], f'{r["service"]:.0%}'),
                                (cost_x, r["usd"] / most, f"${usd:.2f}" if usd < 5 else f"${usd:.0f}")):
            w = max(share * wide, 3)
            k = min(4, w / 2)   # rounded at the data end only
            b += [f'<path d="M{x},{y - bar / 2} H{x + w - k:.1f} q{k:.1f},0 {k:.1f},{k:.1f} V{y + bar / 2 - k:.1f} '
                  f'q0,{k:.1f} -{k:.1f},{k:.1f} H{x} Z" fill="{color}"/>',
                  text(x + w + 8, y + 5, label, c["ink"], 15, weight=weight)]
    return svg(top + step * len(rows) - 6, "How often each model is right, and what 1,000 runs cost", b, c)


def training_chart(res, c):
    """Three training stages, for a normal and a late alert, with Opus as a reference line."""
    top, bottom, h, bar = 128, 340, 400, 24
    y = lambda v: bottom - v * (bottom - top)
    title = "Training helped most when the alert came late"
    b = [text(20, 32, title, c["ink"], 19, weight=600),
         text(20, 55, "Right service named, out of all test runs, for the same 9B model at each stage.", c["soft"])]
    for i, (mode, name) in enumerate((("oncall", "Normal alert"), ("widedelay", "Late alert (1 to 8 minutes after the fault)"))):
        x0 = 20 + i * 400
        x1 = x0 + 380
        b += [text(x0, 92, name, c["ink"], 15, weight=600), line(x0, bottom, x1, bottom, c["mute"])]
        opus = res["modes"][mode]["opus"]["service"]
        b += [line(x0, y(opus), x1, y(opus), c["soft"], 1.5, "6 4"),
              text(x1, y(opus) - 7, f"Claude Opus {opus:.0%}", c["soft"], 13, "end")]
        for j, (m, stage) in enumerate(STAGES):
            v, cx = res["modes"][mode][m]["service"], x0 + 60 + j * 125
            l, r, t = cx - bar / 2, cx + bar / 2, y(v)
            b += [f'<path d="M{l},{bottom} V{t + 4:.1f} Q{l},{t:.1f} {l + 4},{t:.1f} H{r - 4} Q{r},{t:.1f} {r},{t + 4:.1f} V{bottom} Z" '
                  f'fill="{c["main"] if m == OURS else c["mute"]}"/>',
                  text(r + 7, t + 16, f"{v:.0%}", c["ink"], 16, weight=600)]
            first, _, rest = stage.partition(" from ") if " from " in stage else stage.rpartition(" ")
            b += [text(cx, bottom + 22, first, c["soft"], 13, "middle"),
                  text(cx, bottom + 39, f"from {rest}" if " from " in stage else rest, c["soft"], 13, "middle")]
    return svg(h, title, b, c)


def write(cfg, docs):
    docs.mkdir(exist_ok=True)
    res = results(cfg)
    (docs / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    for theme, c in THEMES.items():
        (docs / f"cost-{theme}.svg").write_text(cost_chart(res, c))
        (docs / f"training-{theme}.svg").write_text(training_chart(res, c))
    return res
