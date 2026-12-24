"""README results (step 16): docs/results.json and the two charts, all from the results store.

`onset charts` runs on the laptop. The charts are drawn from results.json, and tests/test_readme.py checks the
README's table against it. Each chart is one light and one dark SVG; GitHub shows the one that fits the reader.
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
    """Accuracy against cost per run (log scale), our model in color, 95% ranges as whiskers."""
    left, right, top, bottom, h = 64, W - 40, 88, 400, 456
    x = lambda usd: left + (math.log10(usd) + 3) / 2.5 * (right - left)   # $0.001 to $0.32
    y = lambda acc: bottom - (acc - 0.6) / 0.4 * (bottom - top)
    # label offsets from the dot: (dx, dy, anchor); the three untrained open models sit close together
    place = {"opus": (-14, 5, "end"), "haiku": (14, 5, "start"), "sonnet": (14, 5, "start"), OURS: (14, 5, "start"),
             "gpt-oss-120b": (-14, 5, "end"), "qwen35-9b": (14, -2, "start"), "qwen35-35b-a3b": (0, 70, "middle")}
    title = "The trained 9B scores close to Claude at a fraction of the cost"
    b = [text(20, 32, title, c["ink"], 19, weight=600),
         text(20, 55, "Right service named, out of all test runs. Thin lines show the 95% range. Up and to the left is better.", c["soft"])]
    for v in (0.6, 0.7, 0.8, 0.9, 1.0):
        b += [line(left, y(v), right, y(v), c["grid"]), text(left - 10, y(v) + 5, f"{v:.0%}", c["soft"], 13, "end")]
    for usd in (0.001, 0.01, 0.1):
        b.append(text(x(usd), bottom + 22, f"${usd}", c["soft"], 13, "middle"))
    b.append(text((left + right) / 2, bottom + 44, "Cost per run (each step is 10 times more)", c["soft"], 13, "middle"))
    for m, (dx, dy, anchor) in place.items():
        r, ours = res["modes"]["oncall"][m], m == OURS
        px, py, color = x(r["usd"]), y(r["service"]), c["main"] if ours else c["mute"]
        b += [line(px, y(r["low"]), px, y(r["high"]), color, 1.5),
              f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{8 if ours else 6}" fill="{color}" stroke="{c["bg"]}" stroke-width="2"/>',
              text(px + dx, py + dy, f'{r["name"]} {r["service"]:.0%}', c["ink"] if ours else c["soft"], 14, anchor,
                   600 if ours else 400)]
    return svg(h, title, b, c)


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
