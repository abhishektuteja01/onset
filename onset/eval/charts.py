"""README results (step 16): docs/results.json and the three README charts.

`onset charts` runs on the laptop. The cost and training charts are drawn from the results store, and
tests/test_readme.py checks the README's numbers against results.json. The incident chart is an illustration and uses
no case data. Each chart is one light and one dark SVG; GitHub shows the one that fits the reader.
"""

import json
import math
import random

from onset.eval.compare import load, table

NAMES = {"claude-opus-5-6": "Claude Opus 5.6", "claude-sonnet-5-6": "Claude Sonnet 5.6",
         "opus": "Claude Opus 5.5", "haiku": "Claude Haiku 5.5", "sonnet": "Claude Sonnet 5.5",
         "gpt-oss-120b": "gpt-oss-120b", "qwen35-35b-a3b": "Qwen3.5-35B", "qwen35-9b": "Same 9B before training",
         "qwen35-9b-sft": "9B after learning from examples", "qwen35-9b-grpo": "Onset 9B (trained)",
         "baro": "BARO (statistics, no AI model)"}
OURS = "qwen35-9b-grpo"
STAGES = [("qwen35-9b", "Before", "training"), ("qwen35-9b-sft", "Learned from", "examples"), (OURS, "Practiced", "with rewards")]
# main: Onset and its training; fault: the broken service; mute: everything else
THEMES = {"light": dict(bg="#ffffff", ink="#191919", soft="#5f6670", grid="#e6e8eb", mute="#9aa1a9", main="#257de0", fault="#f47230"),
          "dark": dict(bg="#0d1117", ink="#efefef", soft="#9ea5ad", grid="#262c33", mute="#737a82", main="#338ced", fault="#e76624")}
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


def dot(x, y, r, color, bg, hollow=False):
    fill, ring = (bg, color) if hollow else (color, bg)
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{ring}" stroke-width="2"/>'


def path(points, color, width):
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>'


def heading(title, sub, c):
    return [text(20, 32, title, c["ink"], 20, weight=600), text(20, 56, sub, c["soft"], 15)]


def svg(height, title, body, c):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" role="img" '
            f'aria-label="{title}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">'
            f'<rect width="{W}" height="{height}" fill="{c["bg"]}"/>' + "".join(body) + "</svg>\n")


def cost_chart(res, c):
    """Accuracy against cost (log scale), with an arrow from the 9B before training to the 9B after."""
    left, right, top, bottom = 64, 790, 84, 420
    x = lambda usd: left + math.log10(usd) / math.log10(250) * (right - left)
    y = lambda v: bottom - (v - 0.70) / 0.30 * (bottom - top)
    models = res["modes"]["oncall"]
    title = f'Training took a small model from {models["qwen35-9b"]["service"]:.0%} to {models[OURS]["service"]:.0%}'
    at = lambda m: (x(1000 * models[m]["usd"]), y(models[m]["service"]))
    b = heading(title, "Higher finds the right service more often. Further left costs less.", c)
    for v in (0.7, 0.8, 0.9, 1):
        b += [line(left, y(v), right, y(v), c["grid"]), text(left - 10, y(v) + 5, f"{v:.0%}", c["soft"], anchor="end")]
    b += [text(x(usd), bottom + 24, f"${usd}", c["soft"], anchor="middle") for usd in (1, 10, 100)]
    b.append(text((left + right) / 2, bottom + 48, "Cost of 1,000 runs (each step is 10 times more)", c["soft"], anchor="middle"))

    (x0, y0), (x1, y1) = at("qwen35-9b"), at(OURS)
    n = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / n, (y1 - y0) / n
    ex, ey = x1 - 26 * ux, y1 - 26 * uy   # where the arrow's head begins
    b += [line(x0 + 12 * ux, y0 + 12 * uy, ex, ey, c["main"], 3),
          f'<path d="M{x1 - 14 * ux:.1f},{y1 - 14 * uy:.1f} L{ex - 8 * uy:.1f},{ey + 8 * ux:.1f} '
          f'L{ex + 8 * uy:.1f},{ey - 8 * ux:.1f} Z" fill="{c["main"]}"/>']
    for m, anchor, dx, dy in (("claude-opus-5-6", "end", -14, -1), ("claude-sonnet-5-6", "end", -14, -1),
                              ("opus", "end", -14, -1), ("sonnet", "start", 14, -1), ("haiku", "start", 14, 14),
                              ("qwen35-9b", "start", 14, -1)):
        (px, py), r, before = at(m), models[m], m == "qwen35-9b"
        b += [dot(px, py, 7, c["main"] if before else c["mute"], c["bg"], hollow=before),
              text(px + dx, py + dy, r["name"], c["ink"], 15, anchor),
              text(px + dx, py + dy + 18, f'{r["service"]:.0%}, ${1000 * r["usd"]:.0f}', c["soft"], anchor=anchor)]
    r = models[OURS]
    b += [dot(x1, y1, 10, c["main"], c["bg"]), text(x1 - 6, y1 - 40, "Onset 9B", c["ink"], 18, weight=600),
          text(x1 - 6, y1 - 20, f'{r["service"]:.0%}, ${1000 * r["usd"]:.2f}', c["ink"], 15, weight=600)]
    return svg(486, title, b, c)


def incident_chart(c):
    """Why the job is hard: the fault spreads before the alert fires. Drawn by hand, not from any case."""
    left, right, fault, alert, top, step = 170, 790, 330, 610, 112, 58
    rows = [("cart", fault, 34), ("checkout", 400, 26), ("website", 480, 29), ("payments", None, 0)]   # name, slows at, by
    bottom, rng, title = top + step * len(rows) + 8, random.Random(3), "One service breaks, and the others follow"
    b = heading(title, "Response time of four services in one outage. Illustration, not measured data.", c)
    b += [line(fault, top, fault, bottom, c["fault"], 1.5, "6 4"), line(alert, top, alert, bottom, c["main"], 2)]
    for px, name, note in ((fault, "Fault starts", "the benchmark gives this away"), (alert, "Alert fires", "Onset only gets this")):
        b += [text(px, top - 24, name, c["ink"], 15, "middle", 600), text(px, top - 6, note, c["soft"], anchor="middle")]
    for i, (name, start, rise) in enumerate(rows):
        base, points = top + i * step + 54, []
        for px in range(left, right + 1, 5):
            up = 0 if start is None else 1 / (1 + math.exp(-(px - start - 14) / 6))
            points.append((px, base - up * rise - rng.uniform(-2, 2) * (1 + up)))
        cause = start == fault
        b += [text(20, base + 2, name, c["ink"], 15, weight=600 if cause else 400),
              path(points, c["fault"] if cause else c["mute"], 2.5 if cause else 2)]
        if cause:
            b.append(text(20, base + 20, "the cause", c["soft"]))
    b.append(text(left, bottom + 24, "Time", c["soft"]))
    return svg(bottom + 40, title, b, c)


def training_chart(res, c):
    """The 9B after each training stage, for a normal and a late alert, with Opus 5.5 beside it (5.6 has no late-alert runs)."""
    top, bottom, xs, opus_x = 96, 330, (110, 310, 510), 700
    y = lambda v: bottom - (v - 0.5) / 0.5 * (bottom - top)
    title = "Training helped most when the alert came late"
    b = heading(title, "How often the same 9B model named the right service, after each stage.", c)
    for v in (0.5, 0.75, 1):
        b += [line(64, y(v), 790, y(v), c["grid"]), text(54, y(v) + 5, f"{v:.0%}", c["soft"], anchor="end")]
    for px, (_, first, second) in zip(xs, STAGES):
        b += [text(px, bottom + 26, first, c["ink"], 15, "middle"), text(px, bottom + 45, second, c["ink"], 15, "middle")]
    b += [text(opus_x, bottom + 26, "Claude Opus 5.5", c["ink"], 15, "middle"),
          text(opus_x, bottom + 45, "for comparison", c["soft"], 15, "middle")]
    for mode, color, name, label_dy, name_dx, name_dy in (
            ("oncall", c["mute"], "Normal alert", -15, -18, -38),
            ("widedelay", c["main"], "Late alert, 1 to 8 minutes after the fault", 27, 40, 27)):
        r = res["modes"][mode]
        points = [(px, r[m]["service"]) for px, (m, _, _) in zip(xs, STAGES)]
        b.append(path([(px, y(v)) for px, v in points], color, 3))
        for px, v in points + [(opus_x, r["opus"]["service"])]:
            b += [dot(px, y(v), 7, color, c["bg"], hollow=px == opus_x),
                  text(px, y(v) + label_dy, f"{v:.0%}", c["ink"], 16, "middle", 600)]
        b.append(text(xs[0] + name_dx, y(points[0][1]) + name_dy, name, c["ink"], 15))
    return svg(392, title, b, c)


def write(cfg, docs):
    docs.mkdir(exist_ok=True)
    res = results(cfg)
    (docs / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    for theme, c in THEMES.items():
        (docs / f"cost-{theme}.svg").write_text(cost_chart(res, c))
        (docs / f"incident-{theme}.svg").write_text(incident_chart(c))
        (docs / f"training-{theme}.svg").write_text(training_chart(res, c))
    return res
