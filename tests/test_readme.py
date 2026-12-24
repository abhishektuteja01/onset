"""The README's numbers come from docs/results.json, which `onset charts` writes from the results store."""

import json
import re

from onset.config import ROOT


def test_readme_numbers_match_results():
    text = (ROOT / "README.md").read_text()
    res = {r["name"]: r for r in json.loads((ROOT / "docs" / "results.json").read_text())["modes"]["oncall"].values()}
    rows = re.findall(r"^\| (.+?) \| (\d+)% \| \$([\d.]+) \|$", text.replace("**", ""), re.M)
    assert len(rows) == 4
    for name, service, usd in rows:
        assert int(service) == round(100 * res[name]["service"]), name
        assert float(usd) == round(res[name]["usd"], len(usd.split(".")[1])), name
    ours = res["Onset 9B (trained)"]
    assert [int(x) for x in re.findall(r"right service in (\d+)% of runs", text)] == [round(100 * ours["service"])] * 2
    assert f"{ours['cases']} test incidents, 3 runs each" in text and ours["runs"] == 3 * ours["cases"]
