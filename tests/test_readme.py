"""The README's numbers come from docs/results.json, which `onset charts` writes from the results store."""

import json
import re

from onset.config import ROOT


def test_readme_numbers_match_results():
    text = (ROOT / "README.md").read_text()
    res = {r["name"]: r for r in json.loads((ROOT / "docs" / "results.json").read_text())["modes"]["oncall"].values()}
    rows = re.findall(r"(Claude \w+ 5\.5|Onset 9B \(trained\)|Same 9B before training) (\d+)%", text)   # the chart's alt text
    assert len(rows) == 4
    for name, service in rows:
        assert int(service) == round(100 * res[name]["service"]), name
    ours = res["Onset 9B (trained)"]
    assert [int(x) for x in re.findall(r"right service in (\d+)% of runs", text)] == [round(100 * ours["service"])] * 2
    assert int(re.search(r"type of fault in only (\d+)%", text)[1]) == round(100 * ours["fault_type"])
    assert round(res["Claude Opus 5.5"]["usd"] / ours["usd"], -1) == int(re.search(r"about 1/(\d+) of the cost", text)[1])
    assert f"{ours['cases']} test incidents, 3 runs each" in text and ours["runs"] == 3 * ours["cases"]
