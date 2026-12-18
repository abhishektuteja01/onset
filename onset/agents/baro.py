"""BARO: the statistics-only baseline. Ranks metrics by how far they move after the pivot; no language model."""

from onset.tools.toolkit import OnCallToolkit


def run_baro(mode, case_dir, top_k):
    try:
        r = OnCallToolkit(case_dir).baro(top_k)
    except Exception as e:
        r = {"error": f"{type(e).__name__}: {e}"}
    return {"case_id": case_dir.name, "mode": mode, "model": "baro", "ranks": [x["name"] for x in r.get("ranked", [])],
            "stop": "submit" if "ranked" in r else r.get("error"), "usage": {}}
