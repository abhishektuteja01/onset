"""BARO: the statistics-only baseline. Ranks metrics by how far they move after the pivot; no language model."""

from onset.tools.toolkit import OnCallToolkit


def run_baro(mode, case_dir, top_k):
    tk = OnCallToolkit(case_dir)
    r = tk.call("rank_anomalies", {"modality": "metrics", "top_k": top_k})
    return {"case_id": case_dir.name, "mode": mode, "model": "baro", "ranks": [x["name"] for x in r.get("ranked", [])],
            "stop": "submit" if "ranked" in r else r.get("error"), "usage": {}}
