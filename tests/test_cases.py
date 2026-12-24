"""Shared dev cases: what may be published, and what a download may put on someone's machine."""

import hashlib
import io
import json
import zipfile
from types import SimpleNamespace

import pytest

from onset import cli, config
from onset.env import cases
from onset.env.fake import build_fake
from onset.env.views import view_dir


@pytest.fixture
def shared(tmp_path, cfg):
    """Settings whose dev views hold one real-looking dev case, and the case's id."""
    fake = view_dir(build_fake(cfg, tmp_path / "fake"), "oncall") / "cases" / "fake-1"
    case_id = config.load_split(cfg)["dev"]["re2-ob"][0]
    c = {**cfg, "paths": {**cfg["paths"], "views": tmp_path / "views", "cases": tmp_path / "got"},
         "mcp": {**cfg["mcp"], "cases_url": f"file://{tmp_path}/zips/{{case_id}}.zip"}}
    add(c, case_id, fake)
    return c, case_id, fake


def add(c, case_id, source, **change):
    d = c["paths"]["views"] / "dev" / "oncall-re2-ob" / "cases" / case_id
    d.mkdir(parents=True, exist_ok=True)
    for f in source.iterdir():
        (d / f.name).write_bytes(f.read_bytes())
    (d / "task.json").write_text(json.dumps({**json.loads((source / "task.json").read_text()), "case_id": case_id, **change}))
    return d


def test_case_pack_has_no_answers(tmp_path, shared):
    c, case_id, fake = shared
    test_case = config.load_split(c)["test"]["re2-ob"][0]
    add(c, test_case, fake)   # a test case left in the dev folder
    assert list(cases.pack(c, tmp_path / "zips")) == [case_id]
    names = set(zipfile.ZipFile(tmp_path / "zips" / f"{case_id}.zip").namelist())
    assert names <= cases.DATA | {"task.json", cases.CREDIT} and cases.CREDIT in names

    for change in ({"inject_time": 1}, {"standard_window": {}}, {"root_cause": "x"}, {"mode": "oracle"}):
        add(c, case_id, fake, **change)
        with pytest.raises(SystemExit):
            cases.pack(c, tmp_path / "zips")
    d = add(c, case_id, fake)
    (d / "re2-ob.answers.jsonl").write_text("{}")
    with pytest.raises(SystemExit):
        cases.pack(c, tmp_path / "zips")


def test_download_rejects_a_changed_file(tmp_path, shared):
    c, case_id, _ = shared
    listed = cases.pack(c, tmp_path / "zips")
    path, got = tmp_path / "zips" / f"{case_id}.zip", c["paths"]["cases"]
    good = path.read_bytes()

    path.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(ValueError, match="fingerprint"):
        cases.fetch(c, case_id, listed)
    evil = io.BytesIO()
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../escaped.txt", "x")
    path.write_bytes(evil.getvalue())   # even with a matching fingerprint, nothing lands outside the case folder
    with pytest.raises(ValueError, match="unexpected files"):
        cases.fetch(c, case_id, {case_id: {"sha256": hashlib.sha256(evil.getvalue()).hexdigest(), "bytes": len(evil.getvalue())}})
    assert not (tmp_path / "escaped.txt").exists() and not (got.exists() and list(got.iterdir()))

    path.write_bytes(good)
    assert (cases.fetch(c, case_id, listed) / "metrics.csv").exists()


def test_pack_cases_empty(tmp_path, cfg, monkeypatch):
    # No views here (drive unplugged, fresh clone): the published fingerprints must survive.
    (tmp_path / "cases.json").write_text('{"re2-ob-0001": {"sha256": "x", "bytes": 1}}')
    monkeypatch.setattr(config, "CONFIGS", tmp_path)
    c = {**cfg, "paths": {**cfg["paths"], "views": tmp_path / "none"}}
    with pytest.raises(SystemExit):
        cli.cmd_pack_cases(c, SimpleNamespace(out=tmp_path / "zips"))
    assert "re2-ob-0001" in (tmp_path / "cases.json").read_text()
