"""Where the trained adapter comes from, for the cluster job and for someone following the README."""

import shlex
from types import SimpleNamespace

from onset.cli import cmd_serve_env
from onset.config import ROOT


def served(cfg, model, capsys):
    cmd_serve_env(cfg, SimpleNamespace(model=model))
    return dict(x.split("=", 1) for x in shlex.split(capsys.readouterr().out))


def test_lora_source(cfg, capsys):
    # The published model comes from Hugging Face, the SFT-only one from the cluster's own ckpt/ folder: run_local.sbatch
    # tells them apart by that prefix. The README's serve command must match, or people run a different setup from the scored one.
    ours, sft = served(cfg, "qwen35-9b-grpo", capsys), served(cfg, "qwen35-9b-sft", capsys)
    assert not ours["LORA_PATH"].startswith("ckpt/") and sft["LORA_PATH"].startswith("ckpt/")
    readme = " ".join((ROOT / "README.md").read_text().replace("\\\n", " ").split())
    for part in (f"vllm serve {ours['MODEL']} ", f"--lora-modules {ours['LORA_NAME']}={ours['LORA_PATH']} ", ours["SERVE_ARGS"],
                 f"--max-lora-rank {ours['LORA_RANK']} ", f"--max-model-len {ours['MAX_LEN']} ",
                 f"--tool-call-parser {ours['PARSER']} ", f"--reasoning-parser {ours['REASONING_PARSER']} "):
        assert part in readme, part
    assert f"--torch-backend={ours['TORCH_BACKEND']} {ours['VLLM_SPEC']} " in readme
