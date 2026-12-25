import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

from kirana.llm import Usage

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = load_module("common")
extraction = load_module("run_extraction")
recon = load_module("run_recon")
routing = load_module("run_routing")
e2e = load_module("run_e2e")
table = load_module("make_table")


def save_run(directory: Path, name: str, kind: str, modified: int) -> Path:
    metrics = {
        "extraction": extraction._metrics([]),
        "reconciliation": recon.reconciliation_metrics([]),
        "routing": routing.routing_metrics([]),
        "e2e": e2e.e2e_metrics([]),
    }[kind].model_dump(mode="json")
    metrics["n"] = 1
    configuration = {"llm_model": "groq/test-main", "router_model": "groq/test-router"}
    if kind != "extraction":
        configuration["evaluation"] = kind
    fingerprint = common.RunFingerprint(
        digest="test",
        configuration=configuration,
        source_hash="test",
        prompts_hash="test",
        dataset_hash="test",
        evaluator_hash="test",
    )
    store = common.ResultStore(name, fingerprint=fingerprint, total_items=1, results_dir=directory)
    store.record(
        common.ItemResult(
            id="unit",
            latency_ms=1,
            throttle_seconds=0,
            usage=Usage(prompt_tokens=1, completion_tokens=1, model="groq/test-main"),
            error=None,
            retries_used=0,
        ),
        metrics=metrics,
    )
    os.utime(store.path, (modified, modified))
    return store.path


def test_table_uses_latest_complete_non_smoke_run_per_type(tmp_path: Path) -> None:
    save_run(tmp_path, "routing_old", "routing", 100)
    save_run(tmp_path, "routing_new", "routing", 200)
    save_run(tmp_path, "routing_SMOKE", "routing", 500)
    incomplete = save_run(tmp_path, "routing_partial", "routing", 600)
    saved = json.loads(incomplete.read_text())
    saved["summary"]["complete"] = False
    incomplete.write_text(json.dumps(saved), encoding="utf-8", newline="\n")
    for kind in ("extraction", "reconciliation", "e2e"):
        save_run(tmp_path, f"{kind}_unit", kind, 150)
    output = table.build_table(tmp_path)
    text = output.read_text(encoding="utf-8")
    assert "routing_new" in text and "routing_old" not in text
    assert "SMOKE" not in text and "routing_partial" not in text
    assert "extraction_unit" in text and "reconciliation_unit" in text and "e2e_unit" in text
    assert "groq/test-router" in text and "groq/test-main" in text
    assert "1970-01-01" in text and "unapproved_writes" in text
    assert "| n |" in text and b"\r" not in output.read_bytes()


def test_invalid_or_inconsistent_results_are_not_published(tmp_path: Path) -> None:
    (tmp_path / "broken.json").write_text("broken", encoding="utf-8", newline="\n")
    path = save_run(tmp_path, "e2e_inconsistent", "e2e", 100)
    saved = json.loads(path.read_text())
    saved["metrics"]["n"] = 2
    path.write_text(json.dumps(saved), encoding="utf-8", newline="\n")
    text = table.build_table(tmp_path).read_text(encoding="utf-8")
    assert "e2e_inconsistent" not in text and "No complete" in text


def test_empty_results_do_not_invent_metrics(tmp_path: Path) -> None:
    output = table.build_table(tmp_path / "results")
    text = output.read_text(encoding="utf-8")
    assert "No complete" in text
    assert "groq/" not in text
