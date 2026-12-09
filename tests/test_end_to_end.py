"""Smoke test of the whole pipeline on a tiny configuration."""
import json

import pandas as pd

from adalloc.cli import cmd_run


def test_full_pipeline_smoke(cfg, tmp_path):
    out = tmp_path / "out"
    cmd_run(cfg, tmp_path / "data", out, regenerate=True, write_docs=False)
    for f in ("tuning.json", "ope_estimates.csv", "ope_differences.csv", "policy_comparison.csv", "seed_level.csv",
              "budget_effect.csv", "sweep_grid.csv", "sweep_budget.csv", "failure_learning_curve.csv",
              "action_mix.csv", "summary.json", "metadata.json", "policy_comparison.png", "assumption_sweeps.png"):
        assert (out / f).exists(), f
    tab = pd.read_csv(out / "policy_comparison.csv")
    assert {"organic_only", "heuristic", "learned_ridge", "learned_gbm", "max_clicks"} <= set(tab["policy"])
    org = tab.set_index("policy").loc["organic_only"]
    assert org["share_organic"] == 1.0 and org["ad_receipts_eur_per_1k"] == 0.0
    ope = pd.read_csv(out / "ope_estimates.csv")
    assert (ope["min_propensity_matched"].dropna() > 0).all()
    assert json.loads((out / "tuning.json").read_text())["splits"]["test"][0] == cfg["data"]["train_days"] + cfg["data"]["val_days"]


def test_docs_are_generated_from_saved_results(cfg, tmp_path, monkeypatch):
    from adalloc import report
    out = tmp_path / "out"
    cmd_run(cfg, tmp_path / "data", out, regenerate=True, write_docs=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "README.md").write_text("# t\n\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\n\ntail\n")
    report.build(cfg, out, write_docs=True)
    readme = (tmp_path / "README.md").read_text()
    assert "old" not in readme and "Result at a glance" in readme and readme.rstrip().endswith("tail")
    assert "| Policy |" in readme and "Reproduce exactly" in readme
    memo = (tmp_path / "docs" / "decision_memo.md").read_text()
    assert "Decision memo" in memo and "Recommendation" in memo
