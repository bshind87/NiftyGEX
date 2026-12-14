"""Exploratory check W: the final model under shorter or rolling training windows (configs/eval_exploratory_v4.yaml).

  --variants rolling52_test13 expanding_test4 rolling52_test4   model runs (resume per walk)
  --variants tests     block-matched comparison with the reference -> outputs/results/exploratory_v4_<device>.json
  --seed 11            cluster job: one training seed; scripts/merge_seeds.py averages the seeds and lists them
  --walks 2            development run on the first N walks (tag dev, never listed for the tests)

Each variant changes only the walk-forward windows of the E1 final model (attention + GRU that sees HAR's forecast
and outputs HAR + correction); every run is written to the results store (stage exploratory_v4).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from niftygex_eval.compute import spec_extras, summary_extras, with_seed
from niftygex_eval.config import eval_hash, load_exploratory_v4_config
from niftygex_eval.exploratory import family, rescore_on_blocks
from niftygex_eval.forecast.baselines import make_baseline
from niftygex_eval.forecast.compare import diebold_mariano, paired
from niftygex_eval.forecast.metrics import regression_metrics
from niftygex_eval.forecast.residual import HAR_FORECAST, ResidualForecaster
from niftygex_eval.forecast.runner import run_walks
from niftygex_eval.forecast.table import forecast_table
from niftygex_eval.harness import build_walks
from niftygex_eval.results import ResultsStore

INDEX = "exploratory_v4_runs.json"   # keys "<variant>|<device>": devices are never mixed


def variant_harness(cfg: dict, variant: str) -> dict:
    """configs/eval.yaml harness with the variant's overrides (window length and test-block length only)."""
    overrides = cfg["exploratory_v4"]["windows"]["variants"][variant]
    if set(overrides) - {"train_window_cycles", "test_cycles"}:
        raise ValueError(f"{variant}: only train_window_cycles and test_cycles may change")
    return {**cfg["eval"]["harness"], **overrides}


def final_model(cfg: dict, summary_columns: list[str], inputs, device: str, neural: dict):
    from niftygex_eval.nn.extra_models import build_extra_model
    from niftygex_eval.nn.trainer import NeuralForecaster

    har = lambda: make_baseline("har", cfg["eval"]["forecast"], summary_columns)
    factory = lambda name, n_tokens, n_state, config: build_extra_model(name, n_tokens, n_state, config)
    model = NeuralForecaster("hybrid_attention_gru", inputs, neural, device=device, factory=factory, frame_state=[HAR_FORECAST])
    return ResidualForecaster("hybrid_attention_gru", model, har)


def run_variant(variant: str, cfg: dict, seed: int | None, walks_limit: int | None) -> None:
    from niftygex_eval.nn.dataset import build_inputs
    from niftygex_eval.nn.trainer import resolve_device

    evaluation, forecast, v4 = cfg["eval"], cfg["eval"]["forecast"], cfg["exploratory_v4"]
    neural = with_seed(evaluation["neural"], seed)
    harness = variant_harness(cfg, variant)
    table, outcome, summary_columns, hashes = forecast_table(cfg)
    walks = build_walks(table["cycle"].unique().to_list(), **harness)
    if walks_limit:
        walks = walks[:walks_limit]
    inputs = build_inputs(table, Path(cfg["data_config"]["paths"]["features_root"]) / "tokens", neural)
    device = resolve_device(v4["compute"]["device"])
    spec = {"stage": "exploratory_v4", "label": "exploratory", "model": v4["windows"]["model"], "part": variant, "device": device,
            "data_config_hash": hashes["features"], "eval_config_hash": eval_hash(evaluation),
            "exploratory_config_hash": cfg["exploratory_hash"], "exploratory_v4_hash": cfg["exploratory_v4_hash"],
            "target": forecast["target"], "outcome": outcome, "harness": harness, "training": neural["training"],
            "model_config": neural["model"], **({"tag": "dev", "walks_limit": walks_limit} if walks_limit else {}), **spec_extras()}
    store, tuning = ResultsStore(cfg["results_root"]), forecast["tuning"]
    predictions, per_walk = run_walks(
        table, walks, lambda: final_model(cfg, summary_columns, inputs, device, neural), outcome,
        inner_validation_cycles=int(tuning["inner_validation_cycles"]), inner_embargo_cycles=int(tuning["inner_embargo_cycles"]),
        keep=[forecast["regime_column"]], checkpoint=store.checkpoint_dir(spec))
    seconds = float(per_walk["seconds"].sum())
    pooled = regression_metrics(predictions["y"].to_numpy(), predictions["prediction"].to_numpy())
    run = store.write_run(spec, {"predictions": predictions, "walk_metrics": per_walk},
                          {"pooled": pooled, "seconds": seconds, **summary_extras(per_walk)}).name
    store.clear_checkpoint(spec)
    if seed is None and not walks_limit:   # per-seed cluster runs are listed by scripts/merge_seeds.py
        index = Path(cfg["results_root"]) / INDEX
        runs = json.loads(index.read_text()) if index.exists() else {}
        index.write_text(json.dumps({**runs, f"{variant}|{device}": run}, indent=2) + "\n")
    print(f"{variant}: walks {per_walk.height}, mean IC {per_walk['ic'].mean():.3f}, {seconds / 60:.1f} min on {device}", flush=True)


def load_predictions(root: Path, run_id: str) -> pl.DataFrame:
    return pl.read_parquet(root / "runs" / run_id / "predictions.parquet")


def run_tests(cfg: dict, device: str) -> None:
    v4, root = cfg["exploratory_v4"], Path(cfg["results_root"])
    runs = json.loads((root / INDEX).read_text()) if (root / INDEX).exists() else {}
    runs = {key.split("|")[0]: run for key, run in runs.items() if key.endswith(f"|{device}")}
    if device == "cuda":   # cluster runs: the E1 final model (V100) is the reference
        ref_index = json.loads((root / v4["references"]["final_model"]["index"]).read_text())
        reference_id = ref_index[v4["references"]["final_model"]["part"]]
    elif v4["windows"]["reference"] in runs:
        reference_id = runs[v4["windows"]["reference"]]
    else:
        raise SystemExit(f"no reference run on {device} yet")
    reference = load_predictions(root, reference_id)
    _, ref_blocks = rescore_on_blocks(reference, reference)
    lags = int(cfg["eval"]["forecast"].get("dm_max_lags", 5))
    results, tests = {}, []
    for variant in [v for v in v4["windows"]["variants"] if v != v4["windows"]["reference"]]:
        if variant not in runs:
            # A registered variant without a finished run stays in the Holm family as "no result" (p = 1), so the
            # adjustment never gets easier because a run was not completed.
            results[variant] = {"status": "not completed"}
            tests.append({"test": f"{variant}_vs_final", "p": 1.0, "mean_diff": None, "status": "not completed"})
            continue
        relabelled, blocks = rescore_on_blocks(load_predictions(root, runs[variant]), reference)
        ic_test = paired(blocks, ref_blocks, "ic", higher_is_better=True)
        results[variant] = {
            "run_id": runs[variant], "harness": variant_harness(cfg, variant),
            "pooled": regression_metrics(relabelled["y"].to_numpy(), relabelled["prediction"].to_numpy()),
            "ic": ic_test, "rmse": paired(blocks, ref_blocks, "rmse", higher_is_better=False),
            "qlike": paired(blocks, ref_blocks, "qlike", higher_is_better=False),
            "dm_squared": diebold_mariano(relabelled, reference, "squared", lags),
            "dm_qlike": diebold_mariano(relabelled, reference, "qlike", lags)}
        if ic_test.get("p_two_sided") is not None:
            tests.append({"test": f"{variant}_vs_final", "p": ic_test["p_two_sided"], "mean_diff": ic_test["mean_diff"]})
    out = {"label": "exploratory", "exploratory_v4_hash": cfg["exploratory_v4_hash"], "device": device, "reference_run": reference_id,
           "reference": {"pooled": regression_metrics(reference["y"].to_numpy(), reference["prediction"].to_numpy()),
                         "mean_block_ic": float(ref_blocks["ic"].mean()), "blocks": ref_blocks.height},
           "variants": results,
           "family": family(v4["windows"]["comparison"]["family"], v4["windows"]["question"], tests, float(v4["alpha"])) if tests else None}
    (root / f"exploratory_v4_{device}.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    for variant, r in results.items():
        if "ic" in r:
            print(f"{variant}: IC {r['ic']['mean_a']:.3f} vs final {r['ic']['mean_b']:.3f} (diff {r['ic']['mean_diff']:+.3f}, "
                  f"p {r['ic']['p_two_sided']:.3f}, blocks won {r['ic']['a_wins']}/{r['ic']['walks']})")
        else:
            print(f"{variant}: {r['status']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cfg = load_exploratory_v4_config()
    parser.add_argument("--variants", nargs="+", required=True, choices=[*cfg["exploratory_v4"]["windows"]["variants"], "tests"])
    parser.add_argument("--seed", type=int, help="train this seed only (one cluster job per seed)")
    parser.add_argument("--walks", type=int, help="development run on the first N walks (tag dev)")
    parser.add_argument("--device", default=cfg["exploratory_v4"]["compute"]["device"], help="tests: which device's runs to compare")
    args = parser.parse_args()
    for variant in args.variants:
        if variant == "tests":
            run_tests(cfg, args.device)
        else:
            run_variant(variant, cfg, args.seed, args.walks)


if __name__ == "__main__":
    main()
