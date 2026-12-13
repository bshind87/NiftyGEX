"""Exploratory check W (configs/eval_exploratory_v4.yaml): window variants of the final model."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from niftygex_eval.config import load_exploratory_v4_config
from niftygex_eval.exploratory import rescore_on_blocks
from niftygex_eval.harness import build_walks
from niftygex_eval.hpc_jobs import v4_job_list

CYCLES = [date(2020, 1, 2) + timedelta(weeks=i) for i in range(200)]


def variant_walks(cfg: dict, variant: str):
    harness = {**cfg["eval"]["harness"], **cfg["exploratory_v4"]["windows"]["variants"][variant]}
    return build_walks(CYCLES, **harness)


def test_v4_changes_only_window_and_test_block_and_keeps_the_main_config() -> None:
    cfg = load_exploratory_v4_config()
    assert cfg["exploratory_v4"]["label"] == "exploratory"
    assert cfg["exploratory_v4"]["references"]["main_eval_config_hash"].startswith("552a3501001a")
    for overrides in cfg["exploratory_v4"]["windows"]["variants"].values():
        assert set(overrides) <= {"train_window_cycles", "test_cycles"}
    windows = cfg["exploratory_v4"]["windows"]
    assert windows["variants"][windows["reference"]] == {}   # the re-run reference keeps configs/eval.yaml windows
    assert cfg["exploratory_v4"]["compute"]["cluster_backup"]["gpu_type"] == "v100-sxm2"


def test_every_variant_tests_exactly_the_reference_cycles() -> None:
    cfg = load_exploratory_v4_config()
    reference = build_walks(CYCLES, **cfg["eval"]["harness"])
    ref_test = [c for w in reference for c in w.test_cycles]
    for variant in cfg["exploratory_v4"]["windows"]["variants"]:
        walks = variant_walks(cfg, variant)
        assert [c for w in walks for c in w.test_cycles] == ref_test
        for walk in walks:   # training stays strictly before the embargo, which stays before the test block
            assert max(walk.train_cycles) < min(walk.embargo_cycles) < min(walk.test_cycles)


def test_rolling_variants_train_on_at_most_52_cycles_and_expanding_grows() -> None:
    cfg = load_exploratory_v4_config()
    assert {len(w.train_cycles) for w in variant_walks(cfg, "rolling52_test13")} == {52}
    expanding = [len(w.train_cycles) for w in variant_walks(cfg, "expanding_test4")]
    assert expanding == sorted(expanding) and expanding[0] == 52 and expanding[-1] > 52
    assert len(variant_walks(cfg, "rolling52_test4")) > len(variant_walks(cfg, "rolling52_test13"))


def frame(days: int, walk_size: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.normal(size=days)
    return pl.DataFrame({"snapshot_at": [date(2021, 1, 1) + timedelta(days=i) for i in range(days)],
                         "walk_id": [i // walk_size for i in range(days)], "y": y, "prediction": y + rng.normal(scale=0.5, size=days)})


def test_rescoring_on_reference_blocks_relabels_by_day_and_rejects_other_days() -> None:
    reference = frame(40, 10, 1)
    variant = frame(40, 4, 2).with_columns(pl.Series("y", reference["y"]))   # same days, other walks
    relabelled, blocks = rescore_on_blocks(variant, reference)
    assert relabelled["walk_id"].to_list() == reference["walk_id"].to_list()
    assert blocks["walk_id"].to_list() == [0, 1, 2, 3] and blocks["n"].to_list() == [10, 10, 10, 10]
    _, same = rescore_on_blocks(reference, reference)
    assert same["ic"].is_not_nan().all()
    with pytest.raises(ValueError):
        rescore_on_blocks(variant.head(39), reference)


def test_v4_jobs_are_one_short_job_per_variant_and_seed() -> None:
    jobs = v4_job_list([11, 12, 13], ["rolling52_test13", "expanding_test4"])
    assert len({j.name for j in jobs}) == 6 and all(j.kind == "short" and j.wave == "v4_windows" for j in jobs)
    assert all("scripts/run_exploratory_v4.py --variants" in j.command and "--seed" in j.command for j in jobs)
