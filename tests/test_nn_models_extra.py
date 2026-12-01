"""Extra checks for the neural models in src/niftygex_eval/nn/models.py, beyond the acceptance tests."""
import pytest

torch = pytest.importorskip("torch")
models = pytest.importorskip("niftygex_eval.nn.models")

NAMES = ["deepsets", "attention", "attention_gru"]
CONFIG = {"d_model": 64, "heads": 4, "layers": 2, "ff_dim": 128, "dropout": 0.1, "gru_hidden": 64, "head_hidden": 32}
F, S = 15, 10


def build(name: str):
    """Build a model in eval mode with a fixed seed."""
    torch.manual_seed(0)
    return models.build_model(name, n_token_features=F, n_state_features=S, config=CONFIG).eval()


def batch(b: int = 2, l: int = 3, n: int = 6):
    """Random tokens with every slot real."""
    g = torch.Generator().manual_seed(0)
    tokens = torch.randn(b, l, n, F, generator=g)
    mask = torch.ones(b, l, n, dtype=torch.bool)
    state = torch.randn(b, S, generator=g)
    return tokens, mask, state


def test_deepsets_returns_no_attention_weights() -> None:
    out, weights = build("deepsets")(*batch(), return_attention=True)
    assert out.shape == (2,) and weights is None


@pytest.mark.parametrize("name", NAMES)
def test_a_single_day_batch_works(name: str) -> None:
    out = build(name)(*batch(b=1))
    assert out.shape == (1,) and torch.isfinite(out).all()


def test_attention_gru_works_with_a_one_snapshot_window() -> None:
    out = build("attention_gru")(*batch(l=1))
    assert out.shape == (2,) and torch.isfinite(out).all()


@pytest.mark.parametrize("name", NAMES)
def test_eval_mode_is_deterministic(name: str) -> None:
    model, inputs = build(name), batch()
    with torch.no_grad():
        assert torch.equal(model(*inputs), model(*inputs))


def test_parameter_counts_grow_along_the_ladder() -> None:
    counts = [sum(p.numel() for p in build(name).parameters()) for name in NAMES]
    assert counts[0] < counts[1] < counts[2]
