"""Attack calibration (paper 2, steps N0 and N0b): restarts, step snapshots, APGD and the attack-selection rule.
python -m pytest -q tests/test_attacks.py"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from trace_iomt.attacks import (_keep_stronger, apgd, apgd_checkpoints, apgd_restarts, attack_grid, attack_score, parse_setting, pgd,
                                pgd_restarts, select_attack)
from trace_iomt.config import load_config
from trace_iomt.data.windows import build_windowed
from trace_iomt.models.factory import build_model

from test_smoke import ROOT, _toy_frame

EPS, FRAC = 0.25, 0.1


def _reference_pgd(model, x, proto, y19, eps, steps, step_frac, mask, lower, upper, rand_init=True, momentum=0.0):
    """pgd() as it was before the restart refactor (2026-11-20), kept to prove the refactor changes nothing."""
    alpha = eps * step_frac if steps > 1 else eps
    x0 = x.detach()
    delta = (torch.empty_like(x0).uniform_(-eps, eps) if rand_init else torch.zeros_like(x0)) * mask
    acc = torch.zeros_like(x0)
    with torch.backends.cudnn.flags(enabled=False):
        for _ in range(steps):
            delta.requires_grad_(True)
            xa = torch.max(torch.min(x0 + delta, upper), lower)
            logits, _ = model(xa, proto)
            loss = F.cross_entropy(logits["label19"].float(), y19) if "label19" in logits else 0
            if "label2" in logits:
                loss = loss + F.cross_entropy(logits["label2"].float(), torch.zeros_like(y19)) * -1.0
            g, = torch.autograd.grad(loss, delta)
            if momentum > 0:
                g = g / g.abs().mean(dim=tuple(range(1, g.dim())), keepdim=True).clamp_min(1e-12)
                acc = momentum * acc + g
                g = acc
            delta = (delta.detach() + alpha * g.sign()) * mask
            delta = delta.clamp(-eps, eps)
    return torch.max(torch.min(x0 + delta.detach(), upper), lower).detach()


@pytest.fixture(scope="module", params=["trace_moe", "bilstm_dnn"])
def setup(request):
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    wd = build_windowed(_toy_frame(), cfg, regime="official", T=8)
    x, p, y = wd.gather(wd.starts["test"][:24])
    torch.manual_seed(0)
    model = build_model(request.param, x.shape[-1], wd.hierarchy, cfg["model"]).eval()
    n = x.shape[-1]
    mask = torch.tensor([1.0, 0.0, 1.0] + [1.0] * (n - 3))          # feature 1 is not attacker-controlled
    lower, upper = torch.full((n,), -1.0), torch.full((n,), 1.0)
    y19 = torch.from_numpy(np.asarray(y["label19"])).long()
    return model, torch.from_numpy(x), torch.from_numpy(p), y19, mask, lower, upper


def _seeded(fn, seed=7):
    torch.manual_seed(seed)
    return fn()


def _at_least_as_strong(model, strong, weak, p, y):
    """Per window: strong evades whenever weak does, and where both evade or both fail, strong's loss is not lower."""
    ev_s, l_s = attack_score(model, strong, p, y)
    ev_w, l_w = attack_score(model, weak, p, y)
    same = ev_s == ev_w
    return bool((ev_s | ~ev_w).all() and (l_s[same] >= l_w[same] - 1e-6).all())


def _in_budget(xa, x, mask, lo, up):
    clipped = torch.max(torch.min(x, up), lo)
    return bool(((xa - clipped).abs() <= EPS + 1e-6).all() and torch.equal(xa[..., 1], clipped[..., 1])
                and (xa >= lo - 1e-6).all() and (xa <= up + 1e-6).all())


@pytest.mark.parametrize("momentum", [0.0, 1.0])
def test_pgd_matches_pre_refactor_reference(setup, momentum):
    model, x, p, y, mask, lo, up = setup
    new = _seeded(lambda: pgd(model, x, p, y, EPS, 6, FRAC, mask, lo, up, momentum=momentum))
    old = _seeded(lambda: _reference_pgd(model, x, p, y, EPS, 6, FRAC, mask, lo, up, momentum=momentum))
    assert torch.equal(new, old)


def test_parse_setting():
    assert parse_setting("200x10") == (200, 10)
    with pytest.raises(ValueError):
        parse_setting("200")


def test_grid_one_start_snapshots_equal_separate_runs(setup):
    model, x, p, y, mask, lo, up = setup
    grid = _seeded(lambda: attack_grid(model, x, p, y, EPS, FRAC, mask, lo, up, [(4, 1), (8, 1), (4, 3), (8, 2)]))
    assert set(grid) == {"4x1", "8x1", "4x3", "8x2"}
    for steps in (4, 8):
        alone = _seeded(lambda: pgd(model, x, p, y, EPS, steps, FRAC, mask, lo, up))
        assert torch.equal(grid[f"{steps}x1"], alone)


def test_more_restarts_never_lose_an_evaded_window(setup):
    # Regression: N0 (commit 3900d7d) kept the highest-loss restart, so 20x5 could evade fewer windows than 20x1
    model, x, p, y, mask, lo, up = setup
    grid = _seeded(lambda: attack_grid(model, x, p, y, EPS, FRAC, mask, lo, up,
                                       [(4, 1), (4, 2), (4, 3), (8, 1), (8, 2)]))
    assert _at_least_as_strong(model, grid["4x2"], grid["4x1"], p, y)
    assert _at_least_as_strong(model, grid["4x3"], grid["4x2"], p, y)
    assert _at_least_as_strong(model, grid["8x2"], grid["8x1"], p, y)


class _StubHeads:
    def probabilities(self, logits):
        return {"label2": torch.softmax(logits["label2"], 1)}


class _Stub(torch.nn.Module):
    """Binary head says Benign when feature 0 > 0; the 19-class loss grows with |feature 0|. So a window at
    +1 evades with loss 2.74 and a window at -5 is caught with loss 10.0: the higher loss is the weaker attack."""
    heads = _StubHeads()

    def forward(self, x, p):
        v = x[:, 0, 0]
        zero = torch.zeros_like(v)
        return {"label2": torch.stack([v, zero], 1), "label19": torch.stack([zero, 3 * v.abs()], 1)}, None


def test_restart_selection_prefers_evasion_over_higher_loss():
    # Fails with N0's loss-only selection (commit 3900d7d), which kept the caught, higher-loss restart
    model, p, y = _Stub(), None, torch.zeros(1, dtype=torch.long)
    caught, evading = torch.full((1, 2, 1), -5.0), torch.full((1, 2, 1), 1.0)
    best, key = _keep_stronger(model, None, None, caught, p, y)
    best, key = _keep_stronger(model, best, key, evading, p, y)
    assert torch.equal(best, evading) and bool(key[0].all())


def test_restarts_respect_budget_mask_and_bounds(setup):
    model, x, p, y, mask, lo, up = setup
    xa = _seeded(lambda: pgd_restarts(model, x, p, y, EPS, 4, FRAC, mask, lo, up, restarts=3))
    assert _in_budget(xa, x, mask, lo, up)


def test_one_restart_is_plain_pgd(setup):
    model, x, p, y, mask, lo, up = setup
    a = _seeded(lambda: pgd_restarts(model, x, p, y, EPS, 4, FRAC, mask, lo, up, restarts=1))
    b = _seeded(lambda: pgd(model, x, p, y, EPS, 4, FRAC, mask, lo, up))
    assert torch.equal(a, b)


def test_apgd_checkpoints_follow_croce_hein_2020():
    assert apgd_checkpoints(100) == [0, 22, 41, 57, 70, 80, 87, 93, 99]


def test_apgd_respects_budget_mask_and_bounds_and_is_deterministic(setup):
    model, x, p, y, mask, lo, up = setup
    a = _seeded(lambda: apgd_restarts(model, x, p, y, EPS, 12, mask, lo, up, restarts=2))
    b = _seeded(lambda: apgd_restarts(model, x, p, y, EPS, 12, mask, lo, up, restarts=2))
    assert _in_budget(a, x, mask, lo, up) and torch.equal(a, b)


def test_apgd_is_at_least_as_strong_as_its_random_start(setup):
    model, x, p, y, mask, lo, up = setup
    torch.manual_seed(3)
    start = torch.max(torch.min(x + torch.empty_like(x).uniform_(-EPS, EPS) * mask, up), lo)
    torch.manual_seed(3)
    adv = apgd(model, x, p, y, EPS, 12, mask, lo, up)
    assert _at_least_as_strong(model, adv, start, p, y)


COSTS = {"100x1": 100, "100x5": 500, "200x1": 200, "200x5": 1000, "apgd100x5": 500}
REF = {("m", "clean", 0.5): 0.20, ("m", "adv", 0.5): 0.15}


def test_select_attack_picks_cheapest_setting_that_beats_reference_and_plateaus():
    table = {("m", "clean", 0.5): {"100x1": 0.17, "100x5": 0.21, "200x1": 0.18, "200x5": 0.213, "apgd100x5": 0.212},
             ("m", "adv", 0.5): {"100x1": 0.12, "100x5": 0.150, "200x1": 0.13, "200x5": 0.152, "apgd100x5": 0.153}}
    chosen = select_attack(table, COSTS, REF, tolerance=0.005)
    # 100x5 and apgd100x5 cost the same; both within 0.5 points of the best (200x5) and above the reference
    assert chosen["attack"] in {"100x5", "apgd100x5"} and chosen["converged"]
    assert chosen["attack"] == "apgd100x5"                     # tie on cost -> smaller shortfall wins


def test_select_attack_reports_not_converged_when_nothing_reaches_the_reference():
    table = {("m", "clean", 0.5): {"100x1": 0.10, "100x5": 0.12, "200x1": 0.11, "200x5": 0.13, "apgd100x5": 0.14},
             ("m", "adv", 0.5): {"100x1": 0.10, "100x5": 0.11, "200x1": 0.10, "200x5": 0.12, "apgd100x5": 0.12}}
    chosen = select_attack(table, COSTS, REF, tolerance=0.005)
    assert not chosen["converged"] and chosen["attack"] == "apgd100x5"
    assert chosen["max_shortfall"] == pytest.approx(0.06)      # reference 0.20 - 0.14 on the clean row
