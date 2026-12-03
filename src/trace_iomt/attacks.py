"""Feature-constrained adversarial evasion (contribution C2: robustness at 19 classes).

The attacker controls only timing and size statistics (robustness.mutable_features). Protocol
indicators, flags and counts stay fixed. Perturbations live in the scaled feature space with an
L-infinity budget eps, and every perturbed value must still map to a non-negative raw value
(times, sizes and rates cannot be negative). The attack is white-box PGD (Madry et al., 2018) on the
19-class head, applied to attack windows only (the attacker wants malicious traffic to be missed).
"""
import math
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data.windows import class_balanced_sample
from .models.heads import HierarchicalLoss
from .train import _priors, _to_tensors, iterate


def constraint_tensors(wd, mutable_names, device):
    """Mask of mutable features and the lower bound of each feature in scaled units."""
    norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())
    wanted = {norm(n) for n in mutable_names}
    mask = np.array([norm(f) in wanted for f in wd.features], dtype=np.float32)
    lower = (0.0 - wd.scaler.center_) / wd.scaler.scale_            # raw value 0 in scaled units
    lower = np.maximum(lower, -wd.scaler.clip).astype(np.float32)
    upper = np.full_like(lower, wd.scaler.clip)
    t = lambda a: torch.as_tensor(a, device=device)
    return t(mask), t(lower), t(upper)


def _loss_from_logits(logits, y19, reduction):
    loss = F.cross_entropy(logits["label19"].float(), y19, reduction=reduction) if "label19" in logits else 0
    if "label2" in logits:
        loss = loss + F.cross_entropy(logits["label2"].float(), torch.zeros_like(y19), reduction=reduction) * -1.0
    return loss


def attack_loss(model, xa, proto, y19, reduction="mean"):
    """What the attacker maximises: 19-class loss up, binary loss towards "Benign" down."""
    logits, _ = model(xa, proto)
    return _loss_from_logits(logits, y19, reduction)


def _pgd_steps(model, x, proto, y19, eps, steps, step_frac, mask, lower, upper, rand_init, momentum):
    """Yield the adversarial x after every PGD step (one random start, drawn before the first step)."""
    alpha = eps * step_frac if steps > 1 else eps
    x0 = x.detach()
    delta = (torch.empty_like(x0).uniform_(-eps, eps) if rand_init else torch.zeros_like(x0)) * mask
    acc = torch.zeros_like(x0)
    with torch.backends.cudnn.flags(enabled=False):     # RNN backward in eval mode needs cuDNN off
        for _ in range(steps):
            delta.requires_grad_(True)
            loss = attack_loss(model, torch.max(torch.min(x0 + delta, upper), lower), proto, y19)
            g, = torch.autograd.grad(loss, delta)
            if momentum > 0:
                g = g / g.abs().mean(dim=tuple(range(1, g.dim())), keepdim=True).clamp_min(1e-12)
                acc = momentum * acc + g
                g = acc
            delta = (delta.detach() + alpha * g.sign()) * mask
            delta = delta.clamp(-eps, eps)
            yield torch.max(torch.min(x0 + delta.detach(), upper), lower).detach()


def pgd(model, x, proto, y19, eps, steps, step_frac, mask, lower, upper, rand_init=True, momentum=0.0):
    """Return adversarial x (same shape). Only features with mask=1 move.
    momentum > 0 gives MI-FGSM (Dong et al., 2018), which usually transfers better to other models."""
    if eps <= 0:
        return x
    xa = x
    for xa in _pgd_steps(model, x, proto, y19, eps, steps, step_frac, mask, lower, upper, rand_init, momentum):
        pass
    return xa


def default_objective(y19):
    """The attacker's objective: score(model, logits, z) -> (succeeded, per-window loss). By default a start succeeds
    when the binary head calls the window Benign and the loss is attack_loss's. The twin-aware attack (paper 2, H7)
    passes its own objective."""
    def score(model, logits, z):
        return _evaded(model, logits), _loss_from_logits(logits, y19, "none")
    return score


def attack_score(model, xa, proto, y19, objective=None):
    """Per window: (succeeded, loss) under the objective (default: evaded the binary head, attack loss)."""
    with torch.no_grad():
        logits, _ = model(xa, proto)
        return (objective or default_objective(y19))(model, logits, xa)


def _evaded(model, logits):
    return model.heads.probabilities({k: v.detach() for k, v in logits.items()})["label2"].argmax(1) == 0


def _stronger(evaded, loss, best_evaded, best_loss):
    """Mask of windows where (evaded, loss) beats the best so far: evading wins, then the higher loss."""
    return (evaded & ~best_evaded) | ((evaded == best_evaded) & (loss > best_loss))


def _keep_stronger(model, best, best_key, xa, proto, y19, objective=None):
    """Per window, keep whichever of best / xa is stronger (see _stronger). best_key = (succeeded, loss)."""
    evaded, loss = attack_score(model, xa, proto, y19, objective)
    if best is None:
        return xa.clone(), (evaded, loss)
    better = _stronger(evaded, loss, *best_key)
    # torch.where, not best[better] = xa[better]: same result, but every call keeps the same shapes. Suspected
    # (not reproduced) contributor to the MPS out-of-memory stop of N0b on 2026-11-20
    best = torch.where(better.view((-1,) + (1,) * (xa.dim() - 1)), xa, best)
    return best, (torch.where(better, evaded, best_key[0]), torch.where(better, loss, best_key[1]))


def pgd_restarts(model, x, proto, y19, eps, steps, step_frac, mask, lower, upper, restarts=1, momentum=0.0):
    """PGD from `restarts` random starts; per window an evading restart is kept, else the highest-loss one."""
    if restarts <= 1 or eps <= 0:
        return pgd(model, x, proto, y19, eps, steps, step_frac, mask, lower, upper, momentum=momentum)
    best, key = None, None
    for _ in range(restarts):
        xa = pgd(model, x, proto, y19, eps, steps, step_frac, mask, lower, upper, momentum=momentum)
        best, key = _keep_stronger(model, best, key, xa, proto, y19)
    return best


def parse_setting(name):
    """'200x10' -> (200 steps, 10 restarts)."""
    m = re.fullmatch(r"(\d+)x(\d+)", name)
    if not m:
        raise ValueError(f"attack setting {name!r} is not '<steps>x<restarts>', e.g. '200x10'")
    return int(m.group(1)), int(m.group(2))


def attack_grid(model, x, proto, y19, eps, step_frac, mask, lower, upper, settings):
    """Adversarial x for every PGD setting (steps, restarts) of the calibration, named "<steps>x<restarts>".

    Restart r runs as many steps as the longest setting that still needs restart r; every step count in the
    grid is read off that one trajectory (the first s steps of a longer run are the s-step attack from the same
    start). Per window and step count, an evading restart is kept, else the highest-loss one."""
    settings = sorted(set(settings))
    step_counts = {s for s, _ in settings}
    best, keys, out = {}, {}, {}
    for r in range(1, max(k for _, k in settings) + 1):
        steps_r = max(s for s, k in settings if k >= r)
        for i, xa in enumerate(_pgd_steps(model, x, proto, y19, eps, steps_r, step_frac, mask, lower, upper,
                                          True, 0.0), 1):
            if i in step_counts:
                best[i], keys[i] = _keep_stronger(model, best.get(i), keys.get(i), xa, proto, y19)
        for s, k in settings:
            if k == r:
                out[f"{s}x{k}"] = best[s].clone()
    return out


def apgd_checkpoints(steps):
    """Iterations at which APGD may halve its step (Croce and Hein, 2020): 22% of the budget, then intervals
    shrinking by 3% down to 6%."""
    interval, shrink, floor = max(int(0.22 * steps), 1), max(int(0.03 * steps), 1), max(int(0.06 * steps), 1)
    points = [0]
    while points[-1] + interval <= steps - 1:
        points.append(points[-1] + interval)
        interval = max(interval - shrink, floor)
    return points


def apgd(model, x, proto, y19, eps, steps, mask, lower, upper, rand_init=True, rho=0.75, alpha=0.75, objective=None):
    """APGD-CE (Croce and Hein, 2020) under the same constraints as pgd(): step 2*eps per window, halved at a
    checkpoint when fewer than rho of the steps since the last one raised the loss, or when the step was not
    halved last time and the best loss has not improved; momentum alpha. Returns, per window, the strongest
    point visited (succeeding first, then the highest loss). objective: see default_objective."""
    x0 = x.detach()
    score = objective or default_objective(y19)
    shape = (-1,) + (1,) * (x0.dim() - 1)

    def proj(z):
        return torch.max(torch.min(x0 + ((z - x0) * mask).clamp(-eps, eps), upper), lower)

    def score_and_grad(z):
        z = z.detach().requires_grad_(True)
        with torch.backends.cudnn.flags(enabled=False):
            logits, _ = model(z, proto)
            ev, loss = score(model, logits, z)
            g, = torch.autograd.grad(loss.sum(), z)
        return ev, loss.detach(), g.detach()

    xk = proj(x0 + torch.empty_like(x0).uniform_(-eps, eps) * mask) if rand_init else proj(x0)
    ev, loss, g = score_and_grad(xk)
    best_x, best_ev, best_loss, best_g = xk.clone(), ev.clone(), loss.clone(), g.clone()
    x_prev, eta = xk.clone(), torch.full((len(x0),), 2.0 * eps, device=x0.device)
    halved_last, loss_at_check = torch.zeros_like(ev), best_loss.clone()
    rises, prev_loss, checks = torch.zeros_like(loss), loss, apgd_checkpoints(steps)
    for k in range(steps):
        z = proj(xk + eta.view(shape) * g.sign())
        a = 1.0 if k == 0 else alpha
        x_prev, xk = xk, proj(xk + a * (z - xk) + (1 - a) * (xk - x_prev))
        ev, loss, g = score_and_grad(xk)
        rises += (loss > prev_loss).float()
        prev_loss = loss
        better = _stronger(ev, loss, best_ev, best_loss)
        keep = better.view(shape)                    # torch.where keeps shapes fixed (see _keep_stronger)
        best_x, best_g = torch.where(keep, xk, best_x), torch.where(keep, g, best_g)
        best_ev, best_loss = torch.where(better, ev, best_ev), torch.where(better, loss, best_loss)
        if k + 1 in checks[1:]:
            span = k + 1 - checks[checks.index(k + 1) - 1]
            halve = (rises < rho * span) | (~halved_last & (best_loss <= loss_at_check))
            eta = torch.where(halve, eta / 2, eta)
            xk, g = torch.where(halve.view(shape), best_x, xk), torch.where(halve.view(shape), best_g, g)
            x_prev = torch.where(halve.view(shape), best_x, x_prev)
            halved_last, loss_at_check, rises = halve, best_loss.clone(), torch.zeros_like(rises)
    return best_x


def apgd_restarts(model, x, proto, y19, eps, steps, mask, lower, upper, restarts=1, objective=None):
    """APGD from `restarts` random starts, keeping the strongest per window (under the objective)."""
    if restarts <= 1 or eps <= 0:
        return apgd(model, x, proto, y19, eps, steps, mask, lower, upper, objective=objective) if eps > 0 else x
    best, key = None, None
    for _ in range(restarts):
        adv = apgd(model, x, proto, y19, eps, steps, mask, lower, upper, objective=objective)
        best, key = _keep_stronger(model, best, key, adv, proto, y19, objective)
    return best


def select_attack(asr_table, costs, reference, tolerance=0.005):
    """Selection rule of paper 2 (PROTOCOL.md §5, amendment A1, 2026-11-20): the cheapest setting (gradient
    steps per window) whose ASR, in every (model, variant, eps) case, is (a) at least the reference ASR (the
    union attack of N0) minus `tolerance` and (b) within `tolerance` of the strongest single setting in the
    grid (the attack has stopped gaining). Ties on cost: the smaller shortfall. If none qualifies, the setting
    with the smallest shortfall is returned with converged=False.
    asr_table: {case: {setting: asr}}, reference: {case: asr}."""
    strongest = {c: max(row[s] for s in costs) for c, row in asr_table.items()}

    def shortfall(s):
        return max(max(reference[c] - row[s], strongest[c] - row[s]) for c, row in asr_table.items())
    for s in sorted(costs, key=lambda s: (costs[s], shortfall(s))):
        if shortfall(s) <= tolerance:
            return {"attack": s, "converged": True, "max_shortfall": shortfall(s), "cost_steps": costs[s]}
    closest = min(costs, key=lambda s: (shortfall(s), costs[s]))
    return {"attack": closest, "converged": False, "max_shortfall": shortfall(closest), "cost_steps": costs[closest]}


def attack_eval_starts(wd, max_windows, seed, benign_index):
    """Balanced sample of test windows: attack windows (to perturb) and benign windows (kept clean)."""
    lab = wd.labels("test", "label19")
    idx = class_balanced_sample(lab, max(1, max_windows // max(len(np.unique(lab)), 1)), seed)
    return wd.starts["test"][np.sort(idx)]


@torch.no_grad()
def _predict_batch(model, x, p):
    logits, _ = model(x, p)
    return model.heads.probabilities(logits)


def _asr_per_class(ys, p2, hierarchy):
    """Attack success rate per attack class: share of its (perturbed) windows the binary head calls Benign."""
    out = {}
    names = hierarchy.classes["label19"]
    for k in np.unique(ys["label19"][ys["label2"] == 1]):
        m = ys["label19"] == k
        out[names[int(k)]] = float((p2[m].argmax(1) == 0).mean())
    return out


def make_eval_attack(rc):
    """The attack used for the robustness curves: robustness.eval_attack = {method: pgd} (default: the pilot's
    single-start PGD with pgd_steps and momentum) or {method: apgd, steps, restarts}."""
    ea = rc.get("eval_attack") or {"method": "pgd"}
    if ea["method"] == "pgd":
        return lambda model, x, p, y19, eps, mask, lower, upper: pgd(
            model, x, p, y19, eps, rc["pgd_steps"], rc["pgd_step_frac"], mask, lower, upper,
            momentum=rc.get("momentum", 0.0))
    if ea["method"] == "apgd":
        return lambda model, x, p, y19, eps, mask, lower, upper: apgd_restarts(
            model, x, p, y19, eps, ea["steps"], mask, lower, upper, restarts=ea.get("restarts", 1))
    raise ValueError(f"robustness.eval_attack.method {ea['method']!r} is not 'pgd' or 'apgd'")


def _benign19(wd):
    return {i for i in range(wd.hierarchy.n("label19")) if wd.hierarchy.parent6[wd.hierarchy.parent19[i]] == 0}


def _transfer_metrics(extra, last_rows, ys, wd, cfg):
    from .experiment import fine_to_coarse
    from .metrics import evaluate_levels
    att, out = ys["label2"] == 1, {}
    for name, fn in extra.items():
        pe = fine_to_coarse(fn(np.concatenate(last_rows)), wd.hierarchy)
        me = evaluate_levels(ys, pe, wd.hierarchy, cfg["evaluation"]["recall_at_fpr"])
        me["attack_detection_rate"] = float((pe["label2"][att].argmax(1) == 1).mean()) if att.any() else float("nan")
        me["asr_per_class"] = _asr_per_class(ys, pe["label2"], wd.hierarchy)
        out[name] = me
    return out


def _curve_point(model, wd, cfg, device, starts, eps, attack, consts, benign19, extra):
    """Metrics and per-window outputs at one eps. Returns (metrics, arrays)."""
    from .metrics import evaluate_levels
    probs = {k: [] for k in ("label2", "label6", "label19")}
    ys = {k: [] for k in probs}
    last_rows, peak = [], 0.0
    for x, p, y, _ in iterate(wd, starts, 512, device):
        is_attack = torch.tensor([int(v) not in benign19 for v in y["label19"].tolist()], device=device)
        xa = x
        if eps > 0 and is_attack.any():
            xa = x.clone()
            xa[is_attack] = attack(model, x[is_attack], p[is_attack], y["label19"][is_attack], eps, *consts)
        pr = _predict_batch(model, xa, p)
        if extra:
            last_rows.append(xa[:, -1].cpu().numpy())
        for k in probs:
            probs[k].append(pr[k].cpu().numpy())
            ys[k].append(y[k].cpu().numpy())
        if device.type == "mps":            # peak before the cache is released (N0b's MPS out-of-memory stops)
            peak = max(peak, torch.mps.driver_allocated_memory() / 2**30)
            torch.mps.empty_cache()
    probs = {k: np.concatenate(v) for k, v in probs.items()}
    ys = {k: np.concatenate(v) for k, v in ys.items()}
    m = evaluate_levels(ys, probs, wd.hierarchy, cfg["evaluation"]["recall_at_fpr"])
    att = ys["label2"] == 1
    m["attack_detection_rate"] = float((probs["label2"][att].argmax(1) == 1).mean()) if att.any() else float("nan")
    m["asr_per_class"] = _asr_per_class(ys, probs["label2"], wd.hierarchy)
    if device.type == "mps":
        m["mps_peak_driver_gib"] = round(peak, 2)
    if extra:
        m["transfer"] = _transfer_metrics(extra, last_rows, ys, wd, cfg)
    arrays = {"y_label19": ys["label19"].astype(np.int16), "y_label2": ys["label2"].astype(np.int16),
              "p_label19": probs["label19"].astype(np.float16), "p_label2": probs["label2"].astype(np.float16)}
    return m, arrays


def _route(model, n):
    r = getattr(model, "last_route", None)
    return r.detach().cpu().numpy().astype(np.int16) if r is not None else np.full(n, -1, np.int16)


def routing_point(model, wd, device, starts, eps, attack, consts, benign19):
    """Per window at one eps: the router's top expert on the clean and on the attacked window, whether the attack
    evaded the binary head, and the attacked binary probabilities. The attack is called exactly as in
    _curve_point, so with the same RNG seed it reproduces that curve point's adversarial windows."""
    keys = ("y_label19", "y_label2", "p_label2", "route_clean", "route_adv", "evaded")
    out = {k: [] for k in keys}
    for x, p, y, _ in iterate(wd, starts, 512, device):
        is_attack = torch.tensor([int(v) not in benign19 for v in y["label19"].tolist()], device=device)
        xa = x
        if eps > 0 and is_attack.any():
            xa = x.clone()
            xa[is_attack] = attack(model, x[is_attack], p[is_attack], y["label19"][is_attack], eps, *consts)
        _predict_batch(model, x, p)
        out["route_clean"].append(_route(model, len(x)))
        pr = _predict_batch(model, xa, p)
        out["route_adv"].append(_route(model, len(x)))
        p2 = pr["label2"].cpu().numpy()
        out["p_label2"].append(p2.astype(np.float16))     # as stored in the curves (curves.npz)
        out["evaded"].append((p2.argmax(1) == 0) & is_attack.cpu().numpy())
        out["y_label19"].append(y["label19"].cpu().numpy().astype(np.int16))
        out["y_label2"].append(y["label2"].cpu().numpy().astype(np.int16))
        if device.type == "mps":
            torch.mps.empty_cache()
    return {k: np.concatenate(v) for k, v in out.items()}


def route_flip_summary(evaded, flipped, is_attack):
    """ESA4: among attack windows, the share whose top expert changed under attack, for evaded and not evaded."""
    ev, nev = evaded & is_attack, ~evaded & is_attack
    rate = lambda m: float(flipped[m].mean()) if m.any() else float("nan")
    return {"n_evaded": int(ev.sum()), "n_not_evaded": int(nev.sum()), "flip_rate_evaded": rate(ev),
            "flip_rate_not_evaded": rate(nev), "difference": rate(ev) - rate(nev)}


def robustness_curve(model, wd, cfg, device, starts, logger, extra=None, done=None, on_point=None, seed=None):
    """Metrics and per-window outputs on the same windows for every eps; benign windows are never perturbed.
    Returns ({eps: metrics}, {eps: arrays}), eps as str.

    extra: optional {name: fn(X_last_rows) -> 19-class probabilities} for models that cannot be attacked with
    gradients (trees), evaluated on the adversarial windows crafted against `model` (a transfer attack).
    done: {eps: (metrics, arrays)} already computed (a resumed run); those eps are not attacked again.
    on_point(eps, metrics, arrays): called after each newly computed eps (checkpointing).
    seed: if given, the RNG is reset before each eps, so a resumed curve equals an uninterrupted one."""
    rc = cfg["robustness"]
    attack, benign19 = make_eval_attack(rc), _benign19(wd)
    consts = constraint_tensors(wd, rc["mutable_features"], device)
    model.eval()
    out, arrays = {}, {}
    for i, eps in enumerate([0.0] + list(rc["epsilons"])):
        key = str(eps)
        if done and key in done:
            out[key], arrays[key] = done[key]
            continue
        if seed is not None:
            torch.manual_seed(seed * 100 + i)
        t0 = time.time()
        out[key], arrays[key] = _curve_point(model, wd, cfg, device, starts, eps, attack, consts, benign19, extra)
        if on_point:
            on_point(key, out[key], arrays[key])
        m = out[key]
        logger.info(f"eps={eps:<5} macro-F1 19:{m['label19']['macro_f1']:.4f} 2:{m['label2']['macro_f1']:.4f} "
                    f"attack detection rate {m['attack_detection_rate']:.4f} ({time.time() - t0:.0f} s"
                    + (f", MPS peak {m['mps_peak_driver_gib']} GiB" if "mps_peak_driver_gib" in m else "") + ")")
    return out, arrays


def adversarial_finetune(model, wd, cfg, device, logger):
    """A few epochs of training on a 50/50 mix of clean and attacked windows. The attack inside training is
    robustness.adv_ft_attack: {method: pgd} (default: PGD with pgd_steps // 4 steps, step 2 * pgd_step_frac * eps)
    or {method: apgd, steps} (one start; paper 2, ESA5)."""
    rc, tc = cfg["robustness"], cfg["train"]
    mask, lower, upper = constraint_tensors(wd, rc["mutable_features"], device)
    criterion = HierarchicalLoss(model.heads, _priors(wd), cfg["loss"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"] * 0.3, weight_decay=tc["weight_decay"])
    benign19 = torch.tensor([wd.hierarchy.parent6[wd.hierarchy.parent19[i]] == 0
                             for i in range(wd.hierarchy.n("label19"))], device=device)
    lab = wd.labels("train", "label19")
    steps = max(3, rc["pgd_steps"] // 4)
    ft = rc.get("adv_ft_attack") or {"method": "pgd"}
    if ft["method"] not in ("pgd", "apgd"):
        raise ValueError(f"robustness.adv_ft_attack.method {ft['method']!r} is not 'pgd' or 'apgd'")
    oversample = bool(cfg.get("data", {}).get("oversample_small_classes", False))
    for ep in range(1, rc["adv_finetune_epochs"] + 1):
        idx = class_balanced_sample(lab, max(1, cfg["windows"]["max_windows_per_class_train"] // 4),
                                     tc["seed"] + 100 + ep, oversample=oversample)
        tot, n = 0.0, 0
        for x, p, y, _ in iterate(wd, wd.starts["train"][idx], tc["batch_size"], device):
            att = ~benign19[y["label19"]]
            half = att & (torch.rand(len(x), device=device) < 0.5)
            if half.any():
                model.eval()
                eps = float(np.random.uniform(0, rc["adv_epsilon"]))
                x = x.clone()
                if ft["method"] == "apgd":
                    x[half] = apgd(model, x[half], p[half], y["label19"][half], eps, ft["steps"], mask, lower, upper)
                else:
                    x[half] = pgd(model, x[half], p[half], y["label19"][half], eps, steps, rc["pgd_step_frac"] * 2,
                                  mask, lower, upper)
            model.train()
            logits, _ = model(x, p)
            loss, _ = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip") or 1.0)
            opt.step()
            tot += loss.detach().item(); n += 1
        logger.info(f"adversarial fine-tune epoch {ep}: loss {tot / max(n, 1):.4f}")
    return model


def transfer_matrix(models, trees, wd, cfg, device, starts, logger):
    """Black-box transfer attacks: adversarial attack windows crafted on each surrogate model are given to every
    target model (neural and tree). Returns rows {surrogate, target, asr, white_box}. ASR = share of attack
    windows the target labels Benign (binary level)."""
    rc = cfg["robustness"]
    eps = rc.get("transfer_epsilon", max(rc["epsilons"]))
    mask, lower, upper = constraint_tensors(wd, rc["mutable_features"], device)
    benign19 = torch.tensor([wd.hierarchy.parent6[wd.hierarchy.parent19[i]] == 0
                             for i in range(wd.hierarchy.n("label19"))], device=device)
    from .experiment import fine_to_coarse
    rows = []
    for sname, smodel in models.items():
        smodel.eval()
        flagged = {t: 0 for t in list(models) + list(trees)}
        n_att = 0
        for x, p, y, _ in iterate(wd, starts, 512, device):
            att = ~benign19[y["label19"]]
            if not att.any():
                continue
            xa = pgd(smodel, x[att], p[att], y["label19"][att], eps, rc["pgd_steps"], rc["pgd_step_frac"],
                     mask, lower, upper, momentum=rc.get("momentum", 0.0))
            pa = p[att]
            n_att += int(att.sum())
            for tname, tmodel in models.items():
                tmodel.eval()
                pr = _predict_batch(tmodel, xa, pa)
                flagged[tname] += int((pr["label2"].argmax(1) == 1).sum())
            if trees:
                last = xa[:, -1].cpu().numpy()
                for tname, fn in trees.items():
                    p2 = fine_to_coarse(fn(last), wd.hierarchy)["label2"]
                    flagged[tname] += int((p2.argmax(1) == 1).sum())
        for tname, k in flagged.items():
            rows.append({"surrogate": sname, "target": tname, "eps": eps, "n_attack_windows": n_att,
                         "asr": 1 - k / max(n_att, 1), "white_box": tname == sname})
        logger.info(f"transfer from {sname}: " + ", ".join(f"{r['target']} ASR {r['asr']:.3f}"
                                                            for r in rows if r["surrogate"] == sname))
    return rows
