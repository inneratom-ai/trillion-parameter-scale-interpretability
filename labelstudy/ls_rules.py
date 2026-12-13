"""Scoring rules shared by pilot_score.py and score_production.py (labelfree.md through Addendum 3l).

- category(): 3j C as amended by 3l item 3 (primary); category_3jC(): 3j C as first registered (kept for the superseded record).
- usable(): a label is usable if its coherence is "coherent" or "partial" (3l item 1).
- distinct(): a verdict of related_distinct or unrelated (H4).
- unit_rates() / ex_um(): the unit-matched 3c estimator of 3l item 1; ex_pooled(), ex_gated(), ex_all_four(): the quantities
  3l item 1 reports beside it.
"""
from collections import Counter, defaultdict
import numpy as np

KINDS = ("XY", "XX2", "YY2")


def usable(lab):
    return lab is not None and lab.get("coherence") in ("coherent", "partial")


def distinct(v):
    return v in ("related_distinct", "unrelated")


def _counts(lab):
    a = lab["assign"]; cnt = Counter(x for x in a if x != "unclear"); return cnt, sum(1 for x in a if x == "unclear")


def category(lab, n):
    """3j C amended by 3l item 3, in order: not understood (coherence "none", or more than half "unclear"); one main job (the
    largest job holds more than half, and no job marked unrelated holds 2 or more); two or more unrelated jobs (a job marked
    unrelated holds 2 or more); two related jobs (a further job marked related holds 2 or more); otherwise not understood.
    Returns (category, m) with m the share of contexts in the largest job."""
    cnt, unclear = _counts(lab); largest = max(cnt.values()) if cnt else 0; m = largest / n
    rel = [j for j, jb in enumerate(lab["jobs"], 1) if jb["relation"] == "related"]
    unrel = [j for j, jb in enumerate(lab["jobs"], 1) if jb["relation"] == "unrelated"]
    if lab["coherence"] == "none" or unclear > n / 2:
        return "not_understood", m
    if largest > n / 2 and not any(cnt.get(j, 0) >= 2 for j in unrel):
        return "one_main_job", m
    if any(cnt.get(j, 0) >= 2 for j in unrel):
        return "two_or_more_unrelated", m
    if any(cnt.get(j, 0) >= 2 for j in rel):
        return "two_related", m
    return "not_understood", m


def category_3jC(lab, n):
    """3j C as registered before 3l (two related jobs = otherwise). Superseded; for the record only."""
    cnt, unclear = _counts(lab); largest = max(cnt.values()) if cnt else 0; m = largest / n
    unrel = [j for j, jb in enumerate(lab["jobs"], 1) if jb["relation"] == "unrelated"]
    if lab["coherence"] == "none" or unclear > n / 2:
        return "not_understood", m
    if largest > n / 2 and not any(cnt.get(j, 0) >= 2 for j in unrel):
        return "one_main_job", m
    if any(cnt.get(j, 0) >= 2 for j in unrel):
        return "two_or_more_unrelated", m
    return "two_related", m


MULTI = ("two_or_more_unrelated", "two_related")


def unit_rates(pairs):
    """pairs: list of dicts (kind, verdict, ua, ub) for one unit and split over its replicates.
    Returns {kind: (distinct usable pairs, usable pairs)}."""
    out = {k: [0, 0] for k in KINDS}
    for p in pairs:
        if p["ua"] and p["ub"]:
            out[p["kind"]][1] += 1; out[p["kind"]][0] += int(distinct(p["verdict"]))
    return out


def ex_unit(rates):
    """r_XY(u) - 1/2 [r_XX'(u) + r_YY'(u)], or None if the unit lacks a usable pair of some kind (it does not enter)."""
    if any(rates[k][1] == 0 for k in KINDS):
        return None
    r = {k: rates[k][0] / rates[k][1] for k in KINDS}; return r["XY"] - 0.5 * (r["XX2"] + r["YY2"])


def ex_um(unit_ex):
    v = [x for x in unit_ex if x is not None]; return (float(np.mean(v)) if v else None), len(v)


def ex_pooled(unit_rate_list):
    """rates pooled over units: r_k = sum distinct / sum usable over all units; None if a kind has no usable pair."""
    tot = {k: [0, 0] for k in KINDS}
    for r in unit_rate_list:
        for k in KINDS:
            tot[k][0] += r[k][0]; tot[k][1] += r[k][1]
    if any(tot[k][1] == 0 for k in KINDS):
        return None
    r = {k: tot[k][0] / tot[k][1] for k in KINDS}; return r["XY"] - 0.5 * (r["XX2"] + r["YY2"])


def ex_gated_unit(pairs):
    """the registered gated Ex of 3h C / H4 for one unit: per replicate, a pair is distinct only if its verdict is distinct and
    both labels are usable (otherwise it counts as not distinct); Ex per replicate with all three kinds, averaged over replicates."""
    by = defaultdict(dict)
    for p in pairs:
        by[p["rep"]][p["kind"]] = int(distinct(p["verdict"]) and p["ua"] and p["ub"])
    v = [d["XY"] - 0.5 * (d["XX2"] + d["YY2"]) for d in by.values() if all(k in d for k in KINDS)]
    return float(np.mean(v)) if v else None


def ex_all_four_unit(pairs, usable_sets):
    """the excess on draws whose four sets are all usable; usable_sets: {rep: bool all four usable}."""
    by = defaultdict(dict)
    for p in pairs:
        by[p["rep"]][p["kind"]] = int(distinct(p["verdict"]))
    v = [d["XY"] - 0.5 * (d["XX2"] + d["YY2"]) for r, d in by.items() if usable_sets.get(r) and all(k in d for k in KINDS)]
    return float(np.mean(v)) if v else None


def strat_boot(units_by_bin, stat, B=2000, seed=(4000,)):
    """stratified unit bootstrap: units resampled with replacement within each depth bin (same count per bin); stat(list of units)
    -> float or None. Returns the array of finite resampled statistics."""
    rng = np.random.default_rng(list(seed)); out = []
    bins = [b for b in sorted(units_by_bin) if units_by_bin[b]]
    for _ in range(B):
        res = []
        for b in bins:
            u = units_by_bin[b]; res += [u[i] for i in rng.integers(0, len(u), len(u))]
        v = stat(res)
        if v is not None:
            out.append(v)
    return np.array(out)


def cohen_kappa(a, b):
    a = np.asarray(a, int); b = np.asarray(b, int); n = len(a)
    if n == 0:
        return None
    po = float((a == b).mean()); pa = a.mean(); pb = b.mean(); pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def rogan_gladen(p_obs_pos, se, sp):
    """adjusted prevalence of the positive class; clipped to [0, 1]; None if se + sp <= 1."""
    if se is None or sp is None or se + sp - 1 <= 0:
        return None
    return float(min(1.0, max(0.0, (p_obs_pos + sp - 1) / (se + sp - 1))))
