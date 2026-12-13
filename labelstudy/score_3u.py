"""Scorer for Addendum 3u (labelfree.md 3u; the four verdicts and the 0.10 bound of 3t). Code only; no rule is set here.

python score_3u.py --key production/u3/key_u3.csv --labels production/u3/labels_prod-U3.jsonl [--labels ...]
                   [--boot 2000] [--out production/u3/score_3u.json]

Inputs: the builder's key (one row per labelling item: item id, set name, window 8/8 or 60/8, model, family, arm A / C0 / C1 /
C2b, depth bin, n, median visible context at 60/8; Qwen3-32B's reused production 60/8 items are rows with reused_production 1)
and the collector's labels files (only valid items count; a later valid record replaces an earlier invalid one). Pass the
production labels (labels_prod-L1.jsonl and its re-ask file) too, for Qwen3-32B's 60/8. Categories: ls_rules.category (3j C as
amended by 3l item 3). one-job = "one main job"; multi-job = "two related" or "two or more unrelated" (3l item 3, 3t A-1).

Conventions (3u, 3g): a model's share is the mean over depth bins of the bin's share (equal weight per bin); intervals are
two-sided 95 % (2.5th and 97.5th percentiles) from a pole bootstrap within models (poles resampled within each model's depth
bins; one pole per neuron, so pole = neuron), 2,000 resamples, seeds default_rng([4000, crc32(name)]) per quantity as
score_production. A paired (within-pole) statistic uses the poles with valid labels at both windows; a 60/8 share uses the poles
with a valid 60/8 label. Missing labels are counted per model and window (F5).
- S0 (per family): the within-pole 8-to-60 change in multi-job share, the mean over the family's models labelled in this phase
  (Qwen3: the five Base models and Qwen3-14B; Granite: all four) of each model's bin-weighted change; C0's change (sets with
  both labels, bootstrap over C0 sets) and the difference (poles minus C0). Verdicts in 3t's order (the first that applies):
  "more context reveals more jobs" if the poles' interval lies above 0 and the difference's lower end is above 0; "labeller
  behaviour" if the poles' interval lies above 0, C0's interval lies above 0 and the difference's interval includes 0; "no effect
  larger than 0.10" if the poles' interval lies within [-0.10, 0.10]; otherwise "not resolved".
- S1 (Qwen3 Base 0.6B-14B): the OLS slope of the 60/8 one-job share on log10 parameters (non-embedding parameter counts,
  labelfree res/params.json), five points; "cleaner with scale" / "less clean with scale" only if the interval excludes 0 on that
  side and all five leave-one-model-out slopes have the same sign; else "no trend larger than 0.10 per tenfold" if the interval
  lies within [-0.10, 0.10]; else "not resolved". The five leave-one-out slopes are reported (with their intervals).
- S2 (secondary): the same for each model's within-pole 8-to-60 multi-job change.
- S3 (descriptive): Granite 3B-A800M minus 1B-A400M 60/8 one-job share with its interval, beside dense 2B and 8B (their shares and
  8B minus 2B). No "cleaner" wording: the routed cut sits deeper in a unit's active tokens than the dense cut (review B-1, 3e).
- Beside: 14B Base vs 14B post-trained; Qwen3-32B (reused 60/8 labels, disclosed); S0 and S2 split by whether a set's median
  visible context at 60/8 reaches 60 (review B-6; C0 split by its own sets' median); 3t's beside measures for S0 (the one-job and
  not-understood changes, C1's not-understood rate at both windows, C2b's multi-job share at both windows); per-model counts.
"""
import argparse, csv, json, os, sys, zlib
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_rules import category, MULTI

# non-embedding parameters (the working repository labelfree/res/params.json, lf_params.py)
PARAMS = {"Qwen/Qwen3-0.6B-Base": 440467456, "Qwen/Qwen3-1.7B-Base": 1409410048, "Qwen/Qwen3-4B-Base": 3633511936, "Qwen/Qwen3-8B-Base": 6946075648,
          "Qwen/Qwen3-14B-Base": 13212482560, "Qwen/Qwen3-14B": 13212482560, "Qwen/Qwen3-32B": 31206298624,
          "ibm-granite/granite-3.0-1b-a400m-base": 1284293632, "ibm-granite/granite-3.0-3b-a800m-base": 3223291392,
          "ibm-granite/granite-3.0-2b-base": 2432862208, "ibm-granite/granite-3.0-8b-base": 7969509376}
LADDER = ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B-Base"]
S0_MODELS = {"qwen3": LADDER + ["Qwen/Qwen3-14B"], "granite": ["ibm-granite/granite-3.0-1b-a400m-base", "ibm-granite/granite-3.0-3b-a800m-base",
                                                              "ibm-granite/granite-3.0-2b-base", "ibm-granite/granite-3.0-8b-base"]}
G_MOE = ("ibm-granite/granite-3.0-1b-a400m-base", "ibm-granite/granite-3.0-3b-a800m-base"); G_DENSE = ("ibm-granite/granite-3.0-2b-base", "ibm-granite/granite-3.0-8b-base")
BOUND = 0.10; W8, W60 = "8/8", "60/8"


def seed(name):
    return [4000, zlib.crc32(name.encode())]


def pct(x, q):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.percentile(x, q)) if len(x) else None


def ci(x):
    return [pct(x, 2.5), pct(x, 97.5)]


def load_labels(paths):
    L = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r.get("valid"):
                L[r["item_id"]] = r["output"]
            elif r["item_id"] not in L:
                L.setdefault(r["item_id"], None)
    return {k: v for k, v in L.items() if v is not None}


def load_key(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["n"] = int(r["n"]); r["dbin"] = int(r["dbin"]); r["reaches60"] = r["reaches60"] in ("1", "True", "true")
    return rows


def build(key, L):
    """sets: {set_name: dict(model, family, arm, dbin, reaches60, cat={window: category})}; missing counts per (model, arm, window)."""
    sets, miss = {}, Counter()
    for r in key:
        s = sets.setdefault(r["set_name"], dict(model=r["model"], family=r["family"], arm=r["arm"], dbin=r["dbin"], reaches60=r["reaches60"], cat={}))
        lab = L.get(r["item_id"])
        if lab is None:
            miss[(r["model"], r["arm"], r["window"])] += 1; continue
        s["cat"][r["window"]] = category(lab, r["n"])[0]
    return sets, miss


IND = {"one": lambda c: c == "one_main_job", "multi": lambda c: c in MULTI, "nu": lambda c: c == "not_understood"}


def pole_values(sets, model, what, paired, filt=None):
    """{bin: array} of the per-pole value: what = ('level', ind, window) or ('change', ind) (60/8 minus 8/8)."""
    by = defaultdict(list)
    for s in sets.values():
        if s["model"] != model or s["arm"] != "A" or (filt is not None and not filt(s)):
            continue
        if what[0] == "level":
            c = s["cat"].get(what[2])
            if c is not None:
                by[s["dbin"]].append(float(IND[what[1]](c)))
        else:
            a, b = s["cat"].get(W60), s["cat"].get(W8)
            if a is not None and b is not None:
                by[s["dbin"]].append(float(IND[what[1]](a)) - float(IND[what[1]](b)))
    return {b: np.array(v) for b, v in by.items() if len(v)}


def model_stat(vals, B, name):
    """point (mean over bins of bin means) and the (B,) bootstrap array (poles resampled within bins)."""
    if not vals:
        return None, np.full(B, np.nan)
    rng = np.random.default_rng(seed(name)); pt = float(np.mean([v.mean() for v in vals.values()])); bs = np.zeros(B)
    for b in sorted(vals):
        v = vals[b]; bs += v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return pt, bs / len(vals)


def set_stat(sets, arm, group, what, B, name, filt=None):
    """controls: mean over sets (C0, C1 of a family; C2b of a model); bootstrap over sets."""
    v = []
    for s in sets.values():
        if s["arm"] != arm or (s["family"] if arm in ("C0", "C1") else s["model"]) != group or (filt is not None and not filt(s)):
            continue
        if what[0] == "level":
            c = s["cat"].get(what[2])
            if c is not None:
                v.append(float(IND[what[1]](c)))
        else:
            a, b = s["cat"].get(W60), s["cat"].get(W8)
            if a is not None and b is not None:
                v.append(float(IND[what[1]](a)) - float(IND[what[1]](b)))
    if not v:
        return dict(n=0, point=None, ci95=[None, None]), np.full(B, np.nan)
    v = np.array(v); rng = np.random.default_rng(seed(name)); bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return dict(n=len(v), point=float(v.mean()), ci95=ci(bs)), bs


def verdict4(r, c, d, bound=BOUND):
    """3t's four verdicts, in order. r, c, d: 95 % intervals of the poles' rise, C0's rise and their difference."""
    if None in r:
        return "pending"
    if r[0] > 0 and d[0] is not None and d[0] > 0:
        return "more context reveals more jobs"
    if r[0] > 0 and c[0] is not None and c[0] > 0 and d[0] is not None and d[0] <= 0 <= d[1]:
        return "labeller behaviour"
    if -bound <= r[0] and r[1] <= bound:
        return f"no effect larger than {bound:.2f}"
    return "not resolved"


def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); xc = x - x.mean(); return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def slope_rule(models, pts, boots, words, bound=BOUND):
    """S1 / S2 rule: direction only if the interval excludes 0 and all leave-one-model-out slopes share its sign; else the bound."""
    x = np.log10([PARAMS[m] for m in models]); y = np.array(pts); Y = np.stack(boots, 1)  # (B, k)
    ok = np.all(np.isfinite(Y), 1); bs = np.array([slope(x, Y[i]) for i in np.flatnonzero(ok)]); s = slope(x, y); iv = ci(bs)
    loo = []
    for j, m in enumerate(models):
        k = [i for i in range(len(models)) if i != j]; lb = np.array([slope(x[k], Y[i, k]) for i in np.flatnonzero(ok)])
        loo.append(dict(left_out=m, slope=slope(x[k], y[k]), ci95=ci(lb)))
    if None in iv:
        v = "pending"
    elif iv[0] > 0 and all(l["slope"] > 0 for l in loo):
        v = words[0]
    elif iv[1] < 0 and all(l["slope"] < 0 for l in loo):
        v = words[1]
    elif -bound <= iv[0] and iv[1] <= bound:
        v = f"no trend larger than {bound:.2f} per tenfold"
    else:
        v = "not resolved"
    excl = None if None in iv else (iv[0] > 0 or iv[1] < 0)
    return dict(slope_per_tenfold=s, ci95=iv, interval_excludes_0=excl, leave_one_out=loo, log10_params=x.tolist(), points=dict(zip(models, y.tolist())), verdict=v)


def score(key, L, B=2000):
    sets, miss = build(key, L); models = sorted({s["model"] for s in sets.values() if s["arm"] == "A"}); out = dict(boot=B, bound=BOUND)
    M = {}
    for m in models:  # per model: levels at both windows and the paired changes
        r = dict(n_poles=sum(1 for s in sets.values() if s["model"] == m and s["arm"] == "A"))
        r["n_by_bin"] = dict(Counter(str(s["dbin"]) for s in sets.values() if s["model"] == m and s["arm"] == "A"))
        r["missing"] = {w: miss.get((m, "A", w), 0) for w in (W8, W60)}
        r["n_paired"] = sum(1 for s in sets.values() if s["model"] == m and s["arm"] == "A" and W8 in s["cat"] and W60 in s["cat"])
        for w in (W8, W60):
            r[f"categories_{w}"] = dict(Counter(s["cat"][w] for s in sets.values() if s["model"] == m and s["arm"] == "A" and w in s["cat"]))
        bs = {}
        for nm, what in (("one_6008", ("level", "one", W60)), ("one_88", ("level", "one", W8)), ("multi_6008", ("level", "multi", W60)),
                         ("multi_88", ("level", "multi", W8)), ("multi_change", ("change", "multi")), ("one_change", ("change", "one")), ("nu_change", ("change", "nu"))):
            pt, b = model_stat(pole_values(sets, m, what, paired=what[0] == "change"), B, f"3u/{m}/{nm}"); r[nm] = dict(point=pt, ci95=ci(b)); bs[nm] = b
        for tag, f in (("reaches60", lambda s: s["reaches60"]), ("below60", lambda s: not s["reaches60"])):
            pt, b = model_stat(pole_values(sets, m, ("change", "multi"), True, f), B, f"3u/{m}/multi_change/{tag}"); bs[f"multi_change_{tag}"] = b
            r[f"multi_change_{tag}"] = dict(point=pt, ci95=ci(b), n=sum(len(v) for v in pole_values(sets, m, ("change", "multi"), True, f).values()))
        C2 = {}
        for w in (W8, W60):
            C2[w], _ = set_stat(sets, "C2b", m, ("level", "multi", w), B, f"3u/{m}/C2b/{w}")
        r["C2b_multi_job"] = C2; M[m] = (r, bs)
    out["models"] = {m: r for m, (r, _) in M.items()}
    # S0 per family
    S0 = {}
    for fam, fm in S0_MODELS.items():
        fm = [m for m in fm if m in M]
        if not fm:
            continue
        res = dict(models=fm)
        for tag, key_, filt in (("all", "multi_change", None), ("reaches60", "multi_change_reaches60", lambda s: s["reaches60"]),
                                ("below60", "multi_change_below60", lambda s: not s["reaches60"])):
            pts = [M[m][0][key_]["point"] for m in fm]
            if any(p is None for p in pts):
                res[tag] = dict(status="a model has no paired poles in this split"); continue
            rise = float(np.mean(pts)); rb = np.mean([M[m][1][key_] for m in fm], 0)
            c0, c0b = set_stat(sets, "C0", fam, ("change", "multi"), B, f"3u/{fam}/C0/multi_change/{tag}", filt)
            d = rb - c0b; e = dict(poles_rise=dict(point=rise, ci95=ci(rb)), C0_rise=c0, difference=dict(point=None if c0["point"] is None else rise - c0["point"], ci95=ci(d)))
            e["verdict"] = verdict4(e["poles_rise"]["ci95"], c0["ci95"], e["difference"]["ci95"]) if tag == "all" else "descriptive (split, review B-6)"
            res[tag] = e
        res["verdict"] = res["all"].get("verdict") if isinstance(res.get("all"), dict) else None
        for nm in ("one_change", "nu_change"):  # 3t beside
            res[f"poles_{nm}"] = dict(point=float(np.mean([M[m][0][nm]["point"] for m in fm])), ci95=ci(np.mean([M[m][1][nm] for m in fm], 0)))
            res[f"C0_{nm}"], _ = set_stat(sets, "C0", fam, ("change", nm.split("_")[0]), B, f"3u/{fam}/C0/{nm}")
        res["C1_not_understood"] = {w: set_stat(sets, "C1", fam, ("level", "nu", w), B, f"3u/{fam}/C1/nu/{w}")[0] for w in (W8, W60)}
        res["C1_not_understood_change"], _ = set_stat(sets, "C1", fam, ("change", "nu"), B, f"3u/{fam}/C1/nu_change")
        res["C0_multi_job"] = {w: set_stat(sets, "C0", fam, ("level", "multi", w), B, f"3u/{fam}/C0/multi/{w}")[0] for w in (W8, W60)}
        res["per_model_rise"] = {m: M[m][0]["multi_change"] for m in fm}
        S0[fam] = res
    out["S0"] = S0
    lad = [m for m in LADDER if m in M]
    if len(lad) == len(LADDER):
        out["S1"] = slope_rule(lad, [M[m][0]["one_6008"]["point"] for m in lad], [M[m][1]["one_6008"] for m in lad], ("cleaner with scale", "less clean with scale"))
        out["S2"] = slope_rule(lad, [M[m][0]["multi_change"]["point"] for m in lad], [M[m][1]["multi_change"] for m in lad],
                               ("8-to-60 multi-job change larger with scale", "8-to-60 multi-job change smaller with scale"))
        out["S2"]["role"] = "secondary"
        out["S2_split"] = {}
        for tag in ("reaches60", "below60"):
            pts = [M[m][0][f"multi_change_{tag}"]["point"] for m in lad]
            if None not in pts:
                r_ = slope_rule(lad, pts, [M[m][1][f"multi_change_{tag}"] for m in lad], ("larger with scale", "smaller with scale"))
                r_["verdict"] = "descriptive (split, review B-6): " + r_["verdict"]; out["S2_split"][tag] = r_
    else:
        out["S1"] = out["S2"] = dict(status=f"pending: ladder models with labels {len(lad)} of 5")

    def diff(a, b, nm):
        if a not in M or b not in M:
            return dict(status="pending")
        pa, pb = M[a][0][nm]["point"], M[b][0][nm]["point"]
        return dict(minuend=a, subtrahend=b, point=None if None in (pa, pb) else pa - pb, ci95=ci(M[a][1][nm] - M[b][1][nm]))
    out["S3"] = dict(role="descriptive; no 'cleaner' wording (the routed cut sits deeper in a unit's active tokens than the dense cut; review B-1, 3e)",
                     moe_3b_minus_1b=diff(G_MOE[1], G_MOE[0], "one_6008"), dense_8b_minus_2b=diff(G_DENSE[1], G_DENSE[0], "one_6008"),
                     shares_6008={m: M[m][0]["one_6008"] for m in G_MOE + G_DENSE if m in M})
    out["beside"] = dict(base14_vs_post14=dict(one_6008_post_minus_base=diff("Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base", "one_6008"),
                                               multi_change_post_minus_base=diff("Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base", "multi_change")))
    if "Qwen/Qwen3-32B" in M:
        q = M["Qwen/Qwen3-32B"][0]; c0, c0b = set_stat(sets, "C0", "qwen3", ("change", "multi"), B, "3u/qwen3/C0/multi_change/all")
        out["beside"]["Qwen3-32B"] = dict(note="60/8 labels are the production labels (reused, disclosed); bf16 and post-trained; not in S0-S2",
                                          one_6008=q["one_6008"], one_88=q["one_88"], multi_change=q["multi_change"], n_paired=q["n_paired"],
                                          multi_change_minus_qwen3_C0=dict(point=None if c0["point"] is None or q["multi_change"]["point"] is None
                                                                           else q["multi_change"]["point"] - c0["point"], ci95=ci(M["Qwen/Qwen3-32B"][1]["multi_change"] - c0b)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--labels", action="append", required=True)
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--out")
    a = ap.parse_args(); r = score(load_key(a.key), load_labels(a.labels), a.boot)
    s = json.dumps(r, indent=1, default=float)
    if a.out:
        open(a.out, "w").write(s)
    print(json.dumps(dict(S0={k: v.get("verdict") for k, v in r["S0"].items()}, S1=r["S1"].get("verdict"), S2=r["S2"].get("verdict")), indent=1))


if __name__ == "__main__":
    main()
