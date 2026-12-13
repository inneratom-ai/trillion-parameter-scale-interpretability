"""Scorer skeleton for Addendum 3w (the study plan). Code only; no rule is set here. Tested on synthetic fake labels only
(tests/test_w3.py); it has never read a 3w label.

python score_3w.py --key production/w3/key_w3.csv --cov production/w3/covariates_w3.csv --labels LABELS.jsonl [--labels ...]
                   [--boot 2000] [--out OUT.json] [--registered]
Refuses any labels file named labels_prod-W3* unless --registered is given (3w must be registered before a real label is read).

Inputs: the builder's key (one row per item: item id, phase, set name, model, arm A / C0 / C2b, depth third dbin) and covariates
(one row per arm-A pole: third, layer, pole size and share, both_eligible, dominant, token class); the collector's labels files (only
valid items count; a later valid record replaces an earlier invalid one). Category: ls_rules.category (3j C as amended by 3l item 3);
one-job = "one main job"; multi-job = "two related" or "two or more unrelated".

Conventions (3u): intervals are two-sided 95 % (2.5th and 97.5th percentiles) of a pole bootstrap, poles resampled within each model's
depth third (one pole per neuron, so pole = neuron), 2,000 resamples, seeds default_rng([4000, crc32(name)]) per quantity. A third's
share is the mean over its poles with a valid label. D = deep-third share minus shallow-third share (thirds 2 and 0).
- H1 (primary): D of the one-job share in gemma-3-12b-pt. In order, the first that holds: "gemma-3-12b falls with depth" if the
  interval lies below 0; "no depth effect larger than 0.15" if it lies within [-0.15, 0.15]; else "not resolved".
  Beside: every other model's D (same reading, descriptive), and the equal-weight average of the four fp32 models' D with the same
  reading at 0.10. gemma-3-27b-pt (bf16) is reported beside only, never in a verdict or an average.
- H2 (secondary): the OLS slope of the four fp32 models' D on log10 non-embedding parameters (labelfree res/params.json); bootstrap
  slopes from the per-model bootstrap arrays. "Steeper with size" if the interval lies below 0 and every leave-one-model-out slope is
  negative; else "no interaction larger than 0.10 per tenfold" if the interval lies within [-0.10, 0.10]; else "not resolved".
  Beside: the slopes of the shallow-third and of the deep-third shares alone.
- Set-rule check: Qwen3.6-27B's D. Interval below 0: "the earlier miss was the set rule"; within [-0.15, 0.15]: "the model"; else
  "not resolved". Does not bear on the Gemma verdicts.
- Beside, descriptive: (a) D of the multi-job, two-or-more-unrelated, two-related and not-understood shares; (c) the token-determined
  share by third (from the covariates), the one-job share by class and third, and D at a fixed class mix (each class's D weighted by
  the model's pooled shallow + deep class proportions; bootstrap within (third, class) cells); (d) sidedness: one-job share of
  one-pole vs two-pole neurons' poles, dominant vs minor within two-pole neurons, the linear-probability slope on the continuous pole
  share, the two-pole share by third, and D at a fixed sidedness mix; C2b's multi-job and one-job shares by third (12b: deep minus
  shallow, set bootstrap within thirds, the labeller-drift check); C0's shares; counts and missing labels.
"""
import argparse, csv, json, os, sys, zlib
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_rules import category, MULTI

PARAMS = {"google/gemma-3-270m": 100326016, "google/gemma-3-1b-pt": 697896064, "google/gemma-3-4b-pt": 3209010688,
          "google/gemma-3-12b-pt": 10759155456, "google/gemma-3-27b-pt": 25599716096}  # labelfree res/params.json (lf_params.py)
FP32 = ["google/gemma-3-270m", "google/gemma-3-1b-pt", "google/gemma-3-4b-pt", "google/gemma-3-12b-pt"]
PRIMARY = "google/gemma-3-12b-pt"; BESIDE = "google/gemma-3-27b-pt"; QSET = "Qwen/Qwen3.6-27B"
B_H1, B_AVG, B_H2 = 0.15, 0.10, 0.10
IND = {"one": lambda c: c == "one_main_job", "multi": lambda c: c in MULTI, "unrel": lambda c: c == "two_or_more_unrelated",
       "rel": lambda c: c == "two_related", "nu": lambda c: c == "not_understood"}


def seed(name):
    return [4000, zlib.crc32(name.encode())]


def pct(x, q):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.percentile(x, q)) if len(x) else None


def ci(x):
    return [pct(x, 2.5), pct(x, 97.5)]


def load_labels(paths, registered=False):
    L = {}
    for p in paths:
        if os.path.basename(p).startswith("labels_prod-W3") and not registered:
            sys.exit(f"refused: {p} is a 3w label file; pass --registered only after 3w is registered")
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
        r["n"] = int(r["n"]); r["dbin"] = int(r["dbin"])
    return rows


def load_cov(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out[r["set_name"]] = dict(dbin=int(r["dbin"]), layer=int(r["layer"]), pole_share=float(r["pole_share"]), both=r["both_eligible"] in ("True", "1", "true"),
                                  dominant=r["dominant"], token_class=r["token_class"], n_strong_pole=int(r["n_strong_pole"]))
    return out


def build(key, L, cov):
    """sets {name: dict(model, arm, dbin, cat, cov)}; missing counts per (phase, model, arm)."""
    sets, miss = {}, Counter()
    for r in key:
        lab = L.get(r["item_id"]); c = category(lab, r["n"])[0] if lab is not None else None
        if c is None:
            miss[(r["phase"], r["model"], r["arm"])] += 1
        sets[r["set_name"]] = dict(model=r["model"], arm=r["arm"], dbin=r["dbin"], phase=r["phase"], cat=c, cov=cov.get(r["set_name"]))
        if r["arm"] == "A":
            assert r["set_name"] in cov, f"no covariates for {r['set_name']}"
            assert cov[r["set_name"]]["dbin"] == r["dbin"], r["set_name"]
    return sets, miss


def vals(sets, model, ind, arm="A", filt=None):
    """{third: array of 0/1} over labelled sets of the model and arm."""
    by = defaultdict(list)
    for s in sets.values():
        if s["model"] == model and s["arm"] == arm and s["cat"] is not None and (filt is None or filt(s)):
            by[s["dbin"]].append(float(IND[ind](s["cat"])))
    return {b: np.array(v) for b, v in by.items()}


def boot_mean(v, B, name):
    if v is None or len(v) == 0:
        return None, np.full(B, np.nan)
    rng = np.random.default_rng(seed(name)); return float(v.mean()), v[rng.integers(0, len(v), (B, len(v)))].mean(1)


def third_stats(V, B, name):
    """per-third share and bootstrap array."""
    return {b: boot_mean(V.get(b), B, f"{name}/t{b}") for b in (0, 1, 2)}


def dstat(T):
    """D = deep minus shallow from third_stats."""
    (p0, b0), (p2, b2) = T[0], T[2]
    return (None if None in (p0, p2) else p2 - p0), b2 - b0


def iv_dict(pt, bs):
    return dict(point=pt, ci95=ci(bs))


def read_depth(iv, bound, below, within):
    """first that holds: interval below 0; within +-bound; else not resolved."""
    if None in iv:
        return "pending"
    if iv[1] < 0:
        return below
    if -bound <= iv[0] and iv[1] <= bound:
        return within
    return "not resolved"


def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); xc = x - x.mean(); return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def h2_rule(models, pts, boots, bound=B_H2):
    x = np.log10([PARAMS[m] for m in models]); y = np.array(pts, float); Y = np.stack(boots, 1)
    ok = np.all(np.isfinite(Y), 1); bs = np.array([slope(x, Y[i]) for i in np.flatnonzero(ok)]); s = slope(x, y); iv = ci(bs)
    loo = []
    for j, m in enumerate(models):
        k = [i for i in range(len(models)) if i != j]
        loo.append(dict(left_out=m, slope=slope(x[k], y[k]), ci95=ci(np.array([slope(x[k], Y[i, k]) for i in np.flatnonzero(ok)]))))
    if None in iv:
        v = "pending"
    elif iv[1] < 0 and all(l["slope"] < 0 for l in loo):
        v = "steeper with size"
    elif -bound <= iv[0] and iv[1] <= bound:
        v = f"no interaction larger than {bound:.2f} per tenfold"
    else:
        v = "not resolved"
    return dict(slope_per_tenfold=s, ci95=iv, leave_one_out=loo, log10_params=x.tolist(), points=dict(zip(models, y.tolist())), verdict=v)


def plain_slope(models, pts, boots):
    x = np.log10([PARAMS[m] for m in models]); Y = np.stack(boots, 1); ok = np.all(np.isfinite(Y), 1)
    return dict(slope_per_tenfold=slope(x, pts), ci95=ci(np.array([slope(x, Y[i]) for i in np.flatnonzero(ok)])), points=dict(zip(models, pts)))


def mix_D(sets, model, key_fn, B, name):
    """D at a fixed mix: sum over classes of w_c x (deep share_c - shallow share_c), w_c = the class's share of the model's labelled
    shallow + deep poles; bootstrap within (third, class) cells. Classes with no labelled pole in either third are dropped and counted."""
    cells = defaultdict(list)
    for s in sets.values():
        if s["model"] == model and s["arm"] == "A" and s["cat"] is not None and s["dbin"] in (0, 2):
            cells[(s["dbin"], key_fn(s))].append(float(IND["one"](s["cat"])))
    classes = sorted({c for _, c in cells}, key=str); keep = [c for c in classes if cells.get((0, c)) and cells.get((2, c))]
    if not keep:
        return dict(status="no class present in both thirds")
    n = {c: len(cells[(0, c)]) + len(cells[(2, c)]) for c in keep}; tot = sum(n.values()); w = {c: n[c] / tot for c in keep}
    pt = 0.0; bs = np.zeros(B)
    for c in keep:
        for t, sg in ((2, 1), (0, -1)):
            p, b = boot_mean(np.array(cells[(t, c)]), B, f"{name}/{c}/t{t}"); pt += sg * w[c] * p; bs += sg * w[c] * b
    return dict(point=pt, ci95=ci(bs), weights={str(c): w[c] for c in keep}, dropped=[str(c) for c in classes if c not in keep],
                cell_n={f"t{t}|{c}": len(v) for (t, c), v in cells.items()})


def score(key, L, cov, B=2000):
    sets, miss = build(key, L, cov); out = dict(boot=B, bounds=dict(H1=B_H1, average=B_AVG, H2=B_H2))
    models = sorted({s["model"] for s in sets.values() if s["arm"] == "A"})
    M = {}
    for m in models:
        r = dict(n_poles={str(b): sum(1 for s in sets.values() if s["model"] == m and s["arm"] == "A" and s["dbin"] == b) for b in (0, 1, 2)},
                 n_labelled={str(b): sum(1 for s in sets.values() if s["model"] == m and s["arm"] == "A" and s["dbin"] == b and s["cat"]) for b in (0, 1, 2)},
                 categories=dict(Counter(s["cat"] for s in sets.values() if s["model"] == m and s["arm"] == "A" and s["cat"])))
        bs = {}
        for ind in IND:
            T = third_stats(vals(sets, m, ind), B, f"3w/{m}/{ind}"); pt, d = dstat(T)
            r[f"{ind}_by_third"] = {str(b): iv_dict(*T[b]) for b in (0, 1, 2)}; r[f"{ind}_D"] = iv_dict(pt, d); bs[ind] = (T, pt, d)
        M[m] = (r, bs)
    out["models"] = {m: r for m, (r, _) in M.items()}
    # H1
    if PRIMARY in M:
        _, pt, d = M[PRIMARY][1]["one"]; h = iv_dict(pt, d)
        h["verdict"] = read_depth(h["ci95"], B_H1, "gemma-3-12b falls with depth", f"no depth effect larger than {B_H1:.2f}")
        out["H1"] = dict(model=PRIMARY, **h)
    else:
        out["H1"] = dict(status="pending: no 12b labels")
    out["H1_beside"] = {}
    for m in models:
        if m == PRIMARY or m == QSET:
            continue
        _, pt, d = M[m][1]["one"]; h = iv_dict(pt, d)
        h["reading"] = "descriptive: " + read_depth(h["ci95"], B_H1, "falls with depth", f"no depth effect larger than {B_H1:.2f}")
        if m == BESIDE:
            h["note"] = "bf16, beside only (labelfree I-2 failed on this upload); never in a verdict or an average"
        out["H1_beside"][m] = h
    fp = [m for m in FP32 if m in M]
    if len(fp) == len(FP32):
        pts = [M[m][1]["one"][1] for m in fp]
        avg = None if None in pts else float(np.mean(pts)); ab = np.mean([M[m][1]["one"][2] for m in fp], 0)
        a = iv_dict(avg, ab); a["reading"] = read_depth(a["ci95"], B_AVG, "the four fp32 models fall with depth (average)", f"no depth effect larger than {B_AVG:.2f} (average)")
        out["H1_beside"]["four_model_average"] = a
        out["H2"] = h2_rule(fp, pts, [M[m][1]["one"][2] for m in fp]); out["H2"]["role"] = "secondary"
        out["H2_beside"] = {f"third_{b}_share_slope": plain_slope(fp, [M[m][1]["one"][0][b][0] for m in fp], [M[m][1]["one"][0][b][1] for m in fp]) for b in (0, 2)}
    else:
        out["H2"] = dict(status=f"pending: fp32 models with labels {len(fp)} of 4")
    # set-rule check
    if QSET in M:
        _, pt, d = M[QSET][1]["one"]; h = iv_dict(pt, d)
        h["reading"] = read_depth(h["ci95"], B_H1, "the earlier miss was the set rule", "the model"); h["note"] = "bf16 upload (disclosed); does not bear on the Gemma verdicts"
        out["set_rule_check"] = dict(model=QSET, **h)
    # (a) split of the depth change
    out["beside_a_split"] = {m: {ind: M[m][0][f"{ind}_D"] for ind in ("multi", "unrel", "rel", "nu")} for m in models}
    if len(fp) == len(FP32):
        out["beside_a_split"]["four_model_average"] = {ind: iv_dict(None if None in [M[m][1][ind][1] for m in fp] else float(np.mean([M[m][1][ind][1] for m in fp])),
                                                                     np.mean([M[m][1][ind][2] for m in fp], 0)) for ind in ("multi", "unrel", "rel", "nu")}
    # (c) token class
    C = {}
    for m in models:
        poles = [s for s in sets.values() if s["model"] == m and s["arm"] == "A"]
        r = dict(token_determined_share_by_third={str(b): (float(np.mean([s["cov"]["token_class"] == "token_determined" for s in poles if s["dbin"] == b]))
                                                         if any(s["dbin"] == b for s in poles) else None) for b in (0, 1, 2)},
                 class_counts_by_third={str(b): dict(Counter(s["cov"]["token_class"] for s in poles if s["dbin"] == b)) for b in (0, 1, 2)})
        r["one_job_by_class_and_third"] = {}
        for cl in ("token_determined", "context", "too_few_heldout_rows"):
            V = vals(sets, m, "one", filt=lambda s, cl=cl: s["cov"]["token_class"] == cl)
            r["one_job_by_class_and_third"][cl] = {str(b): dict(n=len(V.get(b, [])), **iv_dict(*boot_mean(V.get(b), B, f"3w/{m}/tok/{cl}/t{b}"))) for b in (0, 1, 2)}
        r["D_fixed_class_mix"] = mix_D(sets, m, lambda s: s["cov"]["token_class"], B, f"3w/{m}/mixD/tok")
        C[m] = r
    out["beside_c_token_class"] = C
    # (d) sidedness
    Dd = {}
    for m in models:
        poles = [s for s in sets.values() if s["model"] == m and s["arm"] == "A"]; lab = [s for s in poles if s["cat"] is not None]
        r = dict(two_pole_share_by_third={str(b): (float(np.mean([s["cov"]["both"] for s in poles if s["dbin"] == b])) if any(s["dbin"] == b for s in poles) else None)
                                          for b in (0, 1, 2)})
        for tag, f in (("one_pole_neurons", lambda s: not s["cov"]["both"]), ("two_pole_neurons", lambda s: s["cov"]["both"]),
                       ("dominant_within_two_pole", lambda s: s["cov"]["both"] and s["cov"]["dominant"] == "1"),
                       ("minor_within_two_pole", lambda s: s["cov"]["both"] and s["cov"]["dominant"] == "0")):
            v = np.array([float(IND["one"](s["cat"])) for s in lab if f(s)]); p, b = boot_mean(v, B, f"3w/{m}/side/{tag}"); r[tag] = dict(n=len(v), point=p, ci95=ci(b)); r[f"_{tag}"] = b
        r["two_minus_one_pole"] = iv_dict(None if None in (r["two_pole_neurons"]["point"], r["one_pole_neurons"]["point"]) else r["two_pole_neurons"]["point"] - r["one_pole_neurons"]["point"],
                                          r.pop("_two_pole_neurons") - r.pop("_one_pole_neurons"))
        r["dominant_minus_minor"] = iv_dict(None if None in (r["dominant_within_two_pole"]["point"], r["minor_within_two_pole"]["point"]) else
                                            r["dominant_within_two_pole"]["point"] - r["minor_within_two_pole"]["point"], r.pop("_dominant_within_two_pole") - r.pop("_minor_within_two_pole"))
        if len(lab) > 2:
            x = np.array([s["cov"]["pole_share"] for s in lab]); y = np.array([float(IND["one"](s["cat"])) for s in lab]); rng = np.random.default_rng(seed(f"3w/{m}/side/share_slope"))
            bsl = []
            for _ in range(B):
                i = rng.integers(0, len(x), len(x))
                bsl.append(slope(x[i], y[i]) if np.ptp(x[i]) > 0 else np.nan)
            r["one_job_lpm_slope_on_pole_share"] = dict(slope=slope(x, y) if np.ptp(x) > 0 else None, ci95=ci(bsl), n=len(x))
        r["D_fixed_sidedness_mix"] = mix_D(sets, m, lambda s: bool(s["cov"]["both"]), B, f"3w/{m}/mixD/side")
        Dd[m] = r
    out["beside_d_sidedness"] = Dd
    # controls
    C2 = {}
    for m in sorted({s["model"] for s in sets.values() if s["arm"] == "C2b"}):
        r = {}
        for ind in ("multi", "one"):
            T = third_stats(vals(sets, m, ind, arm="C2b"), B, f"3w/{m}/C2b/{ind}"); pt, d = dstat(T)
            r[f"{ind}_by_third"] = {str(b): dict(n=len(vals(sets, m, ind, arm="C2b").get(b, [])), **iv_dict(*T[b])) for b in (0, 1, 2)}; r[f"{ind}_D"] = iv_dict(pt, d)
        C2[m] = r
    out["C2b"] = C2
    c0 = [s for s in sets.values() if s["arm"] == "C0" and s["cat"] is not None]
    out["C0"] = {ind: dict(n=len(c0), **iv_dict(*boot_mean(np.array([float(IND[ind](s["cat"])) for s in c0]), B, f"3w/C0/{ind}"))) for ind in ("one", "multi", "nu")}
    out["missing"] = {f"{p}|{m}|{a}": n for (p, m, a), n in sorted(miss.items())}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--cov", required=True)
    ap.add_argument("--labels", action="append", required=True); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--out")
    ap.add_argument("--registered", action="store_true", help="allow labels_prod-W3* files (only after 3w is registered)")
    a = ap.parse_args(); r = score(load_key(a.key), load_labels(a.labels, a.registered), load_cov(a.cov), a.boot)
    s = json.dumps(r, indent=1, default=float)
    if a.out:
        open(a.out, "w").write(s)
    print(json.dumps(dict(H1=r["H1"].get("verdict"), H2=r["H2"].get("verdict"), set_rule=r.get("set_rule_check", {}).get("reading")), indent=1))


if __name__ == "__main__":
    main()
