"""Addendum 3zc scorer: the instrument's floor (null N, shuffled neuron S0-S2) and the depth-matched positive control (TR, TD0-TD2,
TA0-TA2) for the Qwen3-32B cut-depth study 3z, read against 3z's own labels.

python score_3zc.py --registered     -> production/z3c/score_3zc.json and SCORE_3ZC.md

Per set: ls_rules.category() (registered) grouped as one job / multi-job (two_or_more_unrelated, two_related) / not understood, and the
gate-free one-job rule of the review (A1): more than half in the largest job, at most half "unclear", no unrelated job with 2 or more
contexts, whatever `coherence` says.
Intervals: 95 % percentile bootstrap, 2,000 resamples, seeds default_rng([4000, crc32(name)]).
  N, TR       sets resampled.
  S, TD, TA   neurons resampled (one pool, not within thirds), each with all its sets in all three cuts of that arm; paired contrasts
              with 3z use the same neuron draws for the pole's 3z labels.
  3z levels   score_3z's scheme: neurons within depth thirds, poles equal weight per third, C2b attached to the base neuron.
  Two-source contrasts (3z minus N; the corrected reading) combine independent bootstraps draw by draw.
Readings (registered in Addendum 3zc):
  A2 (primary): F2 = p_K2 - n_N, the 3z top-5 % one-job share (equal weight per third) minus the null one-job rate: above / below /
      not distinguishable from the null floor. Beside it: F0, F1, the gate-free F, and G_k = p_Kk - s_k on the 50 S poles.
  A3 (primary): Cd = pi_K2 - pi_K0 with pi_k = (p_Kk - f_k) / (t_k - f_k), t_k the TA_k one-job rate, f_k 3z's C2b_Kk rate: "the fall
      survives a depth-matched t" if its interval lies below 0, "a fall in t can account for the fall" if it includes 0, "rises" if
      above. Beside it: dt_A = t_TA2 - t_TA0 read against +-0.15, the same with TD, and pi with 3z's C0 t.
"""
import argparse, csv, json, os, sys, zlib
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_rules import category
import score_3z as S3

HERE = os.path.dirname(os.path.abspath(__file__)); ZC = f"{HERE}/production/z3c"; Z3 = f"{HERE}/production/z3"
B_DEF = 2000; T_BOUND = 0.15; CUTS = ("K0", "K1", "K2"); QUAL = "on Qwen3-32B, on the labeller's scale"
NAMED = dict(QUOTE=r"quot", PAREN=r"parenthe|bracket", SPLIT=r"subword|word[- ]internal|fragment|piece|split|middle of|continuation|inside (a|the) word|within (a|the) word|suffix",
             DATE=r"\bdate|calendar|month")


def seed(name):
    return [4000, zlib.crc32(name.encode())]


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


def grp(lab):
    c = category(lab, len(lab["assign"]))[0]; return "one" if c == "one_main_job" else ("NU" if c == "not_understood" else "multi")


def gatefree(lab):
    a = lab["assign"]; n = len(a); cnt = Counter(x for x in a if x != "unclear"); largest = max(cnt.values()) if cnt else 0
    unrel = [j for j, jb in enumerate(lab["jobs"], 1) if jb["relation"] == "unrelated"]
    return int(sum(x == "unclear" for x in a) <= n / 2 and largest > n / 2 and not any(cnt.get(j, 0) >= 2 for j in unrel))


def feats(lab):
    a = lab["assign"]; n = len(a); cnt = Counter(x for x in a if x != "unclear"); g = grp(lab)
    return dict(one=int(g == "one"), multi=int(g == "multi"), NU=int(g == "NU"), gf=gatefree(lab), none=int(lab["coherence"] == "none"),
                coherent=int(lab["coherence"] == "coherent"), largest=(max(cnt.values()) if cnt else 0) / n, unclear=sum(x == "unclear" for x in a) / n)


FE = ("one", "multi", "NU", "gf", "none", "coherent", "largest", "unclear")


def setboot(vals, B, name):
    v = np.asarray(vals, float); idx = np.random.default_rng(seed(name)).integers(0, len(v), (B, len(v))); return v[idx].mean(1)


def neuronboot(per, B, name):
    """per: {col: list of value vectors (one per set)} -> (point, (B, k) draws) of the plain mean over sets, neurons resampled."""
    cols = sorted(per); S = np.array([np.sum(per[c], 0) for c in cols], float); N = np.array([len(per[c]) for c in cols], float)
    idx = np.random.default_rng(seed(name)).integers(0, len(cols), (B, len(cols)))
    return S.sum(0) / N.sum(), S[idx].sum(1) / N[idx].sum(1)[:, None]


def read_floor(iv, what):
    if None in iv:
        return "pending"
    return f"above the {what} floor" if iv[0] > 0 else (f"below the {what} floor" if iv[1] < 0 else f"not distinguishable from the {what} floor")


def read_t(iv):
    if None in iv:
        return "pending"
    if iv[1] < 0:
        return "t falls with depth"
    if iv[0] > 0:
        return "t rises with depth"
    return f"no change in t larger than {T_BOUND}" if -T_BOUND <= iv[0] and iv[1] <= T_BOUND else "not resolved"


def read_cd(iv):
    if None in iv:
        return "not estimable"
    return ("the fall survives a depth-matched t" if iv[1] < 0 else ("the corrected share rises" if iv[0] > 0 else "a fall in t can account for the fall"))


def kappa(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def z3_block(L3, key3, B):
    """3z levels per cut (equal weight per third) and C2b rates, registered and gate-free, with score_3z's neuron draws."""
    poles = defaultdict(dict); c2b = defaultdict(list); neurons = set(); out = dict(point={}, boot={})
    for r in key3:
        lab = L3.get(r["item_id"])
        if lab is None:
            continue
        if r["arm"] in CUTS:
            poles[r["arm"]][(int(r["col"]), r["pole"])] = (int(r["dbin"]), feats(lab)); neurons.add((int(r["col"]), int(r["dbin"])))
        elif r["arm"].startswith("C2b_"):
            c2b[r["arm"][4:]].append((int(r["col"]), feats(lab)))
    D = S3.Draws(sorted(neurons), B, "3zc/z3"); per_pole = {}
    for k in CUTS:
        for m in ("one", "gf"):
            pl = [(c, b, f[m]) for (c, _), (b, f) in poles[k].items()]
            out["point"][f"p_{k}_{m}"] = S3.gshare_from(pl); out["boot"][f"p_{k}_{m}"] = S3.gshare_boot(pl, D)
            st = [(c, f[m]) for c, f in c2b[k]]
            out["point"][f"f_{k}_{m}"] = float(np.mean([v for _, v in st])); out["boot"][f"f_{k}_{m}"] = S3.mean_boot_attached(st, D, k)
        per_pole[k] = {pk: f for pk, (b, f) in poles[k].items()}
    return out, per_pole


def run(Lzc, keyzc, L3, key3, B=B_DEF, t_c0=None):
    res = dict(study="3zc", boot=dict(B=B, ci="95 % percentile"), qual=QUAL, arms={}, readings={}, descriptive={})
    sets = defaultdict(list); missing = Counter()
    for r in keyzc:
        lab = Lzc.get(r["item_id"])
        if lab is None:
            missing[r["cond"]] += 1; continue
        sets[r["cond"]].append((r, feats(lab), lab))
    res["missing"] = dict(missing)
    z3, pp = z3_block(L3, key3, B)
    # per-condition rates
    boots = {}
    for cond in sorted(sets):
        rows = sets[cond]; F = np.array([[f[x] for x in FE] for _, f, _ in rows], float)
        if cond in ("N", "TR"):
            bs = np.stack([setboot(F[:, j], B, f"{cond}/{x}") for j, x in enumerate(FE)], 1); pt = F.mean(0)
        else:
            arm = cond[:-1]; per = defaultdict(list)
            for (r, f, _) in rows:
                per[int(r["col"])].append([f[x] for x in FE])
            pt, bs = neuronboot(per, B, f"{arm}/{cond}")
        boots[cond] = {x: bs[:, j] for j, x in enumerate(FE)}
        res["arms"][cond] = dict(n=len(rows), **{x: dict(pt=float(pt[j]), ci=ci(bs[:, j])) for j, x in enumerate(FE)})
        if cond.startswith("T"):
            res["arms"][cond]["by_rule"] = {}
            for rule in sorted(set(r["rule"] for r, _, _ in rows)):
                rr = [(f, lab) for r, f, lab in rows if r["rule"] == rule]
                import re
                res["arms"][cond]["by_rule"][rule] = dict(n=len(rr), one=float(np.mean([f["one"] for f, _ in rr])), gf=float(np.mean([f["gf"] for f, _ in rr])),
                                                          rule_named=float(np.mean([bool(re.search(NAMED[rule], lab["main"], re.I)) for _, lab in rr])))
    # paired neuron draws for the S and TA arms against the same poles' 3z labels
    def paired(arm):
        per = defaultdict(list); kap = {}
        for k, nm in enumerate(CUTS):
            for r, f, _ in sets.get(f"{arm}{k}", []):
                z = pp[nm].get((int(r["col"]), r["pole"]))
                if z is not None:
                    per[(int(r["col"]))].append(np.array([f["one"] * (k == 0), f["one"] * (k == 1), f["one"] * (k == 2), z["one"] * (k == 0), z["one"] * (k == 1),
                                                          z["one"] * (k == 2), f["gf"] * (k == 0), f["gf"] * (k == 1), f["gf"] * (k == 2), z["gf"] * (k == 0),
                                                          z["gf"] * (k == 1), z["gf"] * (k == 2), k == 0, k == 1, k == 2], float))
        if not per:
            return None
        cols = sorted(per); Sm = np.array([np.sum(per[c], 0) for c in cols]); idx = np.random.default_rng(seed(f"{arm}/paired")).integers(0, len(cols), (B, len(cols)))
        T = Sm[idx].sum(1); P = Sm.sum(0); out = {}
        for k, nm in enumerate(CUTS):
            n_pt, n_b = P[12 + k], T[:, 12 + k]
            for j, m in ((0, "one"), (6, "gf")):
                d_pt = (P[j + k] - P[j + 3 + k]) / n_pt; d_b = (T[:, j + k] - T[:, j + 3 + k]) / n_b
                out[f"{nm}_{m}"] = dict(arm=float(P[j + k] / n_pt), z3=float(P[j + 3 + k] / n_pt), z3_minus_arm=dict(pt=-d_pt, ci=ci(-d_b)))
            a_ = [f["one"] for r, f, _ in sets.get(f"{arm}{k}", []) if (int(r["col"]), r["pole"]) in pp[nm]]
            b_ = [pp[nm][(int(r["col"]), r["pole"])]["one"] for r, f, _ in sets.get(f"{arm}{k}", []) if (int(r["col"]), r["pole"]) in pp[nm]]
            # kappa with a neuron bootstrap over the same draws
            byc = defaultdict(list)
            for r, f, _ in sets.get(f"{arm}{k}", []):
                if (int(r["col"]), r["pole"]) in pp[nm]:
                    byc[int(r["col"])].append((f["one"], pp[nm][(int(r["col"]), r["pole"])]["one"]))
            kb = []
            for t in range(B):
                xs = [v for c in idx[t] for v in byc.get(cols[c], [])]
                kb.append(kappa([x for x, _ in xs], [y for _, y in xs]) if xs else np.nan)
            out[f"{nm}_kappa_one"] = dict(pt=kappa(a_, b_), ci=ci(kb), both_one=int(sum(x and y for x, y in zip(a_, b_))), n=len(a_))
        return out
    res["descriptive"]["S_vs_3z"] = paired("S"); res["descriptive"]["TA_vs_3z"] = paired("TA")
    # A2: 3z level minus the null rate (independent bootstraps, draw by draw)
    A2 = {}
    for k in CUTS:
        for m in ("one", "gf"):
            pt = z3["point"][f"p_{k}_{m}"] - res["arms"]["N"][m]["pt"]; bs = z3["boot"][f"p_{k}_{m}"] - boots["N"][m]
            A2[f"F_{k}_{m}"] = dict(z3=z3["point"][f"p_{k}_{m}"], null=res["arms"]["N"][m]["pt"], pt=pt, ci=ci(bs), reading=read_floor(ci(bs), "null"))
            if res["descriptive"]["S_vs_3z"]:
                g = res["descriptive"]["S_vs_3z"][f"{k}_{m}"]["z3_minus_arm"]; A2[f"G_{k}_{m}"] = dict(**g, reading=read_floor(g["ci"], "shuffled-neuron"))
    res["readings"]["A2_primary"] = dict(stat="F_K2_one", **A2["F_K2_one"], qual=QUAL); res["descriptive"]["A2_all"] = A2
    # A3: t per depth and the depth-matched corrected contrast
    A3 = {}
    for arm in ("TA", "TD"):
        for m in ("one", "gf"):
            per = defaultdict(list)
            for k in range(3):
                for r, f, _ in sets.get(f"{arm}{k}", []):
                    per[int(r["col"])].append([f[m] * (k == 0), f[m] * (k == 2), f[m] * (k == 1), k == 0, k == 2, k == 1])
            if not per:
                continue
            cols = sorted(per); Sm = np.array([np.sum(per[c], 0) for c in cols]); idx = np.random.default_rng(seed(f"{arm}/dt/{m}")).integers(0, len(cols), (B, len(cols)))
            T = Sm[idx].sum(1); P = Sm.sum(0)
            t0, t2, t1 = P[0] / P[3], P[1] / P[4], P[2] / P[5]; b0, b2, b1 = T[:, 0] / T[:, 3], T[:, 1] / T[:, 4], T[:, 2] / T[:, 5]
            A3[f"dt_{arm}_{m}"] = dict(t_K0=float(t0), t_K1=float(t1), t_K2=float(t2), K2_minus_K0=dict(pt=float(t2 - t0), ci=ci(b2 - b0), reading=read_t(ci(b2 - b0))),
                                      K1_minus_K0=dict(pt=float(t1 - t0), ci=ci(b1 - b0), reading=read_t(ci(b1 - b0))))
            tb = {"K0": b0, "K1": b1, "K2": b2}; tp = {"K0": t0, "K1": t1, "K2": t2}
            pis = {}
            for k in CUTS:
                p, f = z3["point"][f"p_{k}_{m}"], z3["point"][f"f_{k}_{m}"]; pb, fb = z3["boot"][f"p_{k}_{m}"], z3["boot"][f"f_{k}_{m}"]
                den, denb = tp[k] - f, tb[k] - fb; est = not (den <= 0 or np.mean(denb <= 0) > 0.025)
                pis[k] = dict(pt=(p - f) / den if den > 0 else np.nan, b=np.where(denb > 0, (pb - fb) / np.where(denb > 0, denb, 1), np.nan), est=est,
                              t=tp[k], f=f, p=p)
            for k in ("K1", "K2"):
                ok = pis[k]["est"] and pis["K0"]["est"]; c_ = ci(pis[k]["b"] - pis["K0"]["b"]) if ok else [None, None]
                A3[f"Cd_{arm}_{k}_{m}"] = dict(pt=float(pis[k]["pt"] - pis["K0"]["pt"]) if ok else None, ci=c_, reading=read_cd(c_),
                                               levels={kk: dict(pi=float(np.clip(v["pt"], 0, 1)) if v["est"] else None, t=float(v["t"]), f=v["f"], p=v["p"]) for kk, v in pis.items()})
    if t_c0 is not None:
        A3["pi_with_C0_t"] = {k: (z3["point"][f"p_{k}_one"] - z3["point"][f"f_{k}_one"]) / (t_c0 - z3["point"][f"f_{k}_one"]) for k in CUTS}
    res["readings"]["A3_primary"] = dict(stat="Cd_TA_K2_one", **{k: v for k, v in A3.get("Cd_TA_K2_one", {}).items()}, qual=QUAL)
    res["readings"]["A3_dt"] = A3.get("dt_TA_one", {}).get("K2_minus_K0")
    res["descriptive"]["A3_all"] = A3; res["descriptive"]["z3_levels"] = z3["point"]
    return res


def load_all(registered):
    zp = [f"{ZC}/labels_prod-Z3C.jsonl", f"{ZC}/labels_prod-Z3Cr.jsonl"]
    if not registered:
        sys.exit("refused: pass --registered only after Addendum 3zc is registered")
    keyzc = list(csv.DictReader(open(f"{ZC}/key_z3c.csv"))); key3 = list(csv.DictReader(open(f"{Z3}/key_z3.csv")))
    Lzc = S3.load_labels([p for p in zp if os.path.exists(p)], {r["item_id"] for r in keyzc})
    L3 = S3.load_labels([f"{Z3}/labels_prod-Z3.jsonl", f"{Z3}/labels_prod-Z3r.jsonl"], {r["item_id"] for r in key3})
    t_c0 = float(np.mean([grp(L3[r["item_id"]]) == "one" for r in key3 if r["arm"] == "C0" and r["item_id"] in L3]))
    return Lzc, keyzc, L3, key3, t_c0


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if not (isinstance(v, np.ndarray) and v.ndim)}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--registered", action="store_true"); ap.add_argument("--B", type=int, default=B_DEF); a = ap.parse_args()
    Lzc, keyzc, L3, key3, t_c0 = load_all(a.registered); res = clean(run(Lzc, keyzc, L3, key3, a.B, t_c0)); res["t_C0_3z"] = t_c0
    json.dump(res, open(f"{ZC}/score_3zc.json", "w"), indent=1); print(json.dumps(res["readings"], indent=1))


if __name__ == "__main__":
    main()
