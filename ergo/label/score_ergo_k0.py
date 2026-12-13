#!/usr/bin/env python3
"""Score the matched cut only (the study plan, deviation 6): the K0 subset of prod-EK and prod-EZC. Everything is descriptive.

    python score_ergo_k0.py --ls LABELSTUDY --build BUILD [--B 2000] [--out BUILD/score_ergo_k0.json]

This is score_ergo.py's subset mode. It computes exactly the K0 parts of score_3zc.run and z3_block, with the same functions, seeds
and neuron draws, so on a full set of labels every number here equals the K0 entry of score_ergo.py's output (test_score_ergo_k0.py
checks this). Outputs:
  * the K0 one-job level p_K0 with its CI, under the registered rule (ls_rules via score_3zc.grp) and the gate-free rule, plus the
    C2b_K0 rate f_K0;
  * the controls: N, TR, S0, TD0 and TA0 rates with CIs;
  * F_K0 = p_K0 - N (the null floor), and G_K0 = K0 minus S0 on the same poles (the shuffled-neuron difference), with the reading words;
  * kappa of the one-job verdict, S0 vs K0 on the same poles, and TA0 vs K0;
  * t at K0 from TA0 and TD0, and pi_K0 = (p - f) / (t - f) where it is estimable;
  * the realised depth (key realised_depth, K0 rows) and the population.
The K2-based readings (A2 F_K2_one, A3 Cd_TA_K2_one) are deferred and not computed.
"""
import argparse, csv, glob, json, os, re, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergo_label_common as G

QUAL = "on Ergo-bf16 (alias m28), routed units, on the labeller's scale; K0 = the realised top ~0.127 %; descriptive"
EK_ARMS = {"K0", "C2b_K0"}; ZC_CONDS = {"N", "TR", "S0", "TD0", "TA0"}


def rows(path):
    return list(csv.DictReader(open(path)))


def run_k0(S3, ZC, Lzc, keyzc, Lek, keyek, B):
    ZC.CUTS = ("K0",)                                   # z3_block loops over CUTS only; K0 is CUTS[0] in the full run as well
    z3, pp = ZC.z3_block(Lek, keyek, B)
    res = dict(qual=QUAL, B=B, ci="95 % percentile", levels={}, arms={}, readings={}, missing={})
    for k, v in z3["point"].items():
        res["levels"][k] = dict(pt=v, ci=ZC.ci(z3["boot"][k]))
    sets = defaultdict(list)
    for r in keyzc:
        if r["cond"] not in ZC_CONDS:
            continue
        lab = Lzc.get(r["item_id"])
        if lab is None:
            res["missing"][r["cond"]] = res["missing"].get(r["cond"], 0) + 1; continue
        sets[r["cond"]].append((r, ZC.feats(lab), lab))
    boots = {}
    for cond in sorted(sets):                           # the same code and seeds as score_3zc.run's per-condition rates
        rs = sets[cond]; F = np.array([[f[x] for x in ZC.FE] for _, f, _ in rs], float)
        if cond in ("N", "TR"):
            bs = np.stack([ZC.setboot(F[:, j], B, f"{cond}/{x}") for j, x in enumerate(ZC.FE)], 1); pt = F.mean(0)
        else:
            per = defaultdict(list)
            for (r, f, _) in rs:
                per[int(r["col"])].append([f[x] for x in ZC.FE])
            pt, bs = ZC.neuronboot(per, B, f"{cond[:-1]}/{cond}")
        boots[cond] = {x: bs[:, j] for j, x in enumerate(ZC.FE)}
        res["arms"][cond] = dict(n=len(rs), **{x: dict(pt=float(pt[j]), ci=ZC.ci(bs[:, j])) for j, x in enumerate(ZC.FE)})
        if cond.startswith("T"):
            res["arms"][cond]["by_rule"] = {}
            for rule in sorted(set(r["rule"] for r, _, _ in rs)):
                rr = [(f, lab) for r, f, lab in rs if r["rule"] == rule]
                res["arms"][cond]["by_rule"][rule] = dict(n=len(rr), one=float(np.mean([f["one"] for f, _ in rr])), gf=float(np.mean([f["gf"] for f, _ in rr])),
                                                          rule_named=float(np.mean([bool(re.search(ZC.NAMED[rule], lab["main"], re.I)) for _, lab in rr])))

    def paired(arm):                                    # score_3zc.run's paired(), K0 entries only (same vector layout and seed)
        per = defaultdict(list)
        for r, f, _ in sets.get(f"{arm}0", []):
            z = pp["K0"].get((int(r["col"]), r["pole"]))
            if z is not None:
                v = np.zeros(15); v[0] = f["one"]; v[3] = z["one"]; v[6] = f["gf"]; v[9] = z["gf"]; v[12] = 1
                per[int(r["col"])].append(v)
        if not per:
            return None
        cols = sorted(per); Sm = np.array([np.sum(per[c], 0) for c in cols]); idx = np.random.default_rng(ZC.seed(f"{arm}/paired")).integers(0, len(cols), (B, len(cols)))
        T = Sm[idx].sum(1); P = Sm.sum(0); out = {}
        for j, m in ((0, "one"), (6, "gf")):
            d_pt = (P[j] - P[j + 3]) / P[12]; d_b = (T[:, j] - T[:, j + 3]) / T[:, 12]
            out[f"K0_{m}"] = dict(arm=float(P[j] / P[12]), z3=float(P[j + 3] / P[12]), z3_minus_arm=dict(pt=-d_pt, ci=ZC.ci(-d_b)))
        prs = [(f["one"], pp["K0"][(int(r["col"]), r["pole"])]["one"]) for r, f, _ in sets.get(f"{arm}0", []) if (int(r["col"]), r["pole"]) in pp["K0"]]
        byc = defaultdict(list)
        for r, f, _ in sets.get(f"{arm}0", []):
            if (int(r["col"]), r["pole"]) in pp["K0"]:
                byc[int(r["col"])].append((f["one"], pp["K0"][(int(r["col"]), r["pole"])]["one"]))
        kb = []
        for t in range(B):
            xs = [v for c in idx[t] for v in byc.get(cols[c], [])]
            kb.append(ZC.kappa([x for x, _ in xs], [y for _, y in xs]) if xs else np.nan)
        out["K0_kappa_one"] = dict(pt=ZC.kappa([a for a, _ in prs], [b for _, b in prs]), ci=ZC.ci(kb), both_one=int(sum(a and b for a, b in prs)), n=len(prs))
        return out
    res["S_vs_K0"] = paired("S"); res["TA_vs_K0"] = paired("TA")
    for m in ("one", "gf"):                             # A2 at K0: the level minus the null floor, and minus the shuffled-neuron arm
        pt = z3["point"][f"p_K0_{m}"] - res["arms"]["N"][m]["pt"]; bs = z3["boot"][f"p_K0_{m}"] - boots["N"][m]
        res["readings"][f"F_K0_{m}"] = dict(K0=z3["point"][f"p_K0_{m}"], null=res["arms"]["N"][m]["pt"], pt=pt, ci=ZC.ci(bs), reading=ZC.read_floor(ZC.ci(bs), "null"))
        if res["S_vs_K0"]:
            g = res["S_vs_K0"][f"K0_{m}"]["z3_minus_arm"]; res["readings"][f"G_K0_{m}"] = dict(**g, reading=ZC.read_floor(g["ci"], "shuffled-neuron"))
    for arm in ("TA", "TD"):                            # t at K0 (score_3zc.run's per-neuron draws for A3, K0 column)
        for m in ("one", "gf"):
            per = defaultdict(list)
            for r, f, _ in sets.get(f"{arm}0", []):
                per[int(r["col"])].append([f[m], 1.0])
            if not per:
                continue
            cols = sorted(per); Sm = np.array([np.sum(per[c], 0) for c in cols]); idx = np.random.default_rng(ZC.seed(f"{arm}/dt/{m}")).integers(0, len(cols), (B, len(cols)))
            T = Sm[idx].sum(1); P = Sm.sum(0); t0 = P[0] / P[1]; b0 = T[:, 0] / T[:, 1]
            p, f = z3["point"][f"p_K0_{m}"], z3["point"][f"f_K0_{m}"]; pb, fb = z3["boot"][f"p_K0_{m}"], z3["boot"][f"f_K0_{m}"]
            den, denb = t0 - f, b0 - fb; est = not (den <= 0 or np.mean(denb <= 0) > 0.025)
            pib = np.where(denb > 0, (pb - fb) / np.where(denb > 0, denb, 1), np.nan)
            res["readings"][f"t_{arm}_K0_{m}"] = dict(t=float(t0), ci=ZC.ci(b0), p=p, f=f, pi=float(np.clip((p - f) / den, 0, 1)) if est else None,
                                                     pi_ci=ZC.ci(pib) if est else [None, None])
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ls", required=True); ap.add_argument("--build", required=True); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default=""); a = ap.parse_args()
    G.use_ls(a.ls)
    import score_3z as S3
    import score_3zc as ZC
    ZC.QUAL = QUAL
    keyek = [r for r in rows(f"{a.build}/ek/key_prod-EK.csv") if r["arm"] in EK_ARMS]
    keyzc = [r for r in rows(f"{a.build}/ezc/key_prod-EZC.csv") if r["cond"] in ZC_CONDS]
    fek = sorted(glob.glob(f"{a.build}/ek/labels_prod-EK*.jsonl")); fzc = sorted(glob.glob(f"{a.build}/ezc/labels_prod-EZC*.jsonl"))
    Lek = S3.load_labels(fek, {r["item_id"] for r in keyek}); Lzc = S3.load_labels(fzc, {r["item_id"] for r in keyzc})
    res = dict(study="Ergo Part 2, matched cut K0 only (deviation 6)", model=G.MODEL, label_files=[os.path.basename(p) for p in fek + fzc],
               items=dict(ek=len(keyek), ezc=len(keyzc)), labelled=dict(ek=len(Lek), ezc=len(Lzc)),
               realised_depth=G.q([float(r["realised_depth"]) for r in keyek if r["arm"] == "K0"]),
               population=G.q([float(r["population"]) for r in keyek if r["arm"] == "K0"]),
               deferred="A2 F_K2_one and A3 Cd_TA_K2_one wait for the held arms (K1, K2)")
    res.update(run_k0(S3, ZC, Lzc, keyzc, Lek, keyek, a.B))
    out = a.out or f"{a.build}/score_ergo_k0.json"
    json.dump(ZC.clean(res), open(out, "w"), indent=1, default=float)
    print(json.dumps({k: ZC.clean(res)[k] for k in ("items", "labelled", "realised_depth", "levels", "readings", "missing")}, indent=1, default=float))


if __name__ == "__main__":
    main()
