#!/usr/bin/env python3
"""Score Ergo's Part 2 labels: the base arm (prod-EB), the E1 arms (prod-EK) and the 3zc-design controls (prod-EZC). Nothing is
registered for Ergo (the study plan): every output is a number with its 95 % interval; the 3zc reading words are kept as the
mechanical position of an interval and marked descriptive (the study plan, deviation 5).

    python score_ergo.py --ls LABELSTUDY --build BUILD [--B 2000] [--out BUILD/score_ergo.json]

BUILD holds eb/ (ergo_base_build.py), ek/ (ergo_e1_build.py) and ezc/ (ergo_zc_build.py), each with its key and the collected
labels labels_<phase>*.jsonl (collect.py; the re-ask batch's file included). Labels are read only for that phase's own item ids.

Scorers (labelstudy, unchanged):
  * the one-job outcome: ls_rules.category() (registered, 3l item 3), and the review's gate-free rule (score_3zc.gatefree);
  * score_3z.Draws / gshare_from / gshare_boot / mean_boot_attached: shares with equal weight per depth third, neurons resampled
    within thirds, C2b attached to its base neuron (the study plan Part 2; 3z's scheme); 2,000 resamples, seeds [4000, crc32(name)];
  * score_3zc.z3_block on the E1 arms (p_Kk and f_Kk) and score_3zc.run on the controls against the E1 arms (A2 and A3 as 3zc defines
    them; t_C0 is None: no C0 on Ergo, deviation 3).
Added (the coordinator's item 3): kappa of the one-job verdict between depths on the same poles (K0-K1, K1-K2, K0-K2, and the base arm
against K0 for routed units in both), neurons resampled.
Realised depths: E1 used the whole pool; the median labelled routed population was 252,796 (short of 320,000), so the E1 arms sit
at about 0.127 / 1.27 / 6.3 %, not 0.1 / 1 / 5 %. The key's realised_depth column is summarised beside every E1 level.
"""
import argparse, csv, glob, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergo_label_common as G

QUAL = "on Ergo-bf16 (alias m28), routed units, on the labeller's scale"


def rows(path):
    return list(csv.DictReader(open(path)))


def labels(S3, d, phase, key):
    ps = sorted(glob.glob(f"{d}/labels_{phase}*.jsonl"))
    return S3.load_labels(ps, {r["item_id"] for r in key}), [os.path.basename(p) for p in ps]


def level(S3, ZC, pl, name, B):
    """pl: [(col, dbin, value)] -> point and interval of the equal-weight-per-third share."""
    if not pl:
        return dict(n=0)
    D = S3.Draws(sorted({(c, b) for c, b, _ in pl}), B, name)
    return dict(n=len(pl), pt=S3.gshare_from(pl), ci=ZC.ci(S3.gshare_boot(pl, D)))


def score_eb(S3, ZC, d, B):
    key = rows(f"{d}/key_eb.csv"); cov = {r["set_name"]: r for r in rows(f"{d}/covariates_eb.csv")}
    L, files = labels(S3, d, "prod-EB", key); out = dict(label_files=files, items=len(key), labelled=sum(r["item_id"] in L for r in key), by_kind={})
    for kind in ("routed", "shared", "dense"):
        A = [r for r in key if r["arm"] == "A" and cov.get(r["set_name"], {}).get("kind") == kind]
        if not A:
            continue
        lab = [(int(r["unit"]), int(r["dbin"]), ZC.feats(L[r["item_id"]])) for r in A if r["item_id"] in L]
        depth = [float(cov[r["set_name"]]["cut_depth"]) for r in A if float(cov[r["set_name"]]["cut_depth"]) > 0]
        out["by_kind"][kind] = dict(poles=len(A), labelled=len(lab), median_cut_depth=float(np.median(depth)) if depth else 320 / (2512 * 127),
                                    one=level(S3, ZC, [(c, b, f["one"]) for c, b, f in lab], f"ergo/eb/{kind}/one", B),
                                    gf=level(S3, ZC, [(c, b, f["gf"]) for c, b, f in lab], f"ergo/eb/{kind}/gf", B),
                                    none_share=float(np.mean([f["none"] for _, _, f in lab])) if lab else None,
                                    by_third={str(b): float(np.mean([f["one"] for _, bb, f in lab if bb == b])) for b in sorted({b for _, b, _ in lab})})
    c2 = [(int(r["unit"]), ZC.feats(L[r["item_id"]])) for r in key if r["arm"] == "C2b" and r["item_id"] in L]
    out["C2b"] = dict(n=len(c2), one=float(np.mean([f["one"] for _, f in c2])) if c2 else None, gf=float(np.mean([f["gf"] for _, f in c2])) if c2 else None)
    return out, L, key


def kappa_boot(ZC, pairs, B, name):
    """pairs: {col: [(a, b), ...]} -> kappa with a neuron bootstrap."""
    cols = sorted(pairs); allp = [p for c in cols for p in pairs[c]]
    if not allp:
        return dict(n=0)
    idx = np.random.default_rng(ZC.seed(name)).integers(0, len(cols), (B, len(cols))); kb = []
    for t in range(B):
        xs = [p for c in idx[t] for p in pairs[cols[c]]]; kb.append(ZC.kappa([x for x, _ in xs], [y for _, y in xs]))
    return dict(n=len(allp), pt=ZC.kappa([x for x, _ in allp], [y for _, y in allp]), ci=ZC.ci(kb), both_one=int(sum(x and y for x, y in allp)))


def score_ek(S3, ZC, d, B, eb):
    key = rows(f"{d}/key_prod-EK.csv"); L, files = labels(S3, d, "prod-EK", key)
    z3, pp = ZC.z3_block(L, key, B)
    out = dict(label_files=files, items=len(key), labelled=sum(r["item_id"] in L for r in key), qual=QUAL,
               levels={k: dict(pt=v, ci=ZC.ci(z3["boot"][k])) for k, v in z3["point"].items()},
               realised_depth={nm: G.q([float(r["realised_depth"]) for r in key if r["arm"] == nm]) for nm in G.CUTS},
               population=G.q([float(r["population"]) for r in key if r["arm"] == "K0"]))
    one = {nm: {c: f["one"] for (c, _), f in pp[nm].items()} for nm in G.CUTS}; kap = {}
    for a_, b_ in (("K0", "K1"), ("K1", "K2"), ("K0", "K2")):
        pr = defaultdict(list)
        for c in sorted(set(one[a_]) & set(one[b_])):
            pr[c].append((one[a_][c], one[b_][c]))
        kap[f"{a_}_{b_}"] = kappa_boot(ZC, pr, B, f"ergo/kappa/{a_}_{b_}")
    if eb is not None:
        Leb, keyeb = eb; cov = {r["set_name"]: r for r in rows(os.path.join(os.path.dirname(d), "eb", "covariates_eb.csv"))}
        base = {int(r["unit"]): ZC.feats(Leb[r["item_id"]])["one"] for r in keyeb if r["arm"] == "A" and r["item_id"] in Leb and cov.get(r["set_name"], {}).get("kind") == "routed"}
        pr = defaultdict(list)
        for c in sorted(set(base) & set(one["K0"])):
            pr[c].append((base[c], one["K0"][c]))
        kap["base_K0"] = kappa_boot(ZC, pr, B, "ergo/kappa/base_K0")
    out["kappa_between_depths"] = kap
    return out, L, key


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ls", required=True); ap.add_argument("--build", required=True); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default=""); a = ap.parse_args()
    G.use_ls(a.ls)
    import score_3z as S3
    import score_3zc as ZC
    ZC.QUAL = QUAL
    res = dict(study="Ergo Part 2", model=G.MODEL, B=a.B, ci="95 % percentile", note=__doc__.split("Realised depths:")[1].strip())
    eb = None
    if os.path.exists(f"{a.build}/eb/key_eb.csv"):
        res["base"], Leb, keyeb = score_eb(S3, ZC, f"{a.build}/eb", a.B); eb = (Leb, keyeb)
    if os.path.exists(f"{a.build}/ek/key_prod-EK.csv"):
        res["e1_arms"], Lek, keyek = score_ek(S3, ZC, f"{a.build}/ek", a.B, eb)
        if os.path.exists(f"{a.build}/ezc/key_prod-EZC.csv"):
            keyzc = rows(f"{a.build}/ezc/key_prod-EZC.csv"); Lzc, files = labels(S3, f"{a.build}/ezc", "prod-EZC", keyzc)
            r = ZC.clean(ZC.run(Lzc, keyzc, Lek, keyek, a.B, None)); r["label_files"] = files; r["readings_are"] = "descriptive (Ergo registers nothing)"
            res["controls"] = r
    out = a.out or f"{a.build}/score_ergo.json"
    json.dump(ZC.clean(res), open(out, "w"), indent=1, default=float); print(json.dumps({k: v for k, v in ZC.clean(res).items() if k != "controls"}, indent=1, default=float)[:4000])
    if "controls" in res:
        print(json.dumps(res["controls"]["readings"], indent=1, default=float))


if __name__ == "__main__":
    main()
