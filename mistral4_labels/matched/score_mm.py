"""Descriptive scorer for the Mistral Large 4 matched cut (the study plan on the working repository,
build b3dbbe3f, labelling/matched/build). Readings are descriptive, as registered; never pooled with other runs.

Reuses production's functions unchanged: ls_rules.category (one-job = category(label, n)[0] == "one_main_job") and score_3u's
pole_values / model_stat (equal weight per depth third; pole bootstrap within thirds, one pole per unit; 2,000 resamples;
seeds from the name) and set_stat (controls: mean over sets, bootstrap over sets).

Arms (key_prod-MM.csv): K0 = routed poles at the matched cut (320 strongest of each unit's routed firings in the pool),
C2b = known mixtures at K0, N = sets of 20 random positions (the floor), S0 = the K0 poles' firings moved to random positions
in their own documents (shuffled neuron).

Readings: the K0 one-job share (and multi-job, not understood) with realised depth; C2b; N; S0; K0 minus N; K0 minus S0 on the
S0 poles (paired on unit, same bootstrap draws). Also the rule without the coherence flag (gate-free) as a sensitivity row.

python score_mm.py [--boot 2000] [--out score_mm.json]
"""
import argparse, csv, json, os, sys
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); LS = os.path.join(HERE, "..", "..", "labelstudy")
sys.path.insert(0, LS)
from ls_rules import category  # noqa: E402
import score_3u as SU  # noqa: E402

MODEL = "mistralai/Mistral-Large-4-1T-A52B"; W = SU.W60


def gate_free(lab, n):
    """category() without the set-level coherence flag (Paper 3's sensitivity row)."""
    lab = dict(lab); lab["coherence"] = "partial"
    return category(lab, n)[0]


def load(labels_path, key_path, rule):
    key = list(csv.DictReader(open(key_path)))
    L = {}
    for line in open(labels_path):
        r = json.loads(line)
        if r.get("valid"):
            L[r["item_id"]] = r["output"]
    sets, miss = {}, Counter()
    for r in key:
        n = int(r["n"]); lab = L.get(r["item_id"])
        if lab is None:
            miss[r["arm"]] += 1; c = None
        else:
            c = category(lab, n)[0] if rule == "registered" else gate_free(lab, n)
        arm = "A" if r["arm"] == "K0" else r["arm"]
        sets[r["set_name"]] = dict(item_id=r["item_id"], model=r["model"], family="m4", arm=arm, dbin=int(r["dbin"]),
                                   col=r["col"], cat={W: c} if c else {}, depth=float(r["realised_depth"]) if r["arm"] == "K0" else None)
    return sets, miss


def score(labels_path, key_path, B=2000):
    out = dict(boot=B, model=MODEL, labeller="claude-opus-5-5 medium, frozen prompt c3523d95 / schema 1b7a0442", rules={})
    for rule in ("registered", "gate_free"):
        sets, miss = load(labels_path, key_path, rule)
        R = dict(missing_after_reask=dict(miss))
        k0 = [s for s in sets.values() if s["arm"] == "A"]
        d = np.array([s["depth"] for s in k0])
        R["K0_depth"] = dict(median=float(np.median(d)), p10=float(np.percentile(d, 10)), p90=float(np.percentile(d, 90)))
        R["K0_n_by_third"] = {str(b): sum(1 for s in k0 if s["dbin"] == b) for b in (0, 1, 2)}
        bs_k0 = None
        for nm, ind in (("one_job", "one"), ("multi_job", "multi"), ("not_understood", "nu")):
            V = SU.pole_values(sets, MODEL, ("level", ind, W), False)
            pt, bs = SU.model_stat(V, B, f"mm/{rule}/K0/{nm}")
            R[f"K0_{nm}"] = dict(point=pt, ci95=SU.ci(bs), by_third={str(b): float(v.mean()) for b, v in sorted(V.items())})
            if nm == "one_job":
                bs_k0 = bs
        for arm in ("C2b", "N", "S0"):
            st, bs = SU.set_stat(sets, arm, MODEL, ("level", "one", W), B, f"mm/{rule}/{arm}/one")
            R[f"{arm}_one_job"] = st
            if arm == "N":
                R["K0_minus_N"] = dict(point=R["K0_one_job"]["point"] - st["point"], ci95=SU.ci(bs_k0 - bs))
        # paired K0 vs S0 on the S0 units: same units resampled within thirds
        s0 = {s["col"]: s for s in sets.values() if s["arm"] == "S0" and s["cat"]}
        pairs = [(s, s0[s["col"]]) for s in k0 if s["col"] in s0 and s["cat"]]
        a = np.array([float(p[0]["cat"][W] == "one_main_job") for p in pairs]); b_ = np.array([float(p[1]["cat"][W] == "one_main_job") for p in pairs])
        rng = np.random.default_rng(SU.seed(f"mm/{rule}/K0-S0")); idx = rng.integers(0, len(pairs), (B, len(pairs)))
        R["K0_minus_S0_paired"] = dict(n=len(pairs), K0=float(a.mean()), S0=float(b_.mean()), point=float((a - b_).mean()),
                                        ci95=SU.ci((a[idx] - b_[idx]).mean(1)))
        out["rules"][rule] = R
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--out", default=f"{HERE}/score_mm.json")
    a = ap.parse_args()
    o = score(f"{HERE}/labels_prod-MM.jsonl", f"{HERE}/key_prod-MM.csv", a.boot)
    json.dump(o, open(a.out, "w"), indent=1)
    for rule, R in o["rules"].items():
        f = lambda x: f"{x['point']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
        print(rule, "| K0", f(R["K0_one_job"]), "| C2b", f(R["C2b_one_job"]), "| N", f(R["N_one_job"]), "| S0", f(R["S0_one_job"]),
              "| K0-N", f(R["K0_minus_N"]), "| K0-S0", f(R["K0_minus_S0_paired"]), "n", R["K0_minus_S0_paired"]["n"])
    print("depth", o["rules"]["registered"]["K0_depth"], "by third", o["rules"]["registered"]["K0_n_by_third"],
          "missing", o["rules"]["registered"]["missing_after_reask"])


if __name__ == "__main__":
    main()
