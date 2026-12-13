"""Descriptive scorer for Part 2 of the study plan (the working repository; nothing registered).
Neither the build (BUILD_M4.md) nor the proposal names a scorer, so this one reuses production's functions unchanged:
ls_rules.category (one-job = category(label, n)[0] == "one_main_job"; multi-job = MULTI; not understood), and score_3u's
pole_values / model_stat (a group's share is the mean over depth thirds of the third's share; neuron bootstrap within thirds, one
pole per neuron; 2,000 resamples; seeds default_rng([4000, crc32(name)]); 95 % percentile intervals) and set_stat (C2b: mean over
sets, bootstrap over sets, as 3u's C2b). No registered script is edited; score_3u is imported.

python score_m4.py --labels labels_prod-M4.jsonl --labels labels_prod-M4r.jsonl [--build build] [--boot 2000] [--out score_m4.json]

The fixed list of Part 2 readings (proposal v2, in order), with review fix L-1 (cut depth beside every share; routed and shared
apart; a routed share never beside a dense share):
 1. the one-job share under the 3x rule with its 95 % neuron bootstrap (equal weight per depth third), routed and shared reported
    apart, each with its median cut depth (beside, as the coordinator asked: multi-job and not-understood shares, same convention);
 2. the C2b share (one-job and multi-job);
 3. the counts of eligible, excluded (fewer than 320 routed positions) and invalid poles.
Cut depth: a routed pole's 320 / its routed label positions (covariates_m4.csv cut_depth, x3_build); a shared-expert pole's 320 /
the label positions (2,512 documents x positions 1..127 = 319,024), as a dense unit's.
"""
import argparse, csv, json, os, sys
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); LS = os.path.join(HERE, "..", "labelstudy")
sys.path.insert(0, LS)
from ls_rules import category  # noqa: E402
import score_3u as SU  # noqa: E402
from score_3w import load_labels  # noqa: E402

MODEL = "mistralai/Mistral-Large-4-1T-A52B"; W = SU.W60; N_STRONG = 320; LABEL_POSITIONS = 2512 * 127
INDS = (("one_job", "one"), ("multi_job", "multi"), ("not_understood", "nu"))


def load(build, labels_paths):
    key = list(csv.DictReader(open(f"{build}/key_m4.csv")))
    cov = {r["set_name"]: r for r in csv.DictReader(open(f"{build}/covariates_m4.csv"))}
    elig = list(csv.DictReader(open(f"{build}/elig_Mistral-Large-4-1T-A52B.csv")))
    kind_by_slot = {int(r["slot"]): r["kind"] for r in elig}; kind_by_col = {int(r["col"]): r["kind"] for r in elig}
    L = load_labels(labels_paths)
    inval = sorted({r["item_id"] for p in labels_paths for r in map(json.loads, open(p)) if not r.get("valid")})  # invalid in any pass
    arm_of = {r["item_id"]: r["arm"] for r in key}
    sets, miss = {}, Counter()
    for r in key:
        n = int(r["n"]); lab = L.get(r["item_id"]); c = category(lab, n)[0] if lab is not None else None
        if c is None:
            miss[r["arm"]] += 1
        s = dict(item_id=r["item_id"], model=r["model"], family=r["family"], arm=r["arm"], dbin=int(r["dbin"]), cat={W: c} if c else {})
        if r["arm"] == "A":
            cv = cov[r["set_name"]]; assert int(cv["dbin"]) == s["dbin"], r["set_name"]
            s["kind"] = cv["kind"]
            s["cut_depth"] = float(cv["cut_depth"]) if cv["kind"] == "routed" else N_STRONG / LABEL_POSITIONS
        else:
            s["base_kind"] = kind_by_slot[int(r["slot"])]; s["partner_kind"] = kind_by_col[int(r["partner_col"])]
        sets[r["set_name"]] = s
    miss["invalid_any_pass"] = dict(Counter(arm_of[i] for i in inval)); miss["invalid_any_pass_ids"] = inval
    return sets, miss, elig


def depth_summary(x):
    x = np.asarray(x, float)
    return dict(median=float(np.median(x)), p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90)), min=float(x.min()), max=float(x.max()))


def group_reading(sets, kind, B):
    f = lambda s: s["kind"] == kind
    poles = [s for s in sets.values() if s["arm"] == "A" and f(s)]
    r = dict(n_poles=len(poles), n_labelled=sum(1 for s in poles if s["cat"]),
             n_by_third={str(b): sum(1 for s in poles if s["dbin"] == b) for b in (0, 1, 2)},
             cut_depth=dict(all=depth_summary([s["cut_depth"] for s in poles]),
                            by_third={str(b): depth_summary([s["cut_depth"] for s in poles if s["dbin"] == b]) for b in (0, 1, 2)}),
             categories=dict(Counter(s["cat"][W] for s in poles if s["cat"])))
    for nm, ind in INDS:
        V = SU.pole_values(sets, MODEL, ("level", ind, W), False, f)
        pt, bs = SU.model_stat(V, B, f"m4/{MODEL}/{kind}/{nm}")
        r[nm] = dict(point=pt, ci95=SU.ci(bs), by_third={str(b): dict(n=int(len(v)), point=float(v.mean())) for b, v in sorted(V.items())})
    return r


def score(sets, miss, elig, B=2000):
    out = dict(boot=B, model=MODEL, labeller="claude-opus-5-5 medium, frozen prompt c3523d95 / schema 1b7a0442",
               conventions="ls_rules.category; equal weight per depth third; neuron bootstrap within thirds, 2,000 resamples, seeds default_rng([4000, crc32(name)]) (score_3u.model_stat); C2b: mean over sets, bootstrap over sets (score_3u.set_stat); 95 % percentile intervals; descriptive, no verdicts")
    # 1. one-job share, routed and shared apart, each with its median cut depth
    out["1_one_job_share"] = {k: group_reading(sets, k, B) for k in ("routed", "shared")}
    # 2. C2b share, one-job and multi-job
    c2 = [s for s in sets.values() if s["arm"] == "C2b"]
    C = dict(n_sets=len(c2), n_labelled=sum(1 for s in c2 if s["cat"]), categories=dict(Counter(s["cat"][W] for s in c2 if s["cat"])),
             composition_base_partner=dict(Counter(f"{s['base_kind']}+{s['partner_kind']}" for s in c2)))
    for nm, ind in INDS[:2]:
        C[nm], _ = SU.set_stat(sets, "C2b", MODEL, ("level", ind, W), B, f"m4/{MODEL}/C2b/{nm}")
        C[nm]["by_third"] = {str(b): SU.set_stat(sets, "C2b", MODEL, ("level", ind, W), B, f"m4/{MODEL}/C2b/{nm}/t{b}", filt=lambda s, b=b: s["dbin"] == b)[0]
                             for b in (0, 1, 2)}
    out["2_C2b_share"] = C
    # 3. counts
    slots = Counter(r["kind"] for r in elig); poles = Counter(s["kind"] for s in sets.values() if s["arm"] == "A")
    exc = [r for r in elig if r["load_ok"] != "True"]
    assert len(exc) + sum(poles.values()) == len(elig)
    out["3_counts"] = dict(slots=dict(slots, total=len(elig)), eligible_poles=dict(poles, total=sum(poles.values())),
                           eligible_poles_by_third={k: {str(b): sum(1 for s in sets.values() if s["arm"] == "A" and s["kind"] == k and s["dbin"] == b) for b in (0, 1, 2)} for k in sorted(poles)},
                           excluded_below_320_routed_positions=dict(total=len(exc), by_kind=dict(Counter(r["kind"] for r in exc)), by_third=dict(Counter(r["dbin"] for r in exc))),
                           invalid_in_a_pass=dict(miss["invalid_any_pass"], items=miss["invalid_any_pass_ids"]),
                           invalid_or_missing_after_reask=dict(A=miss.get("A", 0), C2b=miss.get("C2b", 0)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", action="append", required=True); ap.add_argument("--build", default=f"{HERE}/build")
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--out")
    a = ap.parse_args()
    s = score(*load(a.build, a.labels), B=a.boot)
    txt = json.dumps(s, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
