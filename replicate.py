#!/usr/bin/env python3
"""Rescore every label reading in "Amazon Ergo & Mistral Large 4: A Study of Labelability and Sparsity" from this folder.

    python3 replicate.py

Runs the four scorers on the released labels (Python 3.9+ and numpy; about 5 to 15 minutes on a laptop CPU), checks that
each output equals the reference file in reference/ exactly, and prints the readings the post quotes. No model, GPU or API
call is needed: the labels are already here.
"""
import json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [
    ("Ergo, matched cut (top 0.1 %)", "ergo/label",
     ["score_ergo_k0.py", "--ls", "../../labelstudy", "--build", "build"], "score_ergo_k0.json"),
    ("Ergo, natural depth", "ergo/label",
     ["score_ergo.py", "--ls", "../../labelstudy", "--build", "build_eb"], "score_ergo_eb.json"),
    ("Mistral Large 4, natural depth and shared expert", "mistral4_labels",
     ["score_m4.py", "--labels", "labels_prod-M4.jsonl", "--labels", "labels_prod-M4r.jsonl", "--build", "build"], "score_m4.json"),
    ("Mistral Large 4, matched cut (top 0.1 %)", "mistral4_labels/matched", ["score_mm.py"], "score_mm.json"),
]


def f2(x):
    return f"{x:.2f}"


def ci(lo, hi):
    return f"[{lo:.2f}, {hi:.2f}]"


def main():
    out = {}
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, cwd, args, ref in RUNS:
            dst = os.path.join(tmp, ref)
            print(f"scoring: {name} ...", flush=True)
            r = subprocess.run([sys.executable, *args, "--out", dst], cwd=os.path.join(HERE, cwd), capture_output=True, text=True,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})   # leave no __pycache__ in the package
            if r.returncode:
                print(r.stderr[-2000:]); sys.exit(f"FAILED: {name}")
            got = json.load(open(dst)); want = json.load(open(os.path.join(HERE, "reference", ref)))
            same = got == want; ok &= same
            print(f"  {'identical to' if same else 'DIFFERS FROM'} reference/{ref}")
            out[ref] = got
    k0, eb, m4, mm = (out[r[3]] for r in RUNS)
    p = k0["levels"]["p_K0_one"]; rm = mm["rules"]["registered"]
    sh = m4["1_one_job_share"]["shared"]["one_job"]; rt = m4["1_one_job_share"]["routed"]["one_job"]
    er = eb["base"]["by_kind"]["routed"]["one"]; es = eb["base"]["by_kind"]["shared"]["one"]
    rows = [
        ("Ergo routed, one-job share at the top 0.1 %", f"{f2(p['pt'])} {ci(*p['ci'])}"),
        ("Mistral Large 4 routed, one-job share at the top 0.1 %", f"{f2(rm['K0_one_job']['point'])} {ci(*rm['K0_one_job']['ci95'])}"),
        ("Mistral Large 4 shared expert, one-job share", f"{f2(sh['point'])} {ci(*sh['ci95'])}"),
        ("Ergo routed at natural depth (about the top 3 %)", f"{f2(er['pt'])} {ci(*er['ci'])}"),
        ("Mistral Large 4 routed at natural depth (about the top 5 %)", f"{f2(rt['point'])} {ci(*rt['ci95'])}"),
        ("Ergo shared expert", f"{f2(es['pt'])} {ci(*es['ci'])}"),
        ("Random snippets called one job: Ergo / Mistral Large 4", f"{f2(k0['arms']['N']['one']['pt'])} / {f2(rm['N_one_job']['point'])}"),
        ("Random snippets, no-pattern answers dropped: Ergo", f2(k0["arms"]["N"]["gf"]["pt"])),
        ("Real minus shuffled firing: Ergo / Mistral Large 4", f"{f2(k0['readings']['G_K0_one']['pt'])} / {f2(rm['K0_minus_S0_paired']['point'])}"),
        ("Ergo routed, corrected for labeller mistakes on controls", f"{f2(k0['readings']['t_TD_K0_one']['pi'])} to {f2(k0['readings']['t_TA_K0_one']['pi'])}"),
    ]
    print()
    for a, b in rows:
        print(f"{a:<62} {b}")
    sp = json.load(open(os.path.join(HERE, "sparsity", "amazon_ergo", "part1_ergo.json")))
    print(f"{'Sparsity at +2.9 % loss: Ergo / Mistral Large 4 (read from sparsity/)':<62} "
          f"{100 * sp['crossings']['K_zero']['share']:.1f}% / {100 * sp['mistral_large_4']['crossings']['K_zero']['share']:.1f}%")
    print()
    print("All four scorers reproduce the reference outputs exactly." if ok else "WARNING: at least one output differs from its reference.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
