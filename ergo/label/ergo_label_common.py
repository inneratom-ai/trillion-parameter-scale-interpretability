"""Shared pieces of the Ergo labelling builds (ergo_base_build.py, ergo_e1_build.py, ergo_zc_build.py). CPU only; no LLM call.

The labelstudy code is used unchanged from a checkout given by --ls (`git archive` of labelstudy at
the working repository <commit>, the registered 3zc build; it holds x3_build, ls_sample, ls_items,
ls_render, ls_ruleset, ls_calls, ls_batch, make_workflow, score_3z and score_3zc).

The pack is the private dataset's `pod_packs/m28_20261207b` (downloaded by the runner): PACK/MANIFEST.tsv and PACK/files/<path>.
Every file read from it is checked against MANIFEST.tsv (bytes and sha256) first.
"""
import csv, glob, hashlib, json, os, sys
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ALIAS = "m28"                         # the neutral name every staged output uses (stage_neutral.py); never the release's name
MODEL = f"{ALIAS}/{ALIAS}"            # the "repo" string the builds use; the labeller never sees it (leak checks below)
M = 28                                # the study plan: m = 28
L_LAYERS = 64
W60 = "60/8"
FORBIDDEN = ("ergo", "amazon", "fmr")  # never in a prompt outside the shown contexts (case-insensitive); corpus text may hold the words
IDENTIFIERS = ("amazon-fmr", "ergo-bf16", "fmr/ergo", "amazon fmr")  # never anywhere in a prompt (case-insensitive)
SHA_LABELLER = "c3523d95bcf7f419a6a580ea59c25fa848ba6da732fbfe05ee2ea1434df02d30"
SHA_SCHEMA = "1b7a044290c7e4304c548328c0900c525abdcac52967b1f58434bfbde1c0575b"
E1_NK = (320, 3200, 16000)            # top 0.1 / 1 / 5 % of a full 320,000-position population
CUTS = ("K0", "K1", "K2")


def use_ls(ls):
    ls = os.path.abspath(ls)
    assert os.path.exists(os.path.join(ls, "ls_sample.py")), f"not a labelstudy checkout: {ls}"
    if ls not in sys.path:
        sys.path.insert(0, ls)
    return ls


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")


def q(v):
    v = np.asarray(v, float)
    return dict(n=int(len(v)), p10=float(np.percentile(v, 10)), p50=float(np.median(v)), p90=float(np.percentile(v, 90)), mean=float(v.mean())) if len(v) else dict(n=0)


class Pack:
    """the downloaded pack; `path(rel)` returns PACK/files/rel after checking its bytes and sha256 against MANIFEST.tsv."""
    def __init__(self, root):
        self.root = root; self.man = {}
        with open(os.path.join(root, "MANIFEST.tsv")) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                self.man[r["path"]] = (int(r["bytes"]), r["sha256"])
        self.checked = {}

    def path(self, rel):
        p = os.path.join(self.root, "files", rel)
        if rel not in self.checked:
            if rel not in self.man:
                raise SystemExit(f"IDENTITY FAILURE: {rel} is not in MANIFEST.tsv")
            b, s = self.man[rel]
            if os.path.getsize(p) != b or sha_file(p) != s:
                raise SystemExit(f"IDENTITY FAILURE: {rel} differs from MANIFEST.tsv")
            self.checked[rel] = s
        return p


class E1Ctx:
    """ls_items.Ctx for the E1 pool: rows = E1 windows (e1_windows.py output), the local tokenizer copy."""
    def __init__(self, windows_npz, tok_dir):
        from ls_render import Renderer, hf_decoder
        from transformers import AutoTokenizer
        z = np.load(windows_npz)
        self.tok = z["windows"].astype(np.int64); self.docs = z["ids"].astype(np.int64); self.repo = MODEL; self.rev = "local"
        self.row_of = {int(d): r for r, d in enumerate(self.docs.tolist())}
        self.R = Renderer(hf_decoder(AutoTokenizer.from_pretrained(tok_dir)))
        self.windows_sha256 = hashlib.sha256(np.ascontiguousarray(z["windows"].astype(np.int32)).tobytes()).hexdigest()

    def render(self, i, window=W60):
        import ls_sample as S
        r, p = S.rowpos(int(i)); return self.R.render(self.tok[int(r)], int(p), window)

    def key(self, i):
        return self.render(i, W60)


class Key:
    """memoised render key (ls_items.Ctx.key) by flat index."""
    def __init__(self, C):
        self.C = C; self.m = {}

    def __call__(self, i):
        v = self.m.get(i)
        if v is None:
            v = self.m[i] = self.C.key(i)
        return v


def units_of(acts):
    """the acts file's unit list [(kind, layer, expert, neuron)] and its 600 main slots' sources (slot -> stored unit or -1)."""
    kinds = {0: "dense", 1: "routed", 2: "shared"}
    U = [(kinds[int(k)], int(l), int(e), int(n)) for l, e, n, k in acts["units"]]
    return U, [int(x) for x in acts["slots"]]


def e1_poles(acts, e1, C):
    """The E1 arms' poles: the routed units among the main slots' sources (after the reserve replacement), in slot order, each
    with its cut-k firings on the E1 pool as flat indices (row * 127 + position - 1). Activations are relu2 (>= 0): one pole,
    "pos", of the strictly positive firings among the unit's top-16,000 of its E1 population, sorted by (-value, key) as E1Rec
    kept them (key = window * 128 + position). Realised depths: k-th cut size over the population.
    Returns (poles, info); poles are dicts with slot, unit, layer, expert, neuron, dbin, population, firing, raw (3 index arrays)."""
    import ls_sample as S
    from lf_common import depth_bin
    U, slots = units_of(acts)
    ue = [tuple(x) for x in np.asarray(e1["units"]).tolist()]
    qi = {int(u): k for k, u in enumerate(np.asarray(e1["unit_index"]).tolist())}
    lab = set(int(u) for u, f in zip(np.asarray(e1["unit_index"]).tolist(), np.asarray(e1["labelled"]).tolist()) if f)
    order = []
    for s, c in enumerate(slots):
        if c >= 0 and U[c][0] == "routed" and c not in [o[1] for o in order]:
            order.append((s, c))
    assert {c for _, c in order} == lab, ("the E1 labelled set differs from the routed main-slot sources", len(lab), len(order))
    poles, short = [], 0
    for s, c in order:
        k = qi[c]; kind, l, e, n = U[c]
        assert tuple(str(x) for x in ue[k]) == tuple(str(x) for x in (kind, l, e, n)), ("unit mismatch", c, ue[k], U[c])
        v = np.asarray(e1["top_v"][k], np.float64); d = np.asarray(e1["top_doc"][k], np.int64); p = np.asarray(e1["top_pos"][k], np.int64)
        ok = (d >= 0) & np.isfinite(v)
        v, d, p = v[ok], d[ok], p[ok]
        rows = np.array([C.row_of[int(x)] for x in d], np.int64)
        assert np.all((p >= 1) & (p <= S.NP)), "E1 position outside 1..127"
        key = rows * (S.NP + 1) + p
        o = np.lexsort((key, -v)); v, rows, p = v[o], rows[o], p[o]
        pop = int(e1["population"][k]); fire = int(e1["firing"][k])
        raw = []
        for nk in E1_NK:
            m = min(nk, len(v)); vv, rr, pp = v[:m], rows[:m], p[:m]
            raw.append(np.sort((rr * S.NP + pp - 1)[vv > 0]))
        short += int(pop < E1_NK[0] * 1000)
        poles.append(dict(slot=s, unit=c, layer=l, expert=e, neuron=n, dbin=depth_bin(l, L_LAYERS), population=pop, firing=fire, pole="pos", p=0,
                          raw=raw, depth=[nk / pop if pop else float("nan") for nk in E1_NK]))
    info = dict(poles=len(poles), routed_labelled=len(lab), populations_short_of_320000=short,
                median_population=float(np.median([d["population"] for d in poles])) if poles else None,
                median_realised_depth={nm: float(np.median([d["depth"][k] for d in poles])) for k, nm in enumerate(CUTS)} if poles else None)
    return poles, info


def earlier_ids(roots, exclude_dir):
    """x3_build.earlier_ids over several roots (labelstudy/, mistral4/labelling/, ergo/label/build/): every item / pair / call id,
    never opening a file whose name holds _sim or starts with stats_, labels_, judgements_, detections_, second_looks_, nor any
    path with REG- or H2H-, nor anything under `exclude_dir` (this build's own output)."""
    ids = set(); skip = ("labels_", "judgements_", "detections_", "second_looks_", "stats_")
    ex = os.path.abspath(exclude_dir) + "/"
    for root in roots:
        if not os.path.isdir(root):
            continue
        paths = glob.glob(f"{root}/**/*.jsonl", recursive=True) + glob.glob(f"{root}/**/*.csv", recursive=True) + glob.glob(f"{root}/**/batches_*.json", recursive=True)
        for p in paths:
            b = os.path.basename(p)
            if os.path.abspath(p).startswith(ex) or "_sim" in b or b.startswith(skip) or "REG-" in p or "H2H-" in p:
                continue
            try:
                if p.endswith(".csv"):
                    for r in csv.DictReader(open(p)):
                        for k in ("item_id", "pair_id", "call_id"):
                            if r.get(k):
                                ids.add(r[k])
                elif p.endswith(".json"):
                    for bb in json.load(open(p)).get("batches", []):
                        ids.update(bb.get("items", []))
                else:
                    for line in open(p):
                        r = json.loads(line)
                        if isinstance(r, dict):
                            for k in ("item_id", "pair_id", "call_id"):
                                if r.get(k):
                                    ids.add(r[k])
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, AttributeError, TypeError):
                continue
    return ids


def frozen(ls):
    tpl = open(f"{ls}/prompts/labeller.txt").read()
    assert hashlib.sha256(tpl.encode()).hexdigest() == SHA_LABELLER and sha_file(f"{ls}/prompts/label_schema.json") == SHA_SCHEMA, "frozen prompt or schema changed"
    return tpl


def leak_check(calls, items, set_name_marks):
    """The labeller sees no model name, alias, set name, arm, cut or pole. Outside the shown contexts (the frozen template and the
    item framing) no prompt holds "ergo", "amazon" or "fmr" (any case) or the alias; nowhere does a prompt hold the release's
    identifiers. The contexts are OpenWebText as tokenized, and may contain the words themselves (e.g. "Amazon", "ergonomic"):
    those are counted, not refused. The item's own random opaque id is set aside too (it can spell anything). Returns {word: number
    of contexts holding it}."""
    byid = {it["item_id"]: it for it in items}; words = {w: 0 for w in FORBIDDEN}
    for c in calls:
        p = c["prompt"]; low = p.lower(); rest = p.replace(c["call_id"], "")   # the random opaque id is not a name
        assert not any(x in low for x in IDENTIFIERS), c["call_id"]
        for t in sorted(byid[c["call_id"]]["contexts"], key=len, reverse=True):
            rest = rest.replace(t, "")
            for w in FORBIDDEN:
                words[w] += int(w in t.lower())
        assert not any(x in rest.lower() for x in FORBIDDEN) and ALIAS not in rest, c["call_id"]
        assert not any(m_ in p for m_ in set_name_marks), c["call_id"]
    return words


def assemble(ls, out, phase, study, desc, sets, C, order_seed, id_seed, roots, key_extra, set_name_marks, n_first=10, final=None, disp=(7, 0), batch_prefix="b"):
    """z3_build.cmd_build's tail, for one shuffled phase: items, key (kept apart), draws, the batches record and workflow parts
    (make_workflow, at most 400 KB, part 1 = the first ten items, the measured calls; agentType / model / effort as make_workflow
    writes them), with the leak checks. key_extra(s) -> dict of extra key columns. Returns the summary."""
    import ls_sample as S
    import ls_calls as LC
    import make_workflow as MW
    from ls_batch import render_label_prompt
    from ls_items import opaque_ids
    tpl = frozen(ls); os.makedirs(out, exist_ok=True)
    assert len({s["name"] for s in sets}) == len(sets), "duplicate set names"
    ss = sorted(sets, key=lambda s: s["name"]); ss = [ss[j] for j in np.random.default_rng(order_seed).permutation(len(ss))]
    prev = earlier_ids(roots, out)
    ids = [x for x in opaque_ids(len(ss) + 500, np.random.default_rng(id_seed), k=7) if x not in prev][: len(ss)]
    assert len(ids) == len(ss) == len(set(ids)) and not (set(ids) & prev)
    items, calls, keyrows, draws = [], [], [], []
    for s, oid in zip(ss, ids):
        o = np.random.default_rng(list(s["seed"]) + list(disp)).permutation(len(s["ctx"])).tolist(); texts = [C.render(s["ctx"][k]["i"], W60) for k in o]
        it = dict(item_id=oid, set_name=s["name"], copy=0, window=W60, role="main", study=study, phase=phase, model=MODEL, arm=s["arm"], keys=s["keys"], order=o,
                  n=len(texts), contexts=texts)
        items.append(it); calls.append(dict(call_id=oid, keys=s["keys"], arm=s.get("cond", s["arm"]), prompt=render_label_prompt(tpl, [it])))
        pos = [int(S.rowpos(c["i"])[1]) for c in s["ctx"]]
        keyrows.append(dict(item_id=oid, phase=phase, set_name=s["name"], window=W60, model=MODEL, arm=s["arm"], cut=s.get("cut", ""), m=M, dbin=s.get("dbin", -1),
                            layer=s.get("layer", -1), col=s.get("unit", -1), slot=s.get("slot", -1), pole=s.get("set", ""), partner_col=s.get("partner_col", -1),
                            partner_pole=s.get("partner_pole", ""), n=len(texts), median_position=float(np.median(pos)),
                            median_visible60=float(np.median([min(p, 60) for p in pos])), prompt_chars=len(calls[-1]["prompt"]), **key_extra(s)))
        for k_, c in enumerate(s["ctx"]):
            rr_, p = S.rowpos(c["i"]); draws.append([s["name"], s["arm"], s.get("unit", -1), s.get("slot", -1), s.get("set", ""), int(rr_), int(p), int(C.docs[int(rr_)]), k_, c["comp"]])
    write_jsonl(f"{out}/items_{phase}.jsonl", items)
    with open(f"{out}/key_{phase}.csv", "w", newline="") as g:
        w_ = csv.DictWriter(g, fieldnames=list(keyrows[0])); w_.writeheader(); w_.writerows(keyrows)
    with open(f"{out}/draws_{phase}.csv", "w", newline="") as f:
        w_ = csv.writer(f); w_.writerow(["set_name", "arm", "unit", "slot", "set", "row", "position", "document", "k", "component"]); w_.writerows(draws)
    corpus_words = leak_check(calls, items, set_name_marks)
    rec_ = LC.batches_record(phase, "label", calls, "labeller", "label_schema")
    for b in rec_["batches"]:
        b["id"] = batch_prefix + b["id"][1:]
    assert rec_["template_sha256"] == SHA_LABELLER and rec_["schema_sha256"] == SHA_SCHEMA
    json.dump(rec_, open(f"{out}/batches_{phase}.json", "w"), indent=1, ensure_ascii=False)
    schema = json.load(open(f"{ls}/{rec_['schema']}")); B = rec_["batches"]
    head = MW.pack(B[:n_first], phase, schema, 400000) if n_first else []; groups = head + MW.pack(B[n_first:], phase, schema, 400000); nhead = len(head)
    wd = f"{out}/workflow"; os.makedirs(wd, exist_ok=True); files = []
    for f_ in glob.glob(f"{wd}/{phase}-p*.js"):
        os.remove(f_)
    rel_root = final if final else out
    for k_, g in enumerate(groups, 1):
        d_ = f"{desc}, labelling batches (part {k_}" + (": the 10 measured calls)" if k_ <= nhead else ")")
        js = MW.script(f"labelstudy-prod-{phase}-p{k_}", d_, phase, schema, g); assert len(js.encode()) <= 400000; MW.roundtrip(js, g)
        for b_ in g:
            assert not any(m_ in b_["prompt"] for m_ in set_name_marks)
        open(f"{wd}/{phase}-p{k_}.js", "w").write(js)
        files.append(dict(file=os.path.join(rel_root, "workflow", f"{phase}-p{k_}.js"), bytes=len(js.encode()), sha256=hashlib.sha256(js.encode()).hexdigest(),
                          batches=[b["id"] for b in g], items=[i for b in g for i in b["items"]]))
    wf = dict(phase=phase, tag=None, skipped_done_batches=0, files=files)
    if nhead:
        wf["first_part"] = dict(files=[f["file"] for f in files[:nhead]], purpose="the 10 measured calls (cost measurement), run before the rest",
                                items=[i for f in files[:nhead] for i in f["items"]])
    json.dump(wf, open(f"{wd}/{phase}_workflow.json", "w"), indent=1)
    ch = np.array([len(c["prompt"]) for c in calls])
    return dict(phase=phase, calls=len(calls), per_arm=dict(Counter(s["arm"] for s in sets)), per_arm_third=dict(Counter(f"{s['arm']}|{s.get('dbin', -1)}" for s in sets)),
                parts=len(files), first_part_items=len(files[0]["items"]) if nhead else 0, max_part_bytes=max(f["bytes"] for f in files),
                chars_mean=float(ch.mean()), chars_max=int(ch.max()), est_tokens_total=int(ch.sum() / 3.5), earlier_ids_excluded=len(prev),
                duplicate_renders_within_a_set=sum(len(i["contexts"]) - len(set(i["contexts"])) for i in items),
                labeller_sha256=rec_["template_sha256"], schema_sha256=rec_["schema_sha256"], first_ten_arms=[c["arm"] for c in calls[:n_first]],
                corpus_text_holding_the_words=corpus_words,
                items_sha256=sha_file(f"{out}/items_{phase}.jsonl"), key_sha256=sha_file(f"{out}/key_{phase}.csv"), draws_sha256=sha_file(f"{out}/draws_{phase}.csv"))


def sha256sums(out, extra=()):
    """SHA256SUMS over every output file (sorted) and the scripts that made them."""
    fs = sorted(p for p in glob.glob(f"{out}/**/*", recursive=True) if os.path.isfile(p) and os.path.basename(p) != "SHA256SUMS")
    with open(f"{out}/SHA256SUMS", "w") as f:
        for p in fs:
            f.write(f"{sha_file(p)}  {os.path.relpath(p, out)}\n")
        for p in extra:
            f.write(f"{sha_file(p)}  {os.path.basename(p)} (script)\n")
