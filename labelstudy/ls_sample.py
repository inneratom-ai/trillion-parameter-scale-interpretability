"""Label-study sampler (labelfree.md Addenda 3, 3c amendment, 3g, 3h B-D, 3j). Pure functions on flat position indices.

A flat index i addresses (row, position) as row = i // 127, position = 1 + i % 127 (positions 1..127 of a label-pool row; rows are
label documents in docs.csv label order, or the first n of them for a pass). Ascending flat index is (row, position) order, so
"ties broken by (row, position)" means ties go to the smaller flat index.
"""
import math
import numpy as np

NP = 127  # positions per row (1..127)


def rowpos(i):
    i = np.asarray(i); return i // NP, 1 + i % NP


def side_of(a):
    """polymoe's per-neuron sign rule (lf_measures / lf_a2_score): the side whose q99.9 of the positive part is larger."""
    qp = np.quantile(np.maximum(a, 0), 0.999); qn = np.quantile(np.maximum(-a, 0), 0.999)
    return 1.0 if qp >= qn else -1.0


def top_abs(a, n):
    """flat indices of the n largest |a|, ties at the boundary to the earlier (row, position); returned sorted by (-|a|, index)."""
    ab = np.abs(np.asarray(a, np.float64)); n = min(n, len(ab))
    if n == 0:
        return np.zeros(0, np.int64)
    v = np.partition(ab, len(ab) - n)[len(ab) - n]
    above = np.flatnonzero(ab > v); tie = np.flatnonzero(ab == v)[: n - len(above)]
    idx = np.concatenate([above, tie]); return idx[np.lexsort((idx, -ab[idx]))]


def poles_3g(a, n_strong):
    """3g / 3h D: strong firings = the top n_strong positions by |a|; pole +1 holds those with a > 0, pole -1 those with a < 0."""
    t = top_abs(a, n_strong); a = np.asarray(a)
    return {1: np.sort(t[a[t] > 0]), -1: np.sort(t[a[t] < 0])}


def n_rows(idx):
    return len(np.unique(np.asarray(idx) // NP))


def eligible(idx, min_n, min_rows):
    return len(idx) >= min_n and n_rows(idx) >= min_rows


def dedupe(idx, key):
    """collapse contexts with an identical rendered string to one (3h B), keeping the earliest (row, position)."""
    seen = set(); out = []
    for i in np.sort(np.asarray(idx)):
        k = key(int(i))
        if k not in seen:
            seen.add(k); out.append(int(i))
    return np.array(out, np.int64)


def take_distinct_rows(cands, n, rng, used_rows, used_keys=None, key=None):
    """n contexts from cands (random order from rng), each from a row not in used_rows and not yet taken; updates used_rows.
    Returns the list in draw order, or None if it cannot be filled."""
    out = []
    for i in rng.permutation(np.asarray(cands, np.int64)):
        r = int(i) // NP
        if r in used_rows:
            continue
        if key is not None and used_keys is not None:
            k = key(int(i))
            if k in used_keys:
                continue
            used_keys.add(k)
        used_rows.add(r); out.append(int(i))
        if len(out) == n:
            return out
    return None


def deciles(fX, fY):
    """pooled magnitude deciles of the two sides' strong firings: rank the pooled values (ties by side, then by order given) and
    cut the ranks into ten equal parts. Returns (decile of each X value, decile of each Y value)."""
    v = np.concatenate([fX, fY]); s = np.concatenate([np.zeros(len(fX)), np.ones(len(fY))]); o = np.arange(len(v))
    rank = np.empty(len(v), np.int64); rank[np.lexsort((o, s, v))] = np.arange(len(v))
    d = (10 * rank) // len(v)
    return d[: len(fX)], d[len(fX):]


def largest_remainder(w, n):
    w = np.asarray(w, np.float64); q = n * w / w.sum(); c = np.floor(q).astype(int); r = n - c.sum()
    if r > 0:
        c[np.lexsort((np.arange(len(q)), -(q - c)))[:r]] += 1
    return c


def decile_counts(dX, dY, n=20):
    """3h C: a_d, b_d = the two sides' shares in decile d; each set's count in d = n * min(a_d, b_d) / sum_d min(a_d, b_d), rounded by
    largest remainder (ties to the lower decile)."""
    a = np.bincount(dX, minlength=10) / len(dX); b = np.bincount(dY, minlength=10) / len(dY); w = np.minimum(a, b)
    return largest_remainder(w, n) if w.sum() > 0 else None  # no decile shared by both sides: no matched draw exists


ATTEMPTS = 100


def matched_replicate(X, fX, Y, fY, rng, r, n=20, key=None, attempts=ATTEMPTS):
    """matched_replicate_once, retried up to `attempts` times from the same generator (deterministic). Operational meaning of
    "a replicate that cannot be filled" (3h C): no fill in `attempts` random greedy draws. The result records the attempt used."""
    for t in range(attempts):
        out = matched_replicate_once(X, fX, Y, fY, rng, r, n, key)
        if out is not None:
            out["attempt"] = t; return out
    return None


def matched_replicate_once(X, fX, Y, fY, rng, r, n=20, key=None):
    """one magnitude-matched replicate of 3h C: sets X, X', Y, Y' of n contexts each, equal decile counts, each set from distinct
    rows, all four pairwise row-disjoint, and no rendered string repeated across them (key). The side drawn first is X for even r and
    Y for odd r; the other side draws from rows not yet used. Returns dict(X=, X2=, Y=, Y2=, counts=) or None (replicate missing)."""
    X = np.asarray(X); Y = np.asarray(Y); dX, dY = deciles(np.asarray(fX), np.asarray(fY)); cnt = decile_counts(dX, dY, n)
    if cnt is None:
        return None
    used_rows, used_keys = set(), (set() if key else None); out = dict(counts=cnt.tolist())
    order = (("X", X, dX), ("Y", Y, dY)) if r % 2 == 0 else (("Y", Y, dY), ("X", X, dX))
    for name, C, D in order:
        for nm in (name, name + "2"):
            got = []
            for d in range(10):
                if cnt[d] == 0:
                    continue
                t = take_distinct_rows(C[D == d], int(cnt[d]), rng, used_rows, used_keys, key)
                if t is None:
                    return None
                got += t
            out[nm] = got
    return out


def arm_a(cands, rng, n=20, key=None):
    """3g arm A: n strong contexts from distinct documents (rows)."""
    return take_distinct_rows(cands, n, rng, set(), set() if key else None, key)


def c1_draw(strong, N, rng, n=20, key=None):
    """3g C1: n random label-pool positions (distinct rows) where the neuron is not strong."""
    bad = set(int(i) for i in strong); used_rows, used_keys, out = set(), set(), []
    for _ in range(100000):
        i = int(rng.integers(N)); r = i // NP
        if i in bad or r in used_rows:
            continue
        if key is not None:
            k = key(i)
            if k in used_keys:
                continue
            used_keys.add(k)
        used_rows.add(r); out.append(i)
        if len(out) == n:
            return out
    return None


def c2b_draw(A, B, rng, nA=15, nB=5, key=None):
    """3g C2b: nA strong contexts of pole A and nB of partner pole B, all from distinct rows, the components row-disjoint."""
    used_rows, used_keys = set(), (set() if key else None)
    a = take_distinct_rows(A, nA, rng, used_rows, used_keys, key)
    if a is None:
        return None
    b = take_distinct_rows(B, nB, rng, used_rows, used_keys, key)
    return None if b is None else (a, b)


def c0_types(tok_flat, min_freq=40, min_rows=20):
    """token types with label-pool frequency >= min_freq (positions 1..127) present in >= min_rows distinct rows, ascending id."""
    t = np.asarray(tok_flat); u, c = np.unique(t, return_counts=True); ok = []
    for x in u[c >= min_freq]:
        if n_rows(np.flatnonzero(t == x)) >= min_rows:
            ok.append(int(x))
    return ok


def c0_draw(tok_flat, types, rng, n=20, key=None):
    """3g C0: one token type drawn uniformly from `types`, then n of its occurrences from distinct rows."""
    t = np.asarray(tok_flat)
    for _ in range(50):
        x = int(types[int(rng.integers(len(types)))])
        got = take_distinct_rows(np.flatnonzero(t == x), n, rng, set(), set() if key else None, key)
        if got is not None:
            return x, got
    return None


def split_eligible(strong_idx, in_group, min_n=40, min_rows=40):
    """H1: a split X/Y is eligible if each side has >= min_n strong firings in >= min_rows distinct rows."""
    s = np.asarray(strong_idx); g = np.asarray(in_group, bool)
    return eligible(s[g], min_n, min_rows) and eligible(s[~g], min_n, min_rows)


def n_strong_3g(n_positions, frac=0.001):
    return int(math.ceil(frac * n_positions))
