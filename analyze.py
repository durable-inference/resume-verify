"""Summarize resume_check.py results. Usage: python analyze.py results_bi0.jsonl [results_bi1.jsonl ...]"""

import json
import statistics
import sys
from collections import defaultdict


def offset(diff_at, k):
    """Tokens after the cut where the stitched output first differs from the baseline."""
    return None if diff_at is None else diff_at - k


def fmt_offsets(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    return f"median {statistics.median(xs):.0f}, min {min(xs)}, n={len(xs)}"


for path in sys.argv[1:]:
    recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    print(f"\n=== {path}: {len(recs)} resumes, batch_invariant={recs[0]['batch_invariant'] if recs else '?'}")
    groups = defaultdict(list)
    for r in recs:
        cut_in = r["cut_in"]
        groups[cut_in].append(r)
        groups["ALL"].append(r)
    print(f"{'cut in':10} {'n':>3}  {'A text ==':>9}  {'B token ==':>10}  {'A prompt ==':>11}  A diverges after cut / B diverges after cut")
    for g in ["reasoning", "content", "ALL"]:
        rs = groups.get(g, [])
        if not rs:
            continue
        a = sum(bool(r.get("A_equal")) for r in rs)
        b = sum(bool(r.get("B_ids_equal")) for r in rs)
        ap = [r["A_prompt_equal"] for r in rs if "A_prompt_equal" in r]
        ap_s = f"{sum(ap)}/{len(ap)}" if ap else "n/a"
        ao = [offset(r.get("A_ids_diff_at"), r["cut_token"]) for r in rs]
        bo = [offset(r.get("B_ids_diff_at"), r["cut_token"]) for r in rs]
        print(f"{g:10} {len(rs):>3}  {a:>4}/{len(rs):<4}  {b:>5}/{len(rs):<4}  {ap_s:>11}  A: {fmt_offsets(ao)} | B: {fmt_offsets(bo)}")
        if any("C_ids_diff_at" in r or "C_error" in r for r in rs):
            c_ids = sum(r.get("C_ids_diff_at", -1) is None for r in rs)
            c_txt = sum(bool(r.get("C_equal")) for r in rs)
            c_pr = sum(bool(r.get("C_prompt_equal")) for r in rs)
            c_err = sum("C_error" in r for r in rs)
            print(f"{'':10}      C token_exact: ids == {c_ids}/{len(rs)}, text split == {c_txt}/{len(rs)}, prompt == {c_pr}/{len(rs)}, errors {c_err}")

    worse = [r for r in recs if r.get("B_ids_equal") and not r.get("A_equal")]
    print(f"\nB matched but A did not: {len(worse)}")
    for r in worse[:6]:
        print(f"  {r['prompt']} k={r['cut_token']} in {r['cut_in']}: prompt_equal={r.get('A_prompt_equal')} "
              f"len_delta={r.get('A_prompt_len_delta')}")
    bad_prompt = [r for r in recs if r.get("A_prompt_equal") is False]
    print(f"\nRe-rendered prompt != original prompt + generated ids: {len(bad_prompt)}/{sum('A_prompt_equal' in r for r in recs)}")
    for r in bad_prompt[:8]:
        print(f"  {r['prompt']} k={r['cut_token']} in {r['cut_in']} len_delta={r.get('A_prompt_len_delta')}")
        print(f"     want: {r.get('A_prompt_tail_want')!r}")
        print(f"     got : {r.get('A_prompt_tail_got')!r}")
    errs = [r for r in recs if "A_error" in r or "B_error" in r]
    if errs:
        print(f"\nErrors: {len(errs)}; first: {errs[0].get('A_error') or errs[0].get('B_error')}")
