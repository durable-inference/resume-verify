"""Does resuming an interrupted generation reproduce the uninterrupted one on real vLLM?

For each prompt:
  1. Baseline: stream a greedy chat completion and record every chunk (reasoning, content, token ids).
  2. Cut the stream at several chunk boundaries, as a checkpoint would.
  3. Resume two ways and compare the stitched result with the baseline:
     A. text: what llm-d-async PR #525 does for chat. Append an assistant message with the partial
        content and reasoning, set continue_final_message=true and add_generation_prompt=false.
     B. token: /v1/completions with prompt = prompt_token_ids + generated ids so far. This is the
        best case, and it separates numeric nondeterminism from template or retokenization effects.

Usage: python resume_check.py --base-url http://localhost:8000 --model Qwen/Qwen3-1.7B --out results.jsonl
"""

import argparse
import json
import sys
import time

import requests

PROMPTS = [
    ("math", "A train leaves at 3:40 pm and travels 210 km at 84 km/h. When does it arrive? Explain briefly.", True),
    ("logic", "Alice is older than Bob. Carol is younger than Bob. Dave is older than Alice. Who is youngest?", True),
    ("code", "Write a Python function that returns the k most frequent words in a string, with a docstring.", True),
    ("count", "How many times does the letter r appear in 'strawberry raspberry'? Show your counting.", True),
    ("plan", "Give a 5-step plan to migrate a REST service from MySQL to PostgreSQL with zero downtime.", True),
    ("explain", "Explain compare-and-set in two short paragraphs, with one example.", True),
    ("nothink_list", "List eight prime numbers greater than 100, one per line, then sum them.", False),
    ("nothink_prose", "Write a short paragraph about why rolling deploys can drop in-flight requests.", False),
    ("nothink_json", "Return a JSON object describing a book with title, author, year, and three tags.", False),
    ("nothink_ws", "Write a haiku, then a blank line, then a limerick, each line indented by two spaces.", False),
]

CUT_FRACTIONS = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95]


def stream(url, body):
    """POST a streaming request; return the parsed chunks."""
    chunks = []
    with requests.post(url, json=body, stream=True, timeout=600) as r:
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            chunks.append(json.loads(data))
    return chunks


def fold_chat(chunks):
    """Fold chat chunks into per-chunk records and totals."""
    steps, prompt_ids, finish = [], None, None
    for c in chunks:
        if c.get("prompt_token_ids") and prompt_ids is None:
            prompt_ids = c["prompt_token_ids"]
        for ch in c.get("choices", []):
            if ch.get("prompt_token_ids") and prompt_ids is None:
                prompt_ids = ch["prompt_token_ids"]
            d = ch.get("delta") or {}
            r = d.get("reasoning") or d.get("reasoning_content") or ""
            t = d.get("content") or ""
            ids = ch.get("token_ids") or []
            if r or t or ids:
                steps.append({"r": r, "t": t, "ids": list(ids)})
            finish = ch.get("finish_reason") or finish
    return {
        "steps": steps,
        "reasoning": "".join(s["r"] for s in steps),
        "content": "".join(s["t"] for s in steps),
        "ids": [i for s in steps for i in s["ids"]],
        "prompt_ids": prompt_ids,
        "finish": finish,
    }


def fold_completion(chunks):
    text, ids, finish = "", [], None
    for c in chunks:
        for ch in c.get("choices", []):
            text += ch.get("text") or ""
            ids += ch.get("token_ids") or []
            finish = ch.get("finish_reason") or finish
    return {"text": text, "ids": ids, "finish": finish}


def detok(args, ids):
    r = requests.post(f"{args.base_url}/detokenize", json={"model": args.model, "tokens": ids}, timeout=60)
    return r.json().get("prompt") if r.status_code == 200 else f"<detokenize {r.status_code}>"


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def run(args):
    chat_url = f"{args.base_url}/v1/chat/completions"
    comp_url = f"{args.base_url}/v1/completions"
    out = open(args.out, "w", encoding="utf-8")
    dumped_raw = False

    for name, prompt, think in PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        common = {
            "model": args.model,
            "temperature": 0,
            "stream": True,
            "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        raw = stream(chat_url, {**common, "messages": messages, "max_tokens": args.max_tokens})
        if not dumped_raw:
            with open(args.out + ".raw_first.json", "w", encoding="utf-8") as f:
                json.dump(raw[:3] + raw[-2:], f, indent=1)
            dumped_raw = True
        base = fold_chat(raw)
        n = len(base["ids"])
        if n == 0 or base["prompt_ids"] is None:
            sys.exit(f"{name}: no token ids in the stream; check return_token_ids support (see .raw_first.json)")

        # Cut only at chunk boundaries: that is what a checkpoint can see.
        bounds, acc = [], 0
        for s in base["steps"]:
            acc += len(s["ids"])
            bounds.append(acc)
        cut_steps = sorted({min(range(len(bounds)), key=lambda i: abs(bounds[i] - f * n)) for f in CUT_FRACTIONS})

        for ci in cut_steps:
            k = bounds[ci]
            if k >= n:
                continue
            done = base["steps"][: ci + 1]
            part_r = "".join(s["r"] for s in done)
            part_t = "".join(s["t"] for s in done)
            in_reasoning = part_t == "" and part_r != ""
            rec = {"prompt": name, "think": think, "n_tokens": n, "cut_token": k,
                   "cut_in": "reasoning" if in_reasoning else "content",
                   "batch_invariant": args.batch_invariant}

            # A. text continuation, the way PR #525 builds it for chat.
            assistant = {"role": "assistant", "content": part_t}
            if part_r:
                assistant["reasoning"] = part_r
            try:
                a = fold_chat(stream(chat_url, {
                    **common, "messages": messages + [assistant], "max_tokens": n - k,
                    "continue_final_message": True, "add_generation_prompt": False}))
                got_r, got_t = part_r + a["reasoning"], part_t + a["content"]
                rec["A_reasoning_equal"] = got_r == base["reasoning"]
                rec["A_content_equal"] = got_t == base["content"]
                rec["A_equal"] = rec["A_reasoning_equal"] and rec["A_content_equal"]
                # When the baseline hit max_tokens, a different token count can cut the text elsewhere.
                rec["A_prefix_consistent"] = (got_r.startswith(base["reasoning"]) or base["reasoning"].startswith(got_r)) and \
                    (got_t.startswith(base["content"]) or base["content"].startswith(got_t))
                rec["base_finish"], rec["A_finish"] = base["finish"], a["finish"]
                rec["A_reasoning_diff_at"] = first_diff(got_r, base["reasoning"])
                rec["A_content_diff_at"] = first_diff(got_t, base["content"])
                rec["A_ids_diff_at"] = first_diff(base["ids"][:k] + a["ids"], base["ids"])
                # Deterministic check: is the re-rendered prompt exactly the original prompt plus the generated ids?
                want_prompt = base["prompt_ids"] + base["ids"][:k]
                if a["prompt_ids"]:
                    rec["A_prompt_equal"] = a["prompt_ids"] == want_prompt
                    pd = first_diff(a["prompt_ids"], want_prompt)
                    rec["A_prompt_diff_at"] = pd
                    rec["A_prompt_len_delta"] = len(a["prompt_ids"]) - len(want_prompt)
                    if pd is not None:
                        lo = max(0, pd - 3)
                        rec["A_prompt_tail_got"] = detok(args, a["prompt_ids"][lo:pd + 8])
                        rec["A_prompt_tail_want"] = detok(args, want_prompt[lo:pd + 8])
                if not rec["A_equal"]:
                    rec["A_sample"] = {"want_r": base["reasoning"][len(part_r):][:160], "got_r": a["reasoning"][:160],
                                       "want_t": base["content"][len(part_t):][:160], "got_t": a["content"][:160]}
            except Exception as e:  # report and keep going
                rec["A_error"] = str(e)[:300]

            # C. PR #525 token_exact mode: the same text request plus kv_transfer_params.prompt_token_ids.
            try:
                c = fold_chat(stream(chat_url, {
                    **common, "messages": messages + [assistant], "max_tokens": n - k,
                    "continue_final_message": True, "add_generation_prompt": False,
                    "kv_transfer_params": {"prompt_token_ids": base["prompt_ids"] + base["ids"][:k]}}))
                rec["C_equal"] = (part_r + c["reasoning"] == base["reasoning"]) and (part_t + c["content"] == base["content"])
                rec["C_prompt_equal"] = c["prompt_ids"] == base["prompt_ids"] + base["ids"][:k] if c["prompt_ids"] else None
                rec["C_ids_diff_at"] = first_diff(base["ids"][:k] + c["ids"], base["ids"])
            except Exception as e:
                rec["C_error"] = str(e)[:300]

            # B. token continuation: the best case.
            try:
                b = fold_completion(stream(comp_url, {
                    "model": args.model, "temperature": 0, "stream": True, "return_token_ids": True,
                    "prompt": base["prompt_ids"] + base["ids"][:k], "max_tokens": n - k}))
                rec["B_ids_equal"] = base["ids"][:k] + b["ids"] == base["ids"]
                rec["B_ids_diff_at"] = first_diff(base["ids"][:k] + b["ids"], base["ids"])
            except Exception as e:
                rec["B_error"] = str(e)[:300]

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{name:14} k={k:4}/{n:<4} {rec['cut_in']:9} A={rec.get('A_equal', 'ERR')!s:5} "
                  f"B={rec.get('B_ids_equal', 'ERR')!s:5}", flush=True)
    out.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--batch-invariant", default="0")
    p.add_argument("--out", default="results.jsonl")
    t0 = time.time()
    run(p.parse_args())
    print(f"done in {time.time() - t0:.0f}s")
