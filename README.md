# resume-verify

This harness checks, against a real vLLM server, whether a resumed generation reproduces the uninterrupted one. It was built to validate resumable generation in [llm-d](https://github.com/llm-d): [llm-d/llm-d-async#519](https://github.com/llm-d/llm-d-async/issues/519) and draft PR [#525](https://github.com/llm-d/llm-d-async/pull/525).

For each prompt, the harness streams a greedy completion, cuts it at several chunk boundaries (the points a checkpoint can see), resumes it, and compares the stitched output with the uninterrupted output. It resumes in three ways:

- **A. text**: the PR #525 default for chat. An assistant message carries the partial `content` and `reasoning`, sent with `continue_final_message=true`.
- **C. token_exact**: the PR #525 `resume.token_exact` mode. It sends the same request with `kv_transfer_params.prompt_token_ids` added.
- **B. token**: `/v1/completions` with prompt token ids plus generated ids. This is the reference best case.

## Results

vLLM 0.35.0, Qwen/Qwen3-1.7B with `--reasoning-parser qwen3`, `VLLM_BATCH_INVARIANT=1`, 60 resumes:

| resume method | cut during reasoning | cut during content |
|---|---|---|
| A. text (default) | **0/33** identical | 27/27 |
| C. token_exact | **33/33** identical | 27/27 |
| B. token | 33/33 identical | 27/27 |

- With batch invariance on, a token-exact resume reproduces the uninterrupted output token for token. The uninterrupted output can therefore serve as a test oracle.
- Text resume closes the reasoning block. Qwen3's template renders `\n</think>\n\n` after the partial reasoning, so the model stops reasoning and answers. The response is still a 200.
- With batch invariance off, even token-exact resumes diverge: 38 of 60 did, a median of 68 tokens after the cut (88 for cuts made during reasoning). The cause is numeric, not resume logic.

The findings, caveats, and gaps are in [RESULTS.md](RESULTS.md). The raw per-resume records are in [results/](results/). The batch-invariance-off run (`results_bi0.jsonl`) predates method C.

## Reproduce

These steps need a CUDA GPU on Linux or WSL2. The 1.7B model fits in about 10 GB.

```bash
uv venv vllm-env --python 3.12 && uv pip install --python vllm-env/bin/python vllm
VLLM_BATCH_INVARIANT=1 vllm-env/bin/vllm serve Qwen/Qwen3-1.7B \
    --reasoning-parser qwen3 --max-model-len 8192 --gpu-memory-utilization 0.6 &
bash wait_ready.sh vllm.log            # or poll http://localhost:8000/v1/models
vllm-env/bin/python resume_check.py --model Qwen/Qwen3-1.7B --batch-invariant 1 --out results/results_bi1.jsonl
python analyze.py results/results_bi1.jsonl
```

To print the chat template's assistant branch and see how a partial assistant message is rendered, run `python show_template.py`.

## Authors

Yichen Zhou ([@YichenZhou113](https://github.com/YichenZhou113)) and Adalyn Lou ([@HomieL](https://github.com/HomieL)).

## License

Apache-2.0
