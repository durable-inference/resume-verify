# Resume correctness on real vLLM: results (2026-12-12)

**Setup.** vLLM 0.35.0 on an RTX 4090 under WSL2, Qwen/Qwen3-1.7B, `--reasoning-parser qwen3`, greedy
decoding (temperature 0). Ten prompts: six with thinking on and four with thinking off. Each baseline
was cut at six chunk boundaries (5% to 95% of its tokens), for 60 resumes per run. Script:
`resume_check.py`. Summary: `analyze.py`.

**Resume methods.**

- **A. text**: llm-d-async PR #525 default for chat. An assistant message carries the partial
  `content` and `reasoning`, with `continue_final_message=true` and `add_generation_prompt=false`.
- **C. token_exact**: PR #525 `resume.token_exact: true`. Same request as A, plus
  `kv_transfer_params.prompt_token_ids` = prompt ids + generated ids.
- **B. token**: `/v1/completions` with prompt = prompt ids + generated ids. Reference best case.

## Results

| | cut in reasoning | cut in content | all |
|---|---|---|---|
| **Batch invariance off** (`results/results_bi0.jsonl`) | | | |
| A text: identical output | 0/32 | 20/28 | 20/60 |
| B token: identical output | 2/32 | 20/28 | 22/60 |
| A: re-rendered prompt = prompt + generated ids | 0/32 | 28/28 | 28/60 |
| **Batch invariance on** (`VLLM_BATCH_INVARIANT=1`, `results/results_bi1.jsonl`) | | | |
| A text: identical output | **0/33** | 27/27 | 27/60 |
| C token_exact: identical token ids | **33/33** | 27/27 | **60/60** |
| B token: identical token ids | 33/33 | 27/27 | 60/60 |

The split between the reasoning and content rows depends on where the chunk boundaries fall, so the
two runs differ slightly (32/28 vs 33/27).

## Findings

1. **Token-exact resume works on real vLLM.** With batch invariance on, C and B reproduce the
   uninterrupted output token for token in 60/60 resumes. That makes the uninterrupted output a usable
   test oracle for resume.
2. **Text resume closes the reasoning block.** Qwen3's chat template renders the final assistant
   message as `<think>\n{reasoning}\n</think>\n\n{content}`, even with `continue_final_message`. A cut
   during reasoning therefore resumes with `</think>` already in the prompt (A prompt mismatch 0/33,
   always the extra `\n</think>\n\n`). The model stops reasoning and answers at once. In the math prompt,
   the baseline was catching its own mistake at the cut ("Wait, that doesn't match my previous
   answer"); the resumed run skipped straight to the answer. The response still comes back as a 200.
3. **This is known to the PR author, and it is the default.** The PR #525 design notes say
   `token_exact` exists to keep `<think>` open on templates like Qwen3. But `token_exact` defaults to
   off (`ResumeConfig.IsTokenExact`, `pipeline/resume.go`). With resume enabled and default settings,
   reasoning models get finding 2.
4. **vLLM supports the mechanism.** In vLLM 0.35.0, `kv_transfer_params.prompt_token_ids` replaces
   chat rendering (`renderers/online_renderer.py`). It is ignored when `echo` or `return_prompt_text` is
   set, or when the messages contain media; in those cases the conversation is rendered again, so
   finding 2 returns.
5. **Without batch invariance, even a perfect resume diverges.** B first differs from the baseline a
   median of 68 tokens after the cut across the 38 of 60 resumes that
   diverged (88 for cuts made during reasoning). This is numeric (prefill vs decode, batch shape), not a resume
   bug. Production should not expect identical output; tests need `VLLM_BATCH_INVARIANT=1`.
6. **No retokenization drift in text mode for cuts in content.** The re-rendered prompt matched 28/28
   and 27/27. This held only for this model and these prompts.

## Not covered yet

- Other templates: DeepSeek-R1 distills, gpt-oss (harmony), GLM, Kimi.
- Tool calls cut mid-call.
- Resume on a different replica with a cold prefix cache.
- Concurrent load.
- The actual llm-d-async worker path. This harness sends the continuation requests directly; it does
  not run PR #525's Go code.
- Only one model, at 1.7B, and 10 prompts.
