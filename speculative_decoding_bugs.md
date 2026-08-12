# Speculative Decoding — Bug Analysis

Bugs and divergence causes found in `speculative_decoding.ipynb`.

---

## Why outputs can differ from the baseline target

Speculative decoding is supposed to be lossless — produce identical token sequences to direct autoregressive generation from the target. When divergence happens, candidates ordered by likelihood:

### Bug 1: fp16 numerical precision (PRIMARY cause)
Both models load with `torch_dtype=torch.float16`. The two paths to the same logit position use different computation orders:

| Path | Where | How logits at position i are computed |
|---|---|---|
| Autoregressive (KV cache) | Baseline `target_model.generate(...)`, and the draft model | Step-by-step; Q is one row; attention is single-row matmul |
| Batched (single forward) | `verify_tokens_vectorized` | All positions at once; attention is `[seq_len, seq_len]` matmul |

In fp32 these are bit-identical. In fp16, CUDA's matmul kernels pick different tile sizes and accumulation orders for the two shapes — rounding errors land in different places. When the top two logits are close (within ~0.05), the argmax flips.

### Bug 2: EOS mid-sequence handling (latent for batch_size=1)
```python
outputs = self.draft_model.generate(
    ...,
    max_new_tokens=num_speculative_tokens,
    pad_token_id=self.draft_model.config.eos_token_id,  # = EOS
)
```

Because `pad_token_id == eos_token_id`, HF `generate()` can return output padded out to `max_new_tokens` with EOS tokens. The verify pass then accepts those padding tokens, and the algorithm appends them all *before* the EOS check fires — producing a sequence longer than the baseline (which stops at EOS).

For `batch_size=1` in current HF Transformers this is mostly latent (generate stops at EOS without padding), but it's brittle: HF version change, batched prompts, or custom stopping criteria can activate it.

### Bug 3: HF `generate()` internal differences
Even ignoring fp16, the autoregressive path uses an internal KV cache with explicit `cache_position` / `position_ids`, while the verify pass calls the model directly with no `past_key_values`. HF has historically had small inconsistencies between these paths.

### Bug 4: Stale `last_logit` after truncation (latent)
```python
accepted_position = min(accepted_position, tokens_remaining)   # may shrink
...
new_token_id = torch.argmax(last_logit, dim=-1)...             # was computed BEFORE the shrink
```

If `accepted_position` is reduced, `last_logit` points to a position past where we actually stopped. Currently the `>= max_tokens` break fires before `last_logit` is used, but any refactor that moves the cap or break can turn this into a real bug.

---

## Concrete EOS-divergence example (Bug 2)

### Setup
- Prompt: `"The cat sat on"` → `[464, 3797, 3332, 319]`, `prompt_length = 4`
- `max_tokens = 50`, `num_speculative_tokens = 5`
- `eos_token_id = 0`, `pad_token_id = 0`

Suppose the natural greedy completion is `" the mat. <EOS>"` → `[262, 2603, 13, 0]`.

### Step 1 — draft generation produces EOS-padded output
```python
outputs = self.draft_model.generate(
    input_ids=[[464, 3797, 3332, 319]],
    max_new_tokens=5,
    do_sample=False,
    pad_token_id=0,
)
```

If HF pads past EOS:
```
outputs      = [[464, 3797, 3332, 319,   262, 2603, 13, 0, 0]]
draft_tokens = [[262, 2603, 13, 0, 0]]
                              ^^^^^ ← post-EOS padding
```

### Step 2 — verification
Target predicts greedily, matches all 5 draft tokens (same model, same input).
`accepted_position = 5`, `accepted_tokens = [262, 2603, 13, 0, 0]`.

### Step 3 — append, then break
```python
input_ids = torch.cat([input_ids, [[262, 2603, 13, 0, 0]]], dim=1)
if self.target_tokenizer.eos_token_id in accepted_tokens:  # True
    break
```

We break — but the post-EOS pad tokens have already been appended.

```
spec_ids = [262, 2603, 13, 0, 0]   # 5 tokens
```

### Step 4 — baseline stops at the real EOS
```
direct_ids = [262, 2603, 13, 0]    # 4 tokens
```

### Step 5 — correctness check fails
```
FAIL: token sequences differ!
   spec   (5 tokens): [262, 2603, 13, 0, 0]
   direct (4 tokens): [262, 2603, 13, 0]
   Length mismatch: spec=5, direct=4
```

### Fix
Truncate at first EOS before appending:
```python
if self.target_tokenizer.eos_token_id in accepted_tokens:
    eos_idx = accepted_tokens.index(self.target_tokenizer.eos_token_id)
    accepted_tokens = accepted_tokens[:eos_idx + 1]
    accepted_position = len(accepted_tokens)
```

### Caveat
For `batch_size=1` on current HF Transformers, `generate()` usually stops at EOS and returns a shorter tensor — so this exact failure may not be active in the notebook. Still worth fixing as defensive coding.

---

## Worked analysis of an observed divergence

### Observed result
Prompt: `'Once upon a time, in a small village near the mountains, there lived'`

- Generated: 50 tokens
- Draft token acceptance rate: 93.33%
- FAIL: token sequences differ

```
spec   text:   ' a young man named Garth. He was a good and honest man, ...'
direct text:   ' a young man named Garth. He was a good-looking young man, ...'

spec   (50): [247, 2872, 637, 4907, 443, 5401, 15, 754, 369, 247, 1175, 285, 8274, ...]
direct (50): [247, 2872, 637, 4907, 443, 5401, 15, 754, 369, 247, 1175, 14, 13565, ...]

First mismatch at position 11: spec=285 (' and'), direct=14 ('-')
```

### Ruling out the EOS bug
- No `0` (= `eos_token_id`) anywhere in either sequence — both were cut off by `max_tokens=50`, not EOS.
- Acceptance rate is 93.33%, not 100% — tokens are actively being rejected, which is the signature of the verify pass disagreeing with the draft.

### Diagnosis: fp16 precision (Bug 1)

Both sequences agree for the first 11 tokens (`' a young man named Garth. He was a good'`), then diverge at position 11: `'-'` vs `' and'`. Both are grammatically valid continuations of `"a good"` — the model's top-2 logits at this position are nearly tied.

For Pythia-1.4b at fp16, the logits might look like:
```
'-'    : 12.812
' and' : 12.797
gap    : 0.015
```

A gap of ~0.015 is well within fp16's rounding noise. The two code paths produce different argmaxes:

- **Autoregressive path** (draft generation + baseline) → picks `'-'`
- **Batched path** (`verify_tokens_vectorized`) → picks `' and'`

### Why the same model gives different answers to itself

This is the subtle part. The target model is invoked along **two different code paths** in the two pipelines, and at fp16 those paths produce different logits at the same position:

| Path | Where it's used | How the logits at position 11 are computed |
|---|---|---|
| **Autoregressive (with KV cache)** | Baseline `target_model.generate(...)` *and* the draft model's `generate_draft_tokens()` | Step-by-step. At step 11, Q is computed for one new token; K,V come from the cache; attention is a single-row matmul. |
| **Batched (single forward pass)** | `verify_tokens_vectorized` — runs `target_model(combined_tokens, ...)` over `[prompt + all draft tokens]` in one shot | All positions at once. Q, K, V are computed for the whole sequence; attention is a `[seq_len, seq_len]` matmul. |

In fp32 these two paths are bit-identical at position 11. In fp16 they aren't — CUDA's matmul kernels pick different tile sizes / accumulation orders for the two shapes, and the rounding errors land in different places. When the top two logits are 0.015 apart, that's enough to flip the argmax.

### Trace through speculative decoding's first iteration
1. Draft (autoregressive) picks `'-'` at slot 11 → `draft_tokens[0, 11] = 14`
2. Target (batched) predicts `target_predictions[11] = 285` (`' and'`) — different due to fp16
3. Rejection: `285 == 14` is False, so the draft token is rejected
4. Replacement: `last_logit = target_logits[11]`, `argmax = 285` → spec sequence gets `' and'`
5. From here every subsequent position is conditioned on different history → totally different story

### Why the acceptance rate is exactly 93.33%
`93.33% = 14/15`. With `num_speculative_tokens=15` and 50 tokens generated:
```
4 iterations × 15 drafted = 60 proposed
4 iterations × 14 accepted = 56 accepted
56 / 60 = 93.33%
4 × (14 + 1 bonus/correction) = 60 tokens, truncated to 50
```

One near-tied logit per ~15-token window — plausible for open-ended creative prompts.

### Confirmation test
Switch both models to fp32:
```python
torch_dtype=torch.float32
```
Expect acceptance rate → 100% and all correctness checks to pass. Generation will be ~2× slower per token; that's expected.

### Diagnostic print at first divergence
```python
top2 = torch.topk(last_logit, 2)
print(f"  top-2 logits: {top2.values.tolist()}  ids: {top2.indices.tolist()}")
print(f"  gap: {(top2.values[0] - top2.values[1]).item():.4f}")
```
Gap < ~0.05 → fp16 tie-break territory.

### Partial mitigations if staying in fp16
- Use `torch.bfloat16` instead of `torch.float16` — same range as fp32, slightly more robust in attention.
- Cap `num_speculative_tokens` lower (e.g., 5) — shorter batched verify passes diverge less.
- Accept that fp16 speculative decoding is lossless in expectation but not bit-exact.
