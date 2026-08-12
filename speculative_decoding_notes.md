# Speculative Decoding — Study Notes

Reference notes for `speculative_decoding.ipynb`. Covers concepts encountered while reading the implementation and the bugs/divergences observed while running it.

---

## 1. `tokenizer.pad_token`

### What it is
A **pad token** is a special placeholder used to fill out sequences so that all sequences in a batch have the same length. In the notebook:

```python
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
...
model.config.pad_token_id = tokenizer.pad_token_id
```

Many causal LLMs (Pythia, GPT-2, LLaMA) are trained without a dedicated pad token — they only need EOS — so `tokenizer.pad_token` is `None` by default. Setting it to `tokenizer.eos_token` is a safe fallback.

### Why it's useful in this notebook
1. **Avoids errors during tokenization with `padding=True`.** Without it, HuggingFace raises `ValueError: Asking to pad but the tokenizer does not have a padding token`.
2. **Silences `generate()` warnings** and ensures clean stopping behavior.
3. **Lets the attention mask exclude padding from computation.** The mask only makes sense if there's a known pad ID marking padded slots.
4. **Pythia-specific:** `EleutherAI/pythia-1.4b-deduped`'s tokenizer ships with no pad token, so the guard is required.

---

## 2. Why padding is needed at all

### Tensors must be rectangular
Neural networks operate on tensors with fixed shape. A batch is `[batch_size, seq_len]` — every row must have the same number of columns. Three prompts of length 2, 5, 1 cannot stack as a tensor unless the shorter ones are padded to length 5:

```
[15496,   995,   PAD,   PAD,   PAD]
[  464,  2003,   286,  9552,   318]
[17250,   PAD,   PAD,   PAD,   PAD]
```

### Why the requirement exists
- **GPUs are SIMD machines.** Parallelism requires regular grids — every lane must do the same work.
- **Matrix multiplications need fixed dimensions.** A transformer layer is `X @ W` with `X` of shape `[batch, seq_len, hidden]`.
- **Memory layout is contiguous.** The address formula `i * seq_len + j` only works with uniform `seq_len`.

### `attention_mask` is the companion
Padding wastes compute and would pollute attention scores. The mask tells the model to ignore padded positions by setting attention scores at masked positions to `-inf` before softmax. Shape stays rectangular (GPU happy); math behaves as if padding wasn't there.

---

## 3. Understanding `dim=1` and `dim=-1`

### Counting dimensions
Dimensions are numbered from the outside in, starting at 0. Negative indices count from the right:

```
shape = [2, 3, 4]
         ↑  ↑  ↑
       dim=0 dim=1 dim=2
       dim=-3 dim=-2 dim=-1
```

`dim=-1` always means the last axis, regardless of how many dims the tensor has. Useful for operations like `softmax` that should act on the "feature" axis at the end.

### For a 2D `[batch_size, seq_len]` tensor
- `dim=0` = batch axis (which sequence)
- `dim=1` = sequence axis (which token within the sequence)
- `dim=1` and `dim=-1` mean the same thing for a 2D tensor

### What `torch.cat((input_ids, draft_tokens), dim=1)` does
`torch.cat` glues tensors along the specified axis. `dim=1` means "concatenate along the sequence axis" — append the draft tokens to the end of the existing sequence.

```
input_ids    [1, 5]   [[ p0, p1, p2, p3, p4 ]]
draft_tokens [1, 3]   [[ d0, d1, d2 ]]

cat dim=1    [1, 8]   [[ p0, p1, p2, p3, p4, d0, d1, d2 ]]
```

**Rule:** the dim you pass is the one that grows; all other dims must already match.

`dim=0` would try to stack as separate batch rows, which requires `seq_len` to match (5 vs 3 → error).

---

## 4. What `logits = outputs.logits` means

### What logits are
The raw, unnormalized scores a neural network outputs before they're turned into probabilities. For a language model, at every position the model produces one score per token in the vocabulary.

```
input tokens  →  model  →  logits  →  softmax  →  probabilities  →  pick a token
                          (raw)               (sum to 1)
```

For greedy decoding (notebook's choice), softmax is unnecessary — `argmax(logits)` picks the same token since softmax is monotonic.

### Why models return logits, not probabilities
- **Numerical stability:** `cross_entropy(logits, labels)` is more stable than `log(softmax(x))`.
- **Flexibility:** downstream code can apply temperature, top-k, top-p, or just `argmax`.
- **Speed:** skip softmax when not needed.

### Shape
```
logits.shape = [batch_size, seq_len, vocab_size]
```

For Pythia with batch=1, prompt length L, draft length k: `[1, L+k, 50304]`.

### Key insight for speculative decoding
The logits at position `i` predict the token at position `i+1`. That's why `verify_tokens_vectorized` indexes:

```python
target_logits = logits[0, input_length - 1 : input_length + draft_length, :]
target_predictions = torch.argmax(target_logits, dim=-1)
```

`input_length - 1` is the position that predicts the first draft token. `dim=-1` picks the highest-scoring token across the vocab axis.

---

## 5. Greedy speculative decoding vs the paper's stochastic algorithm

### The paper (Leviathan et al. 2022 / Chen et al. 2023)
- Accept draft token `x` with probability `min(1, p(x)/q(x))` where `p` = target, `q` = draft.
- If rejected, **resample** from adjusted distribution `p'(x) = normalize(max(0, p(x) - q(x)))`.

This stochastic machinery exists to preserve the target's sampling distribution when using temperature/top-k/top-p.

### What this notebook does instead
Both models use pure greedy:
- `do_sample=False` in draft generation
- `argmax` for both verification and rejection replacement

### Why this is not a conflict — it's the greedy specialization
Treat greedy decoding as sampling from a one-hot distribution. Plug into the paper's algorithm:

**Case 1: `x_d == x_t` (agreement).** `p(x_d) = 1`, `q(x_d) = 1`, accept prob = 1 → always accept.

**Case 2: `x_d != x_t` (disagreement).** `p(x_d) = 0`, accept prob = 0 → always reject.
The adjusted distribution `p'(x) = normalize(max(0, p(x) - q(x)))` becomes one-hot at `x_t` (target's argmax).
"Resample from `p'`" = pick target's argmax, which is exactly what the code does.

### When the implementation would be wrong
If `do_sample=True` or temperature > 0 or top-p < 1, this code would silently bias the output. The accept-iff-argmax-matches rule rejects valid samples; the replacement step throws away the target's distribution. To support sampling, you'd need the full `min(1, p(x)/q(x))` check and `normalize(max(0, p - q))` sampling.

---

## 6. Why outputs can differ from the baseline target

Speculative decoding is supposed to be lossless — produce identical token sequences to direct autoregressive generation from the target. When divergence happens, candidates ordered by likelihood:

### 6.1. fp16 numerical precision (PRIMARY cause)
Both models load with `torch_dtype=torch.float16`. The two paths to the same logit position use different computation orders:

| Path | Where | How logits at position i are computed |
|---|---|---|
| Autoregressive (KV cache) | Baseline `target_model.generate(...)`, and the draft model | Step-by-step; Q is one row; attention is single-row matmul |
| Batched (single forward) | `verify_tokens_vectorized` | All positions at once; attention is `[seq_len, seq_len]` matmul |

In fp32 these are bit-identical. In fp16, CUDA's matmul kernels pick different tile sizes and accumulation orders for the two shapes — rounding errors land in different places. When the top two logits are close (within ~0.05), the argmax flips.

### 6.2. EOS mid-sequence handling (latent for batch_size=1)
```python
outputs = self.draft_model.generate(
    ...,
    max_new_tokens=num_speculative_tokens,
    pad_token_id=self.draft_model.config.eos_token_id,  # = EOS
)
```

Because `pad_token_id == eos_token_id`, HF `generate()` can return output padded out to `max_new_tokens` with EOS tokens. The verify pass then accepts those padding tokens, and the algorithm appends them all *before* the EOS check fires — producing a sequence longer than the baseline (which stops at EOS).

For `batch_size=1` in current HF Transformers this is mostly latent (generate stops at EOS without padding), but it's brittle: HF version change, batched prompts, or custom stopping criteria can activate it.

### 6.3. HF `generate()` internal differences
Even ignoring fp16, the autoregressive path uses an internal KV cache with explicit `cache_position` / `position_ids`, while the verify pass calls the model directly with no `past_key_values`. HF has historically had small inconsistencies between these paths.

### 6.4. Stale `last_logit` after truncation (latent)
```python
accepted_position = min(accepted_position, tokens_remaining)   # may shrink
...
new_token_id = torch.argmax(last_logit, dim=-1)...             # was computed BEFORE the shrink
```

If `accepted_position` is reduced, `last_logit` points to a position past where we actually stopped. Currently the `>= max_tokens` break fires before `last_logit` is used, but any refactor that moves the cap or break can turn this into a real bug.

---

## 7. Concrete EOS-divergence example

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

## 8. Decoding token IDs back to English

Use the tokenizer's `decode()` method:

```python
spec_text   = decoder.target_tokenizer.decode(spec_ids,   skip_special_tokens=True)
direct_text = decoder.target_tokenizer.decode(direct_ids, skip_special_tokens=True)
```

### Flags
| Flag | Effect |
|---|---|
| `skip_special_tokens=True` | Strips EOS/BOS/PAD. Use for human-readable text. |
| `skip_special_tokens=False` | Keeps `<\|endoftext\|>` visible. Use for debugging EOS issues. |
| `clean_up_tokenization_spaces=True` | Default; fixes spacing around punctuation. |

### Inspecting individual tokens
```python
[decoder.target_tokenizer.decode([t]) for t in spec_ids]
# → [' the', ' mat', '.', '<|endoftext|>', '<|endoftext|>']
```

### Patched correctness loop with text output
```python
if spec_list == direct_list:
    print(f"  PASS: token sequences are identical ({len(spec_list)} tokens)\n")
else:
    all_passed = False
    print(f"  FAIL: token sequences differ!")

    spec_text   = decoder.target_tokenizer.decode(spec_ids,   skip_special_tokens=True)
    direct_text = decoder.target_tokenizer.decode(direct_ids, skip_special_tokens=True)
    print(f"    spec   text: {spec_text!r}")
    print(f"    direct text: {direct_text!r}")

    print(f"    spec   ids ({len(spec_list)}): {spec_list}")
    print(f"    direct ids ({len(direct_list)}): {direct_list}")
    for j, (s, d) in enumerate(zip(spec_list, direct_list)):
        if s != d:
            print(f"    First mismatch at position {j}: "
                  f"spec={s!r} ({decoder.target_tokenizer.decode([s])!r}), "
                  f"direct={d!r} ({decoder.target_tokenizer.decode([d])!r})")
            break
    if len(spec_list) != len(direct_list):
        print(f"    Length mismatch: spec={len(spec_list)}, direct={len(direct_list)}")
    print()
```

---

## 9. Worked analysis of an observed divergence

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

### Diagnosis: fp16 precision (cause 6.1)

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

---

## 10. Benchmark caveat: identical draft and target models

In the notebook:
```python
target_model_name = "EleutherAI/pythia-1.4b-deduped"
draft_model_name  = "EleutherAI/pythia-1.4b-deduped"
```

Both are the same model. This gives 100% acceptance rate in fp32 (and ~93% in fp16), but produces *negative* speedup because the extra draft forward pass is pure overhead. Speculative decoding only beats baseline when the draft is meaningfully smaller. To demonstrate real speedup:

```python
draft_model_name = "EleutherAI/pythia-160m-deduped"   # or pythia-410m
```

These share Pythia-1.4b's tokenizer, so the `vocab` compatibility assertion still passes.

---

## Quick-reference cheat sheet

| Concept | One-line summary |
|---|---|
| `tokenizer.pad_token` | Placeholder for equalizing batch lengths; Pythia has none, so set to EOS |
| Padding | Tensors must be rectangular for GPU SIMD; `attention_mask` hides the pad slots from attention math |
| `dim=1` / `dim=-1` | Axis selector; `-1` = last axis; for `[batch, seq_len]` both mean the sequence axis |
| `outputs.logits` | Raw scores shape `[batch, seq_len, vocab]`; logits at position `i` predict position `i+1` |
| Greedy spec decoding | The deterministic specialization of the paper's stochastic algorithm; rejection-resample collapses to `argmax(p)` |
| Divergence from baseline | Almost always fp16 batched-vs-autoregressive precision; switch to fp32 to confirm |
| EOS-truncation bug | Latent for batch_size=1 in current HF; fix anyway by cutting accepted_tokens at first EOS |
| Decode IDs to text | `tokenizer.decode(ids, skip_special_tokens=True)` |
