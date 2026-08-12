# Implementing Stochastic Speculative Decoding — Step-by-Step

A guide for converting the greedy speculative decoder in `speculative_decoding_temperature.ipynb` into a sampling-based version that follows the paper's stochastic accept/reject rule.

---

## Step 0 — Understand the data flow you're changing

Sketch what needs to flow where:

```
GREEDY:                                  SAMPLING:
draft → tokens                           draft → tokens + distributions q
        ↓                                        ↓
verify  → accept if argmax(p)==x         verify  → accept w/ prob min(1, p/q)
        ↓                                        ↓
        argmax(p) for replacement                sample from normalize(max(0, p-q))
```

Two new pieces of data you didn't have before:
1. The draft's probability distribution `q` at each speculative position.
2. A shared `temperature` value used by *both* draft and target.

Everything downstream follows from those two.

---

## Step 1 — Rewrite `generate_draft_tokens` to return distributions

The existing `generate()` call hides the logits. Replace it with a manual autoregressive loop so you can capture `q` at each step.

```python
def generate_draft_tokens(self, input_ids, attention_mask,
                          num_speculative_tokens=10, temperature=0.7):
    """Returns:
        draft_tokens: [1, k]
        draft_probs:  [k, vocab]   q(.) at each position
    """
    current_ids = input_ids
    current_mask = attention_mask
    tokens, probs = [], []

    for _ in range(num_speculative_tokens):
        with torch.no_grad():
            out = self.draft_model(input_ids=current_ids, attention_mask=current_mask)
        last_logits = out.logits[0, -1, :]
        q = torch.softmax(last_logits / temperature, dim=-1)
        token = torch.multinomial(q, num_samples=1).item()

        tokens.append(token)
        probs.append(q)

        token_t = torch.tensor([[token]], device=self.device)
        current_ids = torch.cat([current_ids, token_t], dim=1)
        current_mask = torch.cat([current_mask, torch.ones_like(token_t)], dim=1)

        if token == self.draft_tokenizer.eos_token_id:
            break

    return torch.tensor([tokens], device=self.device), torch.stack(probs, dim=0)
```

**What changed and why:**
- Manual loop instead of `generate()` so we can grab the logits at each step.
- Temperature applied via `softmax(logits / temperature)`.
- Dropped `top_k` / `top_p` — those break the paper's math when applied asymmetrically. Add back later if you apply identically on both sides.
- Returns two tensors instead of one.

**Quick test before moving on:** Call it once outside the loop with a small prompt; confirm shapes are `[1, k]` and `[k, vocab_size]`. Inspect `draft_probs[0].sum()` — should be ≈ 1.0.

---

## Step 2 — Rewrite `verify_tokens_vectorized` with stochastic accept/reject

Now the verification implements the paper's three rules: accept, reject-and-resample, bonus-from-p.

```python
def verify_tokens_vectorized(self, input_ids, draft_tokens, draft_probs,
                              attention_mask, temperature=0.7):
    """Returns: accepted_tokens (list), accepted_position (int), new_token (int)"""
    combined_tokens = torch.cat((input_ids, draft_tokens), dim=1)
    combined_mask = torch.cat((attention_mask, torch.ones_like(draft_tokens)), dim=1)

    with torch.no_grad():
        outputs = self.target_model(input_ids=combined_tokens, attention_mask=combined_mask)

    L, k = input_ids.shape[1], draft_tokens.shape[1]
    target_logits = outputs.logits[0, L - 1:L + k, :]
    target_probs = torch.softmax(target_logits / temperature, dim=-1)

    accepted_tokens, accepted_position = [], 0

    for i in range(k):
        x = draft_tokens[0, i].item()
        p_x = target_probs[i, x].item()
        q_x = draft_probs[i, x].item()
        accept_prob = 1.0 if q_x <= 0 else min(1.0, p_x / q_x)

        if torch.rand(1).item() < accept_prob:
            accepted_tokens.append(x)
            accepted_position += 1
        else:
            # Rejection — sample from normalize(max(0, p - q))
            adjusted = torch.clamp(target_probs[i] - draft_probs[i], min=0.0)
            total = adjusted.sum()
            if total > 0:
                adjusted = adjusted / total
                new_token = torch.multinomial(adjusted, num_samples=1).item()
            else:
                new_token = torch.multinomial(target_probs[i], num_samples=1).item()
            return accepted_tokens, accepted_position, new_token

    # All k accepted → bonus from p[k]
    bonus = torch.multinomial(target_probs[k], num_samples=1).item()
    return accepted_tokens, accepted_position, bonus
```

**What changed and why:**
- `argmax` replaced with the `min(1, p/q)` accept rule.
- Now takes `draft_probs` as input (matches what Step 1 returns).
- Returns `new_token` directly (already sampled) instead of `last_logit` for the caller to argmax.
- The reject branch samples from `normalize(max(0, p − q))`; the all-accept branch samples bonus from `p`.

**Subtle point worth understanding:** `target_logits[i]` predicts the token at position `i` in the draft. The temperature must be the same as the draft's. If they differ, the algorithm silently biases the output.

**Quick test:** Call it once with synthetic inputs. Confirm `accepted_position ∈ [0, k]`, `new_token` is a valid vocab ID, and `len(accepted_tokens) == accepted_position`.

---

## Step 3 — Update the main `speculative_decode` loop

The loop becomes simpler because verify already returns the next token.

```python
def speculative_decode(self, prompt, max_tokens=100,
                        num_speculative_tokens=15, temperature=0.7,
                        return_ids=False):
    inputs = self.target_tokenizer(prompt, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(self.device)
    attention_mask = inputs["attention_mask"].to(self.device)
    prompt_length = input_ids.shape[1]

    total_tokens_generated = prompt_length
    total_draft_tokens_proposed = 0
    total_draft_tokens_accepted = 0
    start_time = time.time()

    while True:
        draft_tokens, draft_probs = self.generate_draft_tokens(
            input_ids, attention_mask, num_speculative_tokens, temperature,
        )
        total_draft_tokens_proposed += draft_tokens.shape[1]

        accepted_tokens, accepted_position, new_token = self.verify_tokens_vectorized(
            input_ids, draft_tokens, draft_probs, attention_mask, temperature,
        )
        total_draft_tokens_accepted += accepted_position

        # Append accepted tokens (with max_tokens + EOS handling)
        if accepted_position > 0:
            tokens_remaining = max_tokens - (total_tokens_generated - prompt_length)
            accepted_position = min(accepted_position, tokens_remaining)
            accepted_tokens = accepted_tokens[:accepted_position]

            if self.target_tokenizer.eos_token_id in accepted_tokens:
                eos_idx = accepted_tokens.index(self.target_tokenizer.eos_token_id)
                accepted_tokens = accepted_tokens[:eos_idx + 1]
                accepted_position = len(accepted_tokens)

            accepted_t = torch.tensor([accepted_tokens], device=self.device)
            input_ids = torch.cat([input_ids, accepted_t], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(accepted_t)], dim=1)
            total_tokens_generated += accepted_position

            if self.target_tokenizer.eos_token_id in accepted_tokens:
                break
            if (total_tokens_generated - prompt_length) >= max_tokens:
                break

        # Append the sampled correction/bonus token
        new_token_t = torch.tensor([[new_token]], device=self.device)
        input_ids = torch.cat([input_ids, new_token_t], dim=1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(new_token_t)], dim=1)
        total_tokens_generated += 1

        if new_token == self.target_tokenizer.eos_token_id:
            break
        if (total_tokens_generated - prompt_length) >= max_tokens:
            break

    elapsed = time.time() - start_time
    acc_rate = (total_draft_tokens_accepted / total_draft_tokens_proposed
                if total_draft_tokens_proposed > 0 else 0)
    print(f"Generated {total_tokens_generated - prompt_length} tokens in {elapsed:.2f}s")
    print(f"Tokens per second: {(total_tokens_generated - prompt_length) / elapsed:.2f}")
    print(f"Draft token acceptance rate: {acc_rate:.2%}")

    if return_ids:
        return input_ids[0, prompt_length:]
    return self.target_tokenizer.decode(input_ids[0], skip_special_tokens=True)
```

**What changed and why:**
- Added `temperature` parameter (plumb it through).
- `verify` returns `new_token` directly — no more `torch.argmax(last_logit, ...)`.
- Added the EOS truncation fix from the earlier bug analysis (cut at first EOS in accepted list).

---

## Step 4 — Make the baseline `benchmark` also sample

In `benchmark()`, change the baseline from greedy to matching sampling:

```python
output_ids = self.target_model.generate(
    input_ids,
    attention_mask=attention_mask,
    max_length=input_ids.shape[1] + max_tokens,
    do_sample=True,                  # ← was False
    temperature=0.7,                 # ← match the spec temperature
    pad_token_id=self.target_tokenizer.pad_token_id,
)
```

Why: comparing speculative (sampling) to baseline (greedy) is comparing apples to oranges. Both should sample at the same temperature.

You also probably want `benchmark` to accept a `temperature` argument and forward it to `speculative_decode`. Otherwise spec defaults to whatever the function signature uses.

---

## Step 5 — Replace (or remove) the correctness check

The current check is `spec_list == direct_list` after greedy `generate(do_sample=False, ...)`. With sampling, this can never pass — sampling produces a different sequence on every call.

Three options, in increasing rigor:

**(a) Remove it.** Simplest. Just print spec output and visually inspect.

**(b) Same-seed visual check.** Seed before each call and just print both outputs:
```python
torch.manual_seed(42)
spec_ids = decoder.speculative_decode(prompt, max_tokens=max_tokens_check,
                                       temperature=0.7, return_ids=True)

torch.manual_seed(42)
direct_output = decoder.target_model.generate(
    input_ids_direct, attention_mask=attention_mask_direct,
    max_new_tokens=max_tokens_check,
    do_sample=True, temperature=0.7,
    pad_token_id=decoder.target_tokenizer.pad_token_id,
)
```
They still won't match bit-for-bit because the RNG is consumed in different orders (the draft samples k tokens before the verify samples accepts), but both outputs should be plausible English. This is a sanity check, not a correctness proof.

**(c) Statistical correctness check.** Sample N=500+ tokens at a fixed position from each method, compare token frequency histograms with KL divergence. Should be close to zero within sampling noise. This is the *real* lossless guarantee from the paper.

For now, (a) or (b) is fine.

---

## Step 6 — Run, validate, tune

Run the notebook end-to-end. Things to look for:

| Check | Expected |
|---|---|
| No crashes from `multinomial` | If you see "probability tensor contains nan/inf/<0" — log the offending distribution and check the softmax. |
| Acceptance rate | ~70–90% for matched draft/target at `T=0.7`. Lower than greedy's 100% (that's expected — sampling has variance). |
| Output text | Should be coherent English, similar style to baseline sampling. |
| Tokens/second vs baseline | Likely **slower** because both models are Pythia‑1.4b. Change `draft_model_name` to `EleutherAI/pythia-160m-deduped` to see real speedup. |

If acceptance rate is suspiciously low (~30%) or text looks garbled, the most common bug is temperature mismatch — make sure `softmax(logits / temperature)` uses the *same* `temperature` in both `generate_draft_tokens` and `verify_tokens_vectorized`.

If acceptance rate is exactly 100%, you probably forgot to actually sample and went back to argmax somewhere.

---

## Optional Step 7 — Vectorize the verify loop (later)

Once correctness is solid, the Python `for i in range(k)` with `.item()` calls is the obvious next bottleneck — every `.item()` syncs GPU→CPU. The vectorized form computes all `k` accept probabilities at once:

```python
# Indices into target_probs / draft_probs for each draft token
idx = draft_tokens[0]                                              # [k]
p_x = target_probs[torch.arange(k), idx]                            # [k]
q_x = draft_probs[torch.arange(k), idx]                             # [k]
accept_prob = torch.clamp(p_x / q_x, max=1.0)                       # [k]
random_draws = torch.rand(k, device=self.device)                    # [k]
accepted_mask = random_draws < accept_prob                           # [k] bool

# First False index = accepted_position (number of leading Trues)
accepted_position = accepted_mask.cumprod(0).sum().item()
```

Then handle the bonus/correction branch separately based on whether `accepted_position == k`. Skip this until the basic version works — premature optimization here will obscure bugs.

---

## Suggested workflow

1. Make a copy of `speculative_decoding_temperature.ipynb` as a working backup.
2. Implement Step 1 → run a single call → confirm shapes.
3. Implement Step 2 → run a single iteration → confirm `new_token` is reasonable.
4. Implement Step 3 → generate 20 tokens from one prompt → read the output.
5. Implement Steps 4–5 → run on a few prompts → eyeball the text.
6. If everything looks reasonable, run the full benchmark.
