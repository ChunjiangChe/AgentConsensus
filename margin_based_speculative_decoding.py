%%writefile margin_based_speculative_decoding.py
import os
import torch
import time
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Tuple, Dict, Optional
import gc

class MarginBasedSpeculativeDecoder:
  def __init__(
      self,
      target_model_name: str,
      draft_model_name: str,
      device: str = "cuda",
      epsilon: float = 0.1,
  ):
      """
      Initialize the speculative decoder using Margin-Based Rejection.

      The acceptance probability for each draft token is:
          P_accept = min(1, (P_target(x) + epsilon) / P_draft(x))

      Adding epsilon to the numerator softens the penalty when P_target is slightly
      below P_draft — common when passing tokens across different model architectures.
      Acceptance is stochastic: a token is accepted by sampling from P_accept.

      Note: Because this uses cross-vocabulary string-level translation, P_draft is
      approximated per draft step and aligned positionally to target tokens.
      """
      self.device = device
      self.epsilon = epsilon

      self.target_model, self.target_tokenizer = self.initialize_model(target_model_name, is_target=True)
      self.draft_model, self.draft_tokenizer = self.initialize_model(draft_model_name, is_target=False)

      print(f"\n[System] Initialized Cross-Tokenizer Decoder (Margin-Based Rejection, ε={self.epsilon})")
      print(f"Target Vocab Size: {self.target_tokenizer.vocab_size}")
      print(f"Draft Vocab Size:  {self.draft_tokenizer.vocab_size}")

  def initialize_model(self, model_name: str, is_target: bool):
      print(f"Loading {'target' if is_target else 'draft'} model: {model_name}")
      tokenizer = AutoTokenizer.from_pretrained(model_name)

      if tokenizer.pad_token is None:
          tokenizer.pad_token = tokenizer.eos_token

      model = AutoModelForCausalLM.from_pretrained(
          model_name,
          torch_dtype=torch.float16,
          device_map="auto" if is_target else None,
          use_cache=True,
      )

      model.config.pad_token_id = tokenizer.pad_token_id
      if not is_target:
          model.to(self.device)

      model.eval()
      return model, tokenizer

  @torch.no_grad()
  def verify_tokens_vectorized(
      self,
      input_ids: torch.Tensor,
      target_draft_tokens: torch.Tensor,
      draft_probs: List[float],
  ) -> Tuple[torch.Tensor, int, torch.Tensor]:
      """
      Verifies draft tokens using Margin-Based Rejection.

      P_accept = min(1, (P_target(x) + epsilon) / P_draft(x))

      Acceptance is stochastic: each token is accepted by drawing a uniform sample
      and comparing against P_accept. This softens the rejection penalty proportionally
      to the gap between the two models' confidence.

      Args:
          draft_probs: Per-step greedy probabilities from the draft model. Positionally
                       aligned to target_draft_tokens (truncated or padded with the last
                       value if lengths differ due to cross-vocabulary translation).
      """
      # 1. Run target model on input_ids + translated draft tokens
      combined_tokens = torch.cat([input_ids, target_draft_tokens], dim=1)
      outputs = self.target_model(combined_tokens, use_cache=True)
      logits = outputs.logits

      # 2. Extract the prediction logits over the draft window
      draft_len = target_draft_tokens.shape[1]
      relevant_logits = logits[0, -draft_len-1 : -1, :]   # [draft_len, vocab_size]
      target_probs = torch.softmax(relevant_logits, dim=-1)

      # 3. Margin-based stochastic acceptance
      accepted_position = 0
      for i in range(draft_len):
          draft_token_id = target_draft_tokens[0, i].item()
          p_target = target_probs[i, draft_token_id].item()

          # Align draft_probs to target positions; fall back to last known value
          p_draft = draft_probs[i] if i < len(draft_probs) else draft_probs[-1]
          p_draft = max(p_draft, 1e-9)  # guard against division by zero

          p_accept = min(1.0, (p_target + self.epsilon) / p_draft)

          if torch.rand(1).item() < p_accept:
              accepted_position += 1
          else:
              break

      # 4. Extract the 'bonus' correct token logit at the rejection point
      last_logit = logits[0, -draft_len + accepted_position - 1, :]
      accepted_tokens = target_draft_tokens[0, :accepted_position]

      return accepted_tokens, accepted_position, last_logit

  def _generate_draft_with_probs(
      self,
      draft_input_ids: torch.Tensor,
      num_speculative_tokens: int,
  ) -> Tuple[torch.Tensor, List[float]]:
      """
      Runs greedy draft generation and returns both the token IDs and
      per-step greedy probabilities (i.e. softmax of the chosen token's logit).
      """
      with torch.no_grad():
          draft_outputs = self.draft_model.generate(
              input_ids=draft_input_ids,
              max_new_tokens=num_speculative_tokens,
              do_sample=False,
              use_cache=True,
              pad_token_id=self.draft_tokenizer.pad_token_id,
              output_scores=True,
              return_dict_in_generate=True,
          )

      new_ids = draft_outputs.sequences[:, draft_input_ids.shape[1]:]  # [1, n_new]

      draft_probs = []
      for step_idx, score in enumerate(draft_outputs.scores):
          # score: [1, vocab_size] logits for this step
          prob_dist = torch.softmax(score[0], dim=-1)
          chosen_id = new_ids[0, step_idx].item()
          draft_probs.append(prob_dist[chosen_id].item())

      return new_ids, draft_probs

  def speculative_decode(self, prompt: str, max_tokens: int = 100, num_speculative_tokens: int = 5, return_ids: bool = False):
      """
      Main speculative decoding loop with String-Level Translation and Margin-Based Rejection.
      """
      target_inputs = self.target_tokenizer(prompt, return_tensors="pt").to(self.device)
      target_input_ids = target_inputs["input_ids"]
      prompt_length = target_input_ids.shape[1]

      total_proposed = 0
      total_accepted = 0

      while (target_input_ids.shape[1] - prompt_length) < max_tokens:

          # --- STRING-LEVEL TRANSLATION (Target -> Text -> Draft) ---
          current_text = self.target_tokenizer.decode(target_input_ids[0], skip_special_tokens=True)
          draft_inputs = self.draft_tokenizer(current_text, return_tensors="pt").to(self.device)

          # Generate draft tokens and capture per-step probabilities
          new_draft_ids, draft_probs = self._generate_draft_with_probs(
              draft_inputs["input_ids"], num_speculative_tokens
          )

          # --- STRING-LEVEL TRANSLATION (Draft -> Text -> Target) ---
          draft_text = self.draft_tokenizer.decode(new_draft_ids[0], skip_special_tokens=True)

          if not draft_text.strip():
              with torch.no_grad():
                  out = self.target_model(target_input_ids)
                  next_token = torch.argmax(out.logits[0, -1, :], dim=-1).view(1, 1)
                  target_input_ids = torch.cat([target_input_ids, next_token], dim=1)
                  if next_token.item() == self.target_tokenizer.eos_token_id:
                      break
                  continue

          target_draft_tokens = self.target_tokenizer(
              draft_text,
              return_tensors="pt",
              add_special_tokens=False
          )["input_ids"].to(self.device)

          total_proposed += target_draft_tokens.shape[1]

          # --- VERIFICATION (Margin-Based) ---
          accepted, n_acc, last_logit = self.verify_tokens_vectorized(
              target_input_ids,
              target_draft_tokens,
              draft_probs,
          )

          total_accepted += n_acc

          correct_token = torch.argmax(last_logit, dim=-1).view(1, 1)

          if n_acc > 0:
              target_input_ids = torch.cat([target_input_ids, accepted.unsqueeze(0), correct_token], dim=1)
          else:
              target_input_ids = torch.cat([target_input_ids, correct_token], dim=1)

          if correct_token.item() == self.target_tokenizer.eos_token_id:
              break

      if return_ids:
          return target_input_ids[0, prompt_length:]

      final_text = self.target_tokenizer.decode(target_input_ids[0], skip_special_tokens=True)
      return final_text, total_accepted, total_proposed

  def benchmark(self, prompt: str, max_tokens: int = 50, num_runs: int = 3, compare_baseline: bool = True) -> Dict:
      """
      Benchmarks margin-based speculative decoding against baseline decoding.
      """
      results = {
          "speculative": {"avg_time": 0.0, "avg_tps": 0.0, "acceptance_rate": 0.0},
          "baseline": None,
          "speedup": 0.0,
          "latency_reduction": 0.0
      }

      total_spec_time = 0.0
      total_spec_tokens = 0
      sum_accepted = 0
      sum_proposed = 0

      for run in range(num_runs + 1):
          if self.device == "cuda": torch.cuda.synchronize()
          start_event = torch.cuda.Event(enable_timing=True)
          end_event = torch.cuda.Event(enable_timing=True)

          start_event.record()
          text, acc, prop = self.speculative_decode(prompt, max_tokens=max_tokens)
          end_event.record()

          if self.device == "cuda": torch.cuda.synchronize()
          elapsed_time = start_event.elapsed_time(end_event) / 1000.0

          prompt_len = len(self.target_tokenizer.encode(prompt))
          gen_tokens = len(self.target_tokenizer.encode(text)) - prompt_len

          if run > 0:
              total_spec_time += elapsed_time
              total_spec_tokens += gen_tokens
              sum_accepted += acc
              sum_proposed += prop

      results["speculative"]["avg_time"] = total_spec_time / num_runs
      results["speculative"]["avg_tps"] = total_spec_tokens / total_spec_time if total_spec_time > 0 else 0
      if sum_proposed > 0:
          results["speculative"]["acceptance_rate"] = sum_accepted / sum_proposed

      if compare_baseline:
          results["baseline"] = {"avg_time": 0.0, "avg_tps": 0.0}
          total_base_time = 0.0
          total_base_tokens = 0
          inputs = self.target_tokenizer(prompt, return_tensors="pt").to(self.device)

          for run in range(num_runs + 1):
              if self.device == "cuda": torch.cuda.synchronize()
              start_event = torch.cuda.Event(enable_timing=True)
              end_event = torch.cuda.Event(enable_timing=True)

              start_event.record()
              with torch.no_grad():
                  output_ids = self.target_model.generate(
                      inputs["input_ids"],
                      max_new_tokens=max_tokens,
                      do_sample=False,
                      pad_token_id=self.target_tokenizer.pad_token_id
                  )
              end_event.record()

              if self.device == "cuda": torch.cuda.synchronize()
              elapsed_time = start_event.elapsed_time(end_event) / 1000.0
              gen_tokens = output_ids.shape[1] - inputs["input_ids"].shape[1]

              if run > 0:
                  total_base_time += elapsed_time
                  total_base_tokens += gen_tokens

          results["baseline"]["avg_time"] = total_base_time / num_runs
          results["baseline"]["avg_tps"] = total_base_tokens / total_base_time if total_base_time > 0 else 0
          results["speedup"] = results["speculative"]["avg_tps"] / results["baseline"]["avg_tps"] if results["baseline"]["avg_tps"] > 0 else 0
          if results["baseline"]["avg_time"] > 0:
              results["latency_reduction"] = (1 - (results["speculative"]["avg_time"] / results["baseline"]["avg_time"])) * 100

      return results


if __name__ == "__main__":
  target_model_name = "EleutherAI/pythia-1.4b-deduped"
  draft_model_name = "Qwen/Qwen1.5-0.5B"

  speedup = 0
  decoder = MarginBasedSpeculativeDecoder(
      target_model_name=target_model_name,
      draft_model_name=draft_model_name,
      device="cuda" if torch.cuda.is_available() else "cpu",
      epsilon=0.1,   # Additive tolerance: higher = more permissive acceptance
  )

  test_prompts = [
      "The future of Artificial Intelligence is",
      "Write a short story about a robot learning to feel emotions:",
      "Write the lyrics to the song 'Happy Birthday'."
  ]

  for i, prompt in enumerate(test_prompts):
      print(f"\nBenchmarking Prompt {i+1}:")
      print(f"Prompt: {prompt}")

      results = decoder.benchmark(
          prompt=prompt,
          max_tokens=100,
          num_runs=3,
          compare_baseline=True
      )

      print(f"Average speculative decoding time: {results['speculative']['avg_time']:.2f} seconds")
      print(f"Average speculative tokens per second: {results['speculative']['avg_tps']:.2f}")
      print(f"Speculative acceptance rate: {results['speculative']['acceptance_rate']*100:.2f}%")

      if results["baseline"] is not None:
          print(f"Average baseline decoding time: {results['baseline']['avg_time']:.2f} seconds")
          print(f"Average baseline tokens per second: {results['baseline']['avg_tps']:.2f}")
          print(f"Speedup: {results['speedup']:.2f}x")
          print(f"Latency reduction: {results['latency_reduction']:.2f}%")
          speedup += results['speedup']

  # NOTE: Margin-Based rejection is lossy AND stochastic — token-level identity is NOT expected.
  # Output varies between runs because acceptance is sampled from P_accept.
  print("=== Correctness Check: Speculative Decoding vs. Direct Target Generation ===")
  print("NOTE: Margin-Based Rejection is lossy and stochastic — mismatches are expected.\n")

  max_tokens_check = 50
  all_passed = True

  for i, prompt in enumerate(test_prompts):
      print(f"Prompt {i+1}: {prompt!r}")

      spec_ids = decoder.speculative_decode(prompt, max_tokens=max_tokens_check, return_ids=True)

      inputs = decoder.target_tokenizer(prompt, return_tensors="pt", padding=True)
      input_ids_direct = inputs["input_ids"].to(decoder.device)
      attention_mask_direct = inputs["attention_mask"].to(decoder.device)

      with torch.no_grad():
          direct_output = decoder.target_model.generate(
              input_ids_direct,
              attention_mask=attention_mask_direct,
              max_new_tokens=max_tokens_check,
              do_sample=False,
              pad_token_id=decoder.target_tokenizer.pad_token_id,
          )
      direct_ids = direct_output[0, input_ids_direct.shape[1]:]

      spec_list   = spec_ids.tolist()
      direct_list = direct_ids.tolist()

      if spec_list == direct_list:
          print(f"  PASS: token sequences are identical ({len(spec_list)} tokens)\n")
      else:
          all_passed = False
          print(f"  FAIL (expected): token sequences differ!")
          print(f"    spec   ({len(spec_list)} tokens): {spec_list}")
          print(f"    direct ({len(direct_list)} tokens): {direct_list}")
          for j, (s, d) in enumerate(zip(spec_list, direct_list)):
              if s != d:
                  print(f"    First mismatch at position {j}: "
                        f"spec={s!r} ({decoder.target_tokenizer.decode([s])!r}), "
                        f"direct={d!r} ({decoder.target_tokenizer.decode([d])!r})")
                  break
          if len(spec_list) != len(direct_list):
              print(f"    Length mismatch: spec={len(spec_list)}, direct={len(direct_list)}")
          print()

  print("=" * 60)
  print("Overall result:", "All PASSED" if all_passed else "SOME CHECKS FAILED (expected for lossy decoding)")
