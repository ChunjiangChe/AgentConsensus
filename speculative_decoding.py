%%writefile speculative_decoding.py
import os
import torch
import time
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Tuple, Dict, Optional
import gc

class SpeculativeDecoder:
  def __init__(self, target_model_name: str, draft_model_name: str, device: str = "cuda", tau: float = 0.15):
      """
      Initialize the speculative decoder for cross-family models using Static Thresholding (τ-Acceptance).

      A draft token is accepted if P_target(token) >= tau, regardless of the draft model's confidence.
      This is lossy (output may differ from pure target generation) but greatly improves acceptance rates
      across model families with mismatched distributions.
      """
      self.device = device
      self.tau = tau
      self.target_model, self.target_tokenizer = self.initialize_model(target_model_name, is_target=True)
      self.draft_model, self.draft_tokenizer = self.initialize_model(draft_model_name, is_target=False)

      print(f"\n[System] Initialized Cross-Tokenizer Decoder (Static Thresholding, τ={self.tau})")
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
  def verify_tokens_vectorized(self, input_ids: torch.Tensor, target_draft_tokens: torch.Tensor) -> Tuple[torch.Tensor, int, torch.Tensor]:
      """
      Verifies draft tokens using Static Thresholding (τ-Acceptance).

      Accepts a draft token if P_target(token) >= self.tau, bypassing the strict ratio
      penalty of standard speculative decoding.
      """
      # 1. Run target model on input_ids + translated draft tokens
      combined_tokens = torch.cat([input_ids, target_draft_tokens], dim=1)

      outputs = self.target_model(combined_tokens, use_cache=True)
      logits = outputs.logits

      # 2. Extract logits for positions where draft tokens are predicted
      draft_len = target_draft_tokens.shape[1]
      relevant_logits = logits[0, -draft_len-1 : -1, :]

      # 3. τ-Acceptance: accept if P_target(draft_token) >= tau
      probs = torch.softmax(relevant_logits, dim=-1)  # [draft_len, vocab_size]
      accepted_position = 0
      for i in range(draft_len):
          draft_token_id = target_draft_tokens[0, i].item()
          if probs[i, draft_token_id].item() >= self.tau:
              accepted_position += 1
          else:
              break

      # 4. Extract the 'bonus' correct token logit at the rejection point
      last_logit = logits[0, -draft_len + accepted_position - 1, :]
      accepted_tokens = target_draft_tokens[0, :accepted_position]

      return accepted_tokens, accepted_position, last_logit

  def speculative_decode(self, prompt: str, max_tokens: int = 100, num_speculative_tokens: int = 5, return_ids: bool = False):
      """
      Main speculative decoding loop with String-Level Translation.
      """
      # The ultimate source of truth is the target model's sequence
      target_inputs = self.target_tokenizer(prompt, return_tensors="pt").to(self.device)
      target_input_ids = target_inputs["input_ids"]
      prompt_length = target_input_ids.shape[1]

      total_proposed = 0
      total_accepted = 0

      while (target_input_ids.shape[1] - prompt_length) < max_tokens:

          # --- STRING-LEVEL TRANSLATION (Target -> Text -> Draft) ---
          # 1. Get the current text state
          current_text = self.target_tokenizer.decode(target_input_ids[0], skip_special_tokens=True)

          # 2. Encode for the draft model
          draft_inputs = self.draft_tokenizer(current_text, return_tensors="pt").to(self.device)

          # 3. Generate raw draft tokens
          with torch.no_grad():
              draft_outputs = self.draft_model.generate(
                  input_ids=draft_inputs["input_ids"],
                  max_new_tokens=num_speculative_tokens,
                  do_sample=False,
                  use_cache=True,
                  pad_token_id=self.draft_tokenizer.pad_token_id
              )

          # Extract only the newly generated IDs
          new_draft_ids = draft_outputs[:, draft_inputs["input_ids"].shape[1]:]

          # --- STRING-LEVEL TRANSLATION (Draft -> Text -> Target) ---
          # 4. Decode the draft guess into a string
          draft_text = self.draft_tokenizer.decode(new_draft_ids[0], skip_special_tokens=True)

          # If the draft model generated nothing (e.g., hit EOS immediately), break to verification
          if not draft_text.strip():
              # Fallback: force target model to generate one token
              with torch.no_grad():
                  out = self.target_model(target_input_ids)
                  next_token = torch.argmax(out.logits[0, -1, :], dim=-1).view(1, 1)
                  target_input_ids = torch.cat([target_input_ids, next_token], dim=1)
                  if next_token.item() == self.target_tokenizer.eos_token_id:
                      break
                  continue

          # 5. Re-encode the draft string into the target model's vocabulary
          target_draft_tokens = self.target_tokenizer(
              draft_text,
              return_tensors="pt",
              add_special_tokens=False
          )["input_ids"].to(self.device)

          total_proposed += target_draft_tokens.shape[1]

          # --- VERIFICATION ---
          # 6. Verify the translated tokens
          accepted, n_acc, last_logit = self.verify_tokens_vectorized(
              target_input_ids,
              target_draft_tokens
          )

          total_accepted += n_acc

          # 7. Append accepted tokens + the guaranteed correct token
          correct_token = torch.argmax(last_logit, dim=-1).view(1, 1)

          if n_acc > 0:
              target_input_ids = torch.cat([target_input_ids, accepted.unsqueeze(0), correct_token], dim=1)
          else:
              target_input_ids = torch.cat([target_input_ids, correct_token], dim=1)

          # Stop if the target model explicitly outputs its EOS token
          if correct_token.item() == self.target_tokenizer.eos_token_id:
              break

      if return_ids:
          return target_input_ids[0, prompt_length:]

      final_text = self.target_tokenizer.decode(target_input_ids[0], skip_special_tokens=True)
      return final_text, total_accepted, total_proposed

  def benchmark(self, prompt: str, max_tokens: int = 50, num_runs: int = 3, compare_baseline: bool = True) -> Dict:
      """
      Benchmarks cross-tokenizer speculative decoding against baseline decoding.
      """
      results = {
          "speculative": {"avg_time": 0.0, "avg_tps": 0.0, "acceptance_rate": 0.0},
          "baseline": None,
          "speedup": 0.0,
          "latency_reduction": 0.0
      }

      # --- 1. Speculative Decoding Benchmark ---
      total_spec_time = 0.0
      total_spec_tokens = 0
      sum_accepted = 0
      sum_proposed = 0

      for run in range(num_runs + 1):  # +1 for a warmup run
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

          if run > 0:  # Skip warmup
              total_spec_time += elapsed_time
              total_spec_tokens += gen_tokens
              sum_accepted += acc
              sum_proposed += prop

      results["speculative"]["avg_time"] = total_spec_time / num_runs
      results["speculative"]["avg_tps"] = total_spec_tokens / total_spec_time if total_spec_time > 0 else 0
      if sum_proposed > 0:
          results["speculative"]["acceptance_rate"] = sum_accepted / sum_proposed

      # --- 2. Baseline Decoding Benchmark ---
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
  target_model_name = "EleutherAI/pythia-1.4b-deduped"  # Larger target model
  draft_model_name = "Qwen/Qwen1.5-0.5B"   # Smaller draft model


  speedup = 0
  decoder = SpeculativeDecoder(
      target_model_name=target_model_name,
      draft_model_name=draft_model_name,
      device="cuda" if torch.cuda.is_available() else "cpu"
  )

  # Test prompts
  test_prompts = [
      "The future of Artificial Intelligence is",
      "Write a short story about a robot learning to feel emotions:",
      "Write the lyrics to the song 'Happy Birthday'."
  ]

  # Run benchmark on test prompts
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
  # NOTE: With Static Thresholding (lossy decoding), token sequences will NOT match
  # the pure target model output. Mismatches are expected and intentional.
  print("=== Correctness Check: Speculative Decoding vs. Direct Target Generation ===")
  print("NOTE: Static Thresholding is lossy — token-level identity with the target is NOT expected.\n")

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
          print(f"  FAIL: token sequences differ!")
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
  print("Overall result:", "Correstness Test PASSED" if all_passed else "SOME CHECKS FAILED")
