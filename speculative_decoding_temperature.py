import os
import torch
import time
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Tuple, Dict, Optional
import gc

class SpeculativeDecoder:
    def __init__(self, target_model_name: str, draft_model_name: str, device: str = "cuda"):
        self.device = device
        self.target_model, self.target_tokenizer = self.initialize_target_model(target_model_name)
        self.draft_model, self.draft_tokenizer = self.initialize_draft_model(draft_model_name)
        assert self.target_tokenizer.vocab == self.draft_tokenizer.vocab, "Tokenizers must be compatible"

    def initialize_target_model(self, model_name: str):
        print(f"Loading target model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="auto",
            use_cache=True,
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model.eval()
        model.to(self.device)
        return model, tokenizer

    def initialize_draft_model(self, model_name: str):
        print(f"Loading draft model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="auto",
            use_cache=True,
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model.eval()
        return model, tokenizer

    def generate_draft_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                              num_speculative_tokens: int = 10, temperature: float = 0.7):
        """Sample draft tokens AND return q(.) at each position.
        Returns:
            draft_tokens: [B, k]
            draft_probs:  [B, k, vocab]
        """
        current_ids = input_ids
        current_mask = attention_mask
        past_key_values = None
        tokens, probs = [], []
        for _ in range(num_speculative_tokens):
            with torch.no_grad():
                outputs = self.draft_model(
                    input_ids=current_ids,
                    attention_mask=current_mask,
                    past_key_values=past_key_values,
                    use_cache=True
                )
            past_key_values = outputs.past_key_values
            last_logits = outputs.logits[:, -1, :]
            q = torch.softmax(last_logits / temperature, dim=-1)
            next_token = torch.multinomial(q, num_samples=1)
            tokens.append(next_token)
            probs.append(q)

            current_ids = next_token
            current_mask = torch.cat([current_mask, torch.ones_like(next_token)], dim=1)

        draft_tokens = torch.cat(tokens, dim=1)
        draft_probs = torch.stack(probs, dim=1)
        return draft_tokens, draft_probs

    def verify_tokens_vectorized(self, input_ids: torch.Tensor, draft_tokens: torch.Tensor,
                                  draft_probs: torch.Tensor, attention_mask: torch.Tensor,
                                  temperature: float = 0.7):
        """Stochastic verification per the paper.

        Returns:
            accepted_tokens: list of accepted token IDs
            accepted_position: number of accepted tokens (0..K)
            new_token: correction (on reject) or bonus (all accepted), as int
        """
        combined_tokens = torch.cat([input_ids, draft_tokens], dim=1)
        combined_attention_mask = torch.cat([attention_mask, torch.ones_like(draft_tokens)], dim=1)

        with torch.no_grad():
            outputs = self.target_model(
                input_ids=combined_tokens,
                attention_mask=combined_attention_mask
            )
        L, K = input_ids.shape[1], draft_tokens.shape[1]
        # K+1 logit positions: K for accept-check, +1 for bonus when all accepted.
        target_logits = outputs.logits[:, L - 1:L + K, :]
        target_probs = torch.softmax(target_logits / temperature, dim=-1)

        accepted_tokens, accepted_position = [], 0
        for i in range(K):
            x = draft_tokens[0, i].item()
            p_x = target_probs[0, i, x].item()
            q_x = draft_probs[0, i, x].item()
            accept_prob = 1.0 if q_x <= 0 else min(1.0, p_x / q_x)

            if torch.rand(1).item() < accept_prob:
                accepted_tokens.append(x)
                accepted_position += 1
            else:
                # Rejection: sample from normalize(max(0, p - q))
                adjusted = torch.clamp(target_probs[0, i] - draft_probs[0, i], min=0.0)
                total = adjusted.sum()
                if total > 0:
                    adjusted = adjusted / total
                    new_token = torch.multinomial(adjusted, num_samples=1).item()
                else:
                    new_token = torch.multinomial(target_probs[0, i], num_samples=1).item()
                return accepted_tokens, accepted_position, new_token

        # All K accepted: bonus from p[K]
        bonus = torch.multinomial(target_probs[0, K], num_samples=1).item()
        return accepted_tokens, accepted_position, bonus

    def speculative_decode(self, prompt: str, max_tokens: int = 100,
                            num_speculative_tokens: int = 15,
                            temperature: float = 0.7,
                            return_ids: bool = False):
        inputs = self.target_tokenizer(prompt, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        prompt_length = input_ids.shape[1]

        total_tokens_generated = prompt_length
        total_draft_tokens_proposed = 0
        total_draft_tokens_accepted = 0
        start_time = time.time()

        while True:
            # 1. Sample draft tokens + capture q distributions
            draft_tokens, draft_probs = self.generate_draft_tokens(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_speculative_tokens=num_speculative_tokens,
                temperature=temperature,
            )
            total_draft_tokens_proposed += draft_tokens.shape[1]

            # 2. Stochastic verification + sampled correction/bonus
            accepted_tokens, accepted_position, new_token = self.verify_tokens_vectorized(
                input_ids=input_ids,
                draft_tokens=draft_tokens,
                draft_probs=draft_probs,
                attention_mask=attention_mask,
                temperature=temperature,
            )
            total_draft_tokens_accepted += accepted_position

            # 3. Append accepted tokens (cap at max_tokens, truncate at first EOS)
            if accepted_position > 0:
                tokens_remaining = max_tokens - (total_tokens_generated - prompt_length)
                accepted_position = min(accepted_position, tokens_remaining)
                accepted_tokens = accepted_tokens[:accepted_position]

                if self.target_tokenizer.eos_token_id in accepted_tokens:
                    eos_idx = accepted_tokens.index(self.target_tokenizer.eos_token_id)
                    accepted_tokens = accepted_tokens[:eos_idx + 1]
                    accepted_position = len(accepted_tokens)

                accepted_tokens_tensor = torch.tensor([accepted_tokens]).to(self.device)
                input_ids = torch.cat([input_ids, accepted_tokens_tensor], dim=1)
                attention_mask = torch.cat([attention_mask, torch.ones_like(accepted_tokens_tensor)], dim=1)
                total_tokens_generated += accepted_position

                if self.target_tokenizer.eos_token_id in accepted_tokens:
                    break
                if (total_tokens_generated - prompt_length) >= max_tokens:
                    break

            # 4. Append the sampled correction/bonus token
            new_token_tensor = torch.tensor([[new_token]]).to(self.device)
            input_ids = torch.cat([input_ids, new_token_tensor], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(new_token_tensor)], dim=1)
            total_tokens_generated += 1

            if new_token == self.target_tokenizer.eos_token_id:
                break
            if (total_tokens_generated - prompt_length) >= max_tokens:
                break

        elapsed_time = time.time() - start_time
        acceptance_rate = total_draft_tokens_accepted / total_draft_tokens_proposed if total_draft_tokens_proposed > 0 else 0
        print(f"Generated {total_tokens_generated - prompt_length} tokens in {elapsed_time:.2f} seconds")
        print(f"Tokens per second: {(total_tokens_generated - prompt_length) / elapsed_time:.2f}")
        print(f"Draft token acceptance rate: {acceptance_rate:.2%}")

        if return_ids:
            return input_ids[0, prompt_length:]
        return self.target_tokenizer.decode(input_ids[0], skip_special_tokens=True)

    def benchmark(self, prompt: str, max_tokens: int = 100,
                  num_runs: int = 3, compare_baseline: bool = True,
                  temperature: float = 0.7) -> Dict:
        results = {
            "speculative": {"times": [], "tokens_per_second": []},
            "baseline": {"times": [], "tokens_per_second": []} if compare_baseline else None
        }

        for _ in range(num_runs):
            start_time = time.time()
            output = self.speculative_decode(prompt, max_tokens=max_tokens, temperature=temperature)
            elapsed = time.time() - start_time
            prompt_len = len(self.target_tokenizer(prompt)["input_ids"])
            output_tokens = len(self.target_tokenizer.encode(output)) - prompt_len
            tps = output_tokens / elapsed
            results["speculative"]["times"].append(elapsed)
            results["speculative"]["tokens_per_second"].append(tps)

        if compare_baseline:
            for _ in range(num_runs):
                inputs = self.target_tokenizer(prompt, return_tensors="pt", padding=True)
                input_ids = inputs["input_ids"].to(self.device)
                attention_mask = inputs["attention_mask"].to(self.device)
                start_time = time.time()
                with torch.no_grad():
                    output_ids = self.target_model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        max_length=input_ids.shape[1] + max_tokens,
                        do_sample=True,
                        temperature=temperature,
                        pad_token_id=self.target_tokenizer.pad_token_id
                    )
                elapsed = time.time() - start_time
                output_tokens = output_ids.shape[1] - input_ids.shape[1]
                tps = output_tokens / elapsed
                results["baseline"]["times"].append(elapsed)
                results["baseline"]["tokens_per_second"].append(tps)

        for method in results.keys():
            if results[method] is not None:
                avg_time = sum(results[method]["times"]) / num_runs
                avg_tps = sum(results[method]["tokens_per_second"]) / num_runs
                results[method]["avg_time"] = avg_time
                results[method]["avg_tokens_per_second"] = avg_tps

        if compare_baseline:
            speedup = results["baseline"]["avg_time"] / results["speculative"]["avg_time"]
            results["speedup"] = speedup
            results["latency_reduction"] = (1 - results["speculative"]["avg_time"] / results["baseline"]["avg_time"]) * 100

        return results


if __name__ == "__main__":
    target_model_name = "EleutherAI/pythia-1.4b-deduped"
    # draft_model_name = "EleutherAI/pythia-1.4b-deduped"
    draft_model_name = "EleutherAI/pythia-410m-deduped"


    TEMPERATURE = 0.2

    speedup = 0
    decoder = SpeculativeDecoder(
        target_model_name=target_model_name,
        draft_model_name=draft_model_name,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    test_prompts = [
        "The future of Artificial Intelligence is",
        "In the next ten years, renewable energy will",
        "Write a short story about a robot learning to feel emotions:",
        "Once upon a time, in a small village near the mountains, there lived",
        "Write the lyrics to the song 'Happy Birthday'.",
        "The first three planets from the Sun are",
        "Q: What is the capital of France?\nA:",
        "Q: Who wrote the play Hamlet?\nA:",
        "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n",
        "# Python function that reverses a string\ndef reverse_string(s):\n",
        "Explain how a transformer neural network works:",
        "The difference between TCP and UDP is",
        "The three laws of robotics are:\n1.",
        "Steps to bake a chocolate cake:\n1.",
        "The Roman Empire, which at its peak stretched from Britain to North Africa and from Spain to Mesopotamia, eventually fell because",
    ]

    for i, prompt in enumerate(test_prompts):
        print(f"\nBenchmarking Prompt {i+1}:")
        print(f"Prompt: {prompt}")
        results = decoder.benchmark(
            prompt=prompt,
            max_tokens=100,
            num_runs=3,
            compare_baseline=True,
            temperature=TEMPERATURE,
        )
        print(f"Average speculative decoding time: {results['speculative']['avg_time']:.2f} seconds")
        print(f"Average speculative tokens per second: {results['speculative']['avg_tokens_per_second']:.2f}")
        if results["baseline"] is not None:
            print(f"Average baseline decoding time: {results['baseline']['avg_time']:.2f} seconds")
            print(f"Average baseline tokens per second: {results['baseline']['avg_tokens_per_second']:.2f}")
            print(f"Speedup: {results['speedup']:.2f}x")
            print(f"Latency reduction: {results['latency_reduction']:.2f}%")
            speedup += results['speedup']

    # Sampling sanity check: strict equality is impossible under sampling.
    # Use same seed on both sides and visually compare the outputs.
    print("\n=== Sampling sanity check: speculative vs target sampling ===\n")
    max_tokens_check = 50

    for i, prompt in enumerate(test_prompts[:5]):
        print(f"Prompt {i+1}: {prompt!r}")

        torch.manual_seed(42)
        spec_ids = decoder.speculative_decode(
            prompt, max_tokens=max_tokens_check, temperature=TEMPERATURE, return_ids=True
        )

        inputs = decoder.target_tokenizer(prompt, return_tensors="pt", padding=True)
        input_ids_direct = inputs["input_ids"].to(decoder.device)
        attention_mask_direct = inputs["attention_mask"].to(decoder.device)

        torch.manual_seed(42)
        with torch.no_grad():
            direct_output = decoder.target_model.generate(
                input_ids_direct,
                attention_mask=attention_mask_direct,
                max_new_tokens=max_tokens_check,
                do_sample=True,
                temperature=TEMPERATURE,
                pad_token_id=decoder.target_tokenizer.pad_token_id,
            )
        direct_ids = direct_output[0, input_ids_direct.shape[1]:]

        spec_text = decoder.target_tokenizer.decode(spec_ids, skip_special_tokens=True)
        direct_text = decoder.target_tokenizer.decode(direct_ids, skip_special_tokens=True)
        print(f"  spec   text: {spec_text!r}")
        print(f"  direct text: {direct_text!r}")
        print()

    print("=" * 60)
    print("Note: sampling produces stochastic outputs; bit-exact equality is not expected.")
    print("Visual inspection — both outputs should be coherent English in similar style.")
