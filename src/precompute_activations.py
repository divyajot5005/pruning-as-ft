"""
Precompute and cache contrastive activation norms.

Run this ONCE to compute task (JSON) and general (prose) activation norms
on the base model. Saves to cache. Then prune_contrastive_mode.py loads
from cache instantly.

Uses single forward passes (NOT generation) for ~100x speedup.
Supports batching for further throughput on H100.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import argparse
import os
import time


def load_matched_scenarios(num_scenarios=50000):
    """Load scenarios from xlam. Create matched JSON + prose prompts."""
    dataset = load_dataset("Salesforce/xlam-function-calling-60k")
    samples = dataset["train"].shuffle(seed=42).select(range(num_scenarios))

    task_prompts = []
    general_prompts = []

    for sample in samples:
        tools = sample["tools"]
        query = sample["query"]

        task_prompts.append(
            f"You have access to the following tools:\n{tools}\n\n"
            f"User: {query}\n\n"
            "Respond ONLY with a JSON array of tool calls, nothing else:\n"
        )
        general_prompts.append(
            f"You have access to the following tools:\n{tools}\n\n"
            f"User: {query}\n\n"
            "Respond in natural language. Explain what you would do and why, "
            "but do NOT use JSON formatting:\n"
        )

    return task_prompts, general_prompts


def collect_activations_batched(model, tokenizer, device, prompts, mode_name, batch_size=8):
    """
    Single forward pass per prompt (NOT generation). ~100x faster.
    Processes prompts in batches for GPU throughput.
    """
    print(f"\n  Collecting {mode_name} activations from {len(prompts)} prompts "
          f"(batch_size={batch_size})...")

    activation_norms = {}
    activation_counts = {}
    hooks = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "lm_head" not in name:
            def hook_fn(mod, inp, out, layer_name=name):
                x = inp[0].detach().float()
                if x.dim() == 3:
                    norms = x.abs().mean(dim=(0, 1))
                elif x.dim() == 2:
                    norms = x.abs().mean(dim=0)
                else:
                    return
                if layer_name not in activation_norms:
                    activation_norms[layer_name] = torch.zeros_like(norms)
                    activation_counts[layer_name] = 0
                activation_norms[layer_name] += norms
                activation_counts[layer_name] += 1
            hooks.append(module.register_forward_hook(hook_fn))

    model.eval()
    t0 = time.time()

    # Process in batches
    for batch_start in range(0, len(prompts), batch_size):
        batch_end = min(batch_start + batch_size, len(prompts))
        batch_prompts = prompts[batch_start:batch_end]

        inputs = tokenizer(
            batch_prompts, return_tensors="pt",
            truncation=True, max_length=1024,
            padding=True
        ).to(device)

        if "token_type_ids" not in inputs:
            inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])

        with torch.no_grad():
            model(**inputs)  # Single forward pass, no generation

        done = batch_end
        if done % (batch_size * 50) == 0 or done == len(prompts):
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (len(prompts) - done) / rate if rate > 0 else 0
            print(f"    [{mode_name}] {done:,}/{len(prompts):,} | "
                  f"{rate:.0f} prompts/s | ETA: {eta:.0f}s")

    for h in hooks:
        h.remove()

    for name in activation_norms:
        activation_norms[name] /= max(activation_counts[name], 1)

    elapsed = time.time() - t0
    print(f"    Done: {len(activation_norms)} layers in {elapsed:.1f}s "
          f"({len(prompts)/elapsed:.0f} prompts/s)")
    return activation_norms


def main():
    parser = argparse.ArgumentParser(description="Precompute contrastive activation cache")
    parser.add_argument("--model_name", type=str, default="google/gemma-3-4b-it")
    parser.add_argument("--num_scenarios", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for forward passes (increase for H100)")
    parser.add_argument("--cache_dir", type=str,
                        default="/scratch/hrishikesh/divyajot/pruning-as-ft/cache-activations")
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)

    model_short = args.model_name.replace("/", "_")
    cache_file = os.path.join(
        args.cache_dir,
        f"activations_{model_short}_{args.num_scenarios}.pt"
    )

    if os.path.exists(cache_file):
        print(f"Cache already exists: {cache_file}")
        print("Delete it to recompute, or use directly in prune_contrastive_mode.py")
        return

    print(f"{'='*60}")
    print(f"  Precomputing Contrastive Activations")
    print(f"  Model: {args.model_name}")
    print(f"  Scenarios: {args.num_scenarios:,}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Output: {cache_file}")
    print(f"{'='*60}")

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    device = next(model.parameters()).device

    # Load scenarios
    print(f"\nLoading {args.num_scenarios:,} matched scenarios...")
    t0 = time.time()
    task_prompts, general_prompts = load_matched_scenarios(num_scenarios=args.num_scenarios)
    print(f"  Loaded in {time.time()-t0:.1f}s")

    # Collect activations — single forward pass, batched
    task_norms = collect_activations_batched(
        model, tokenizer, device, task_prompts, "TASK", batch_size=args.batch_size
    )
    general_norms = collect_activations_batched(
        model, tokenizer, device, general_prompts, "GENERAL", batch_size=args.batch_size
    )

    # Save
    print(f"\nSaving to {cache_file}...")
    cache_data = {
        "task_norms": {k: v.cpu() for k, v in task_norms.items()},
        "general_norms": {k: v.cpu() for k, v in general_norms.items()},
        "model_name": args.model_name,
        "num_scenarios": args.num_scenarios,
    }
    torch.save(cache_data, cache_file)

    size_mb = os.path.getsize(cache_file) / 1024 / 1024
    print(f"  Saved! ({size_mb:.1f} MB)")
    print(f"\nNow run prune_contrastive_mode.py — it will load from cache automatically.")


if __name__ == "__main__":
    main()
