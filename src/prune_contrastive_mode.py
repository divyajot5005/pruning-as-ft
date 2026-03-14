"""
Contrastive Mode Pruning: Can pruning IMPROVE accuracy?

Core idea: The model has two "modes" — JSON output and natural language output.
They compete. If we prune the natural language circuit while preserving the JSON
circuit, we bias the model toward structured output.

Method:
1. Collect activations during successful JSON generation ("task mode")
2. Collect activations during natural language generation ("general mode")  
3. For each weight: score = importance_for_task - importance_for_general
   High score → weight is JSON-critical → PROTECT
   Low/negative score → weight is language-critical → PRUNE
4. By removing language-mode weights, we shift the model's output distribution
   toward JSON, potentially INCREASING task accuracy.

This is the only pruning approach that can plausibly increase accuracy,
because it removes competing circuits rather than just unused capacity.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import argparse
import os
import json
from collections import defaultdict


def load_matched_scenarios(num_scenarios=200):
    """
    Load scenarios from xlam dataset. Each scenario has tools + query.
    We create TWO prompts from each: one asking for JSON, one for prose.
    Same content, only format instruction differs → isolates the FORMAT circuit.
    """
    dataset = load_dataset("Salesforce/xlam-function-calling-60k")
    samples = dataset["train"].shuffle(seed=42).select(range(num_scenarios))

    task_prompts = []
    general_prompts = []

    for sample in samples:
        tools = sample["tools"]
        query = sample["query"]

        # JSON mode: ask for structured JSON output
        json_prompt = (
            f"You have access to the following tools:\n{tools}\n\n"
            f"User: {query}\n\n"
            "Respond ONLY with a JSON array of tool calls, nothing else:\n"
        )

        # Prose mode: SAME tools + query, but ask for natural language
        prose_prompt = (
            f"You have access to the following tools:\n{tools}\n\n"
            f"User: {query}\n\n"
            "Respond in natural language. Explain what you would do and why, "
            "but do NOT use JSON formatting:\n"
        )

        task_prompts.append({"prompt": json_prompt})
        general_prompts.append(prose_prompt)

    return task_prompts, general_prompts


def collect_mode_activations(model, tokenizer, device, prompts, mode_name, max_new_tokens=200):
    """
    Generate responses from a list of prompts and collect per-layer
    input activation norms. Returns averaged activation norms.
    """
    print(f"\n  Collecting {mode_name} activations from {len(prompts)} prompts...")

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
    for i, prompt_data in enumerate(prompts):
        prompt = prompt_data if isinstance(prompt_data, str) else prompt_data["prompt"]

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        if "token_type_ids" not in inputs:
            inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])

        with torch.no_grad():
            # Generate to capture the full circuit during response production
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=0.01, pad_token_id=tokenizer.eos_token_id
            )

        if i < 2:
            input_len = inputs["input_ids"].shape[1]
            resp = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
            print(f"    [{mode_name} {i+1}]: {resp[:80]}...")

        if (i + 1) % 10 == 0:
            print(f"    Progress: {i+1}/{len(prompts)}")

    for h in hooks:
        h.remove()

    for name in activation_norms:
        activation_norms[name] /= max(activation_counts[name], 1)

    print(f"    Collected from {len(activation_norms)} layers")
    return activation_norms





def apply_contrastive_pruning(model, task_norms, general_norms, prune_pct=0.2, contrastive_strength=0.3):
    """
    Nudged Wanda: standard Wanda importance (|W| × |X_task|) as the base,
    with a contrastive nudge that prefers pruning prose-biased weights.
    
    score = wanda_importance * (1 + strength * contrast_ratio)
    
    where contrast_ratio = (act_task - act_general) / (act_task + act_general)
    ranges from -1 (pure general) to +1 (pure task)
    
    This ensures:
    - Small unimportant weights still get pruned first (Wanda base)
    - Among equally unimportant weights, prose-biased ones are preferred
    - Large critical weights are NEVER pruned regardless of contrastive signal
    """
    print(f"\nApplying nudged-Wanda pruning at {prune_pct*100:.0f}% "
          f"(contrastive_strength={contrastive_strength})...")

    total_weights = 0
    total_pruned = 0
    layer_stats = {}

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name not in task_norms or name not in general_norms:
            continue
        if "lm_head" in name:
            continue

        W = module.weight.data.float()
        X_task = task_norms[name].to(W.device)
        X_general = general_norms[name].to(W.device)

        # Base: standard Wanda importance using TASK activations
        wanda_importance = W.abs() * X_task.unsqueeze(0)  # [out, in]

        # Contrastive nudge: how task-specific is each input feature?
        # +1 = purely task-activated, -1 = purely general-activated
        eps = 1e-8
        contrast_ratio = (X_task - X_general) / (X_task + X_general + eps)  # [in]

        # Nudge: multiply importance by (1 + strength * contrast)
        # Task-biased features get boosted → harder to prune
        # General-biased features get reduced → easier to prune
        score = wanda_importance * (1.0 + contrastive_strength * contrast_ratio.unsqueeze(0))

        # Per-row pruning
        n_prune_per_row = max(1, int(prune_pct * score.shape[1]))

        sorted_scores, _ = torch.sort(score, dim=1)
        thresholds = sorted_scores[:, n_prune_per_row - 1].unsqueeze(1)

        mask = (score > thresholds).to(module.weight.dtype)
        module.weight.data *= mask.to(module.weight.device, dtype=module.weight.dtype)

        layer_pruned = (mask == 0).sum().item()
        layer_total = mask.numel()
        total_pruned += layer_pruned
        total_weights += layer_total

        # Track how much the contrastive nudge actually changed vs pure Wanda
        contrast_mean = contrast_ratio.mean().item()
        layer_stats[name] = {
            "pruned": layer_pruned,
            "total": layer_total,
            "pct": layer_pruned / max(layer_total, 1) * 100,
            "contrast_mean": contrast_mean,
        }

    print(f"  Pruned {total_pruned:,}/{total_weights:,} weights "
          f"({total_pruned/max(total_weights,1)*100:.1f}%)")
    return model, layer_stats


def evaluate_tool_calling(model, tokenizer, device, num_test=10000, explicit_prompt=False):
    """Evaluate on the REMAINING 10K samples (non-overlapping with 50K calibration).
    
    explicit_prompt=False → neutral 'Assistant:' prompt (real test of circuit shift)
    explicit_prompt=True  → explicit JSON instruction (upper bound / circuit-intact check)
    """
    dataset = load_dataset("Salesforce/xlam-function-calling-60k")
    # Same shuffle as calibration (seed=42), but take indices [50000:60000]
    full_shuffled = dataset["train"].shuffle(seed=42)
    test_data = full_shuffled.select(range(50000, min(50000 + num_test, len(full_shuffled))))

    valid = 0
    total = 0
    model.eval()

    for i, sample in enumerate(test_data):
        if explicit_prompt:
            # E4: explicit JSON instruction (upper bound)
            prompt = (
                f"You have access to the following tools:\n{sample['tools']}\n\n"
                f"User: {sample['query']}\n\n"
                "Respond ONLY with a JSON array of tool calls, nothing else:\n"
            )
        else:
            # E1/E2/E3: neutral prompt — circuit shift test
            prompt = (
                f"You have access to the following tools:\n{sample['tools']}\n\n"
                f"User: {sample['query']}\n\n"
                "Assistant:\n"
            )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        if "token_type_ids" not in inputs:
            inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=200, temperature=0.01,
                pad_token_id=tokenizer.eos_token_id
            )

        input_len = inputs["input_ids"].shape[1]
        response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()

        # Clean up markdown fences
        clean = response
        if "```json" in clean:
            clean = clean.split("```json")[1].split("```")[0].strip()
        elif "```" in clean:
            clean = clean.split("```")[1].split("```")[0].strip()

        try:
            parsed = json.loads(clean)
            if isinstance(parsed, (list, dict)):
                valid += 1
        except json.JSONDecodeError:
            pass
        total += 1

        if i < 5:
            status = "VALID" if valid > (total - 1) else "INVALID"
            print(f"    [{status}] {response[:100]}...")
        elif (i + 1) % 500 == 0:
            print(f"    Progress: {i+1}/{len(test_data)} | Valid so far: {valid}/{total} ({valid/total*100:.1f}%)")

    accuracy = valid / total * 100
    print(f"\n  JSON Validity: {valid}/{total} = {accuracy:.1f}%")
    return accuracy


def evaluate_imdb(model, tokenizer, device, num_test=100):
    """IMDB sentiment classification accuracy."""
    dataset = load_dataset("imdb")
    test_data = dataset["test"].shuffle(seed=42).select(range(num_test))
    correct = 0
    model.eval()
    for sample in test_data:
        text = sample["text"][:1000]
        label = "Positive" if sample["label"] == 1 else "Negative"
        prompt = (
            "Instruction: Classify the sentiment of the following review as either "
            f"'Positive' or 'Negative'. Return strictly just the label.\n\nReview: {text}\n\n"
            "Sentiment (Positive/Negative): "
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
        if "token_type_ids" not in inputs:
            inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=5, temperature=0.01,
                                     pad_token_id=tokenizer.eos_token_id)
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if label.lower() in response.lower():
            correct += 1
    accuracy = correct / num_test * 100
    print(f"  IMDB Accuracy: {correct}/{num_test} = {accuracy:.1f}%")
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Contrastive Mode Pruning")
    parser.add_argument("--model_name", type=str, default="google/gemma-3-4b-it")
    parser.add_argument("--prune_pct", type=float, default=0.1,
                        help="Fraction of weights to prune per row (start conservative!)")
    parser.add_argument("--num_scenarios", type=int, default=3000,
                        help="Number of matched scenarios from xlam dataset")
    parser.add_argument("--contrastive_strength", type=float, default=0.3,
                        help="How much the contrastive signal nudges Wanda (0=pure Wanda, 1=strong nudge)")
    parser.add_argument("--cache_dir", type=str,
                        default="/scratch/hrishikesh/divyajot/pruning-as-ft/cache-activations",
                        help="Directory to cache activation norms")
    parser.add_argument("--explicit_prompt", action="store_true",
                        help="E4: use explicit JSON instruction in eval (upper bound)")
    parser.add_argument("--output_dir", type=str, default="./results/prune_contrastive_mode")
    parser.add_argument("--sweep", action="store_true",
                        help="Try multiple prune_pct values and find the best")
    parser.add_argument("--skip_imdb", action="store_true",
                        help="Skip IMDB evaluation (JSON only)")
    parser.add_argument("--num_test", type=int, default=600,
                        help="Number of test samples for JSON evaluation")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"  Contrastive Mode Pruning")
    print(f"  Can pruning IMPROVE accuracy?")
    print(f"  Model: {args.model_name}")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    device = next(model.parameters()).device

    # ── Baseline ────────────────────────────────────────────────
    print("\n=== BASELINE ===")
    baseline_json = evaluate_tool_calling(model, tokenizer, device, num_test=args.num_test,
                                          explicit_prompt=args.explicit_prompt)
    baseline_imdb = 0.0
    if not args.skip_imdb:
        baseline_imdb = evaluate_imdb(model, tokenizer, device)

    # ── Activation collection (with caching) ──────────────────────
    model_short = args.model_name.replace("/", "_")
    cache_file = os.path.join(
        args.cache_dir,
        f"activations_{model_short}_{args.num_scenarios}.pt"
    )
    os.makedirs(args.cache_dir, exist_ok=True)

    if os.path.exists(cache_file):
        print(f"\n=== Loading cached activations from {cache_file} ===")
        cached = torch.load(cache_file, weights_only=False)
        task_norms = cached["task_norms"]
        general_norms = cached["general_norms"]
        # Move to device
        for name in task_norms:
            task_norms[name] = task_norms[name].to(device)
        for name in general_norms:
            general_norms[name] = general_norms[name].to(device)
        print(f"  Loaded {len(task_norms)} layers from cache.")
    else:
        print(f"\nLoading {args.num_scenarios} matched scenarios from xlam...")
        task_prompts, general_prompts = load_matched_scenarios(num_scenarios=args.num_scenarios)
        print(f"  Created {len(task_prompts)} matched pairs (JSON + prose)")

        print("\n=== Collecting TASK-mode activations (JSON generation) ===")
        task_norms = collect_mode_activations(model, tokenizer, device, task_prompts, "TASK", max_new_tokens=200)

        print("\n=== Collecting GENERAL-mode activations (natural language) ===")
        general_norms = collect_mode_activations(model, tokenizer, device, general_prompts, "GENERAL", max_new_tokens=150)

        # Save to cache (move to CPU for storage)
        print(f"\n  Saving activations to {cache_file}...")
        cache_data = {
            "task_norms": {k: v.cpu() for k, v in task_norms.items()},
            "general_norms": {k: v.cpu() for k, v in general_norms.items()},
            "model_name": args.model_name,
            "num_scenarios": args.num_scenarios,
        }
        torch.save(cache_data, cache_file)
        print("  Cached!")

    if args.sweep:
        # ── Sweep: try multiple pruning levels ──────────────────
        print("\n" + "="*60)
        print("  SWEEP: Testing multiple pruning levels")
        print("="*60)

        results = [{"prune_pct": 0.0, "json": baseline_json, "imdb": baseline_imdb}]

        for pct in [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]:
            print(f"\n--- Pruning at {pct*100:.0f}% ---")

            # Reload fresh model for each level
            test_model = AutoModelForCausalLM.from_pretrained(
                args.model_name, torch_dtype=torch.bfloat16, device_map="auto"
            )

            test_model, _ = apply_contrastive_pruning(test_model, task_norms, general_norms, prune_pct=pct, contrastive_strength=args.contrastive_strength)

            json_acc = evaluate_tool_calling(test_model, tokenizer, device, num_test=args.num_test,
                                             explicit_prompt=args.explicit_prompt)
            imdb_acc = 0.0
            if not args.skip_imdb:
                imdb_acc = evaluate_imdb(test_model, tokenizer, device)

            results.append({"prune_pct": pct, "json": json_acc, "imdb": imdb_acc})

            # Cleanup
            del test_model
            torch.cuda.empty_cache()

        # Print sweep results
        print(f"\n{'='*60}")
        print(f"  SWEEP RESULTS")
        print(f"{'='*60}")
        print(f"\n{'Prune%':<10s} {'JSON Valid%':<15s} {'IMDB Acc%':<15s} {'JSON Δ':<10s} {'IMDB Δ':<10s}")
        print("-" * 60)
        for r in results:
            json_delta = r["json"] - baseline_json
            imdb_delta = r["imdb"] - baseline_imdb
            json_sign = "+" if json_delta >= 0 else ""
            imdb_sign = "+" if imdb_delta >= 0 else ""
            print(f"{r['prune_pct']*100:<9.0f}% {r['json']:<14.1f}% {r['imdb']:<14.1f}% "
                  f"{json_sign}{json_delta:<9.1f} {imdb_sign}{imdb_delta:<9.1f}")

        # Save results
        with open(os.path.join(args.output_dir, "sweep_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    else:
        # ── Single pruning level ────────────────────────────────
        model, layer_stats = apply_contrastive_pruning(model, task_norms, general_norms, prune_pct=args.prune_pct, contrastive_strength=args.contrastive_strength)

        print("\n=== AFTER PRUNING ===")
        after_json = evaluate_tool_calling(model, tokenizer, device, num_test=args.num_test,
                                           explicit_prompt=args.explicit_prompt)
        after_imdb = 0.0
        if not args.skip_imdb:
            after_imdb = evaluate_imdb(model, tokenizer, device)

        print(f"\n{'='*60}")
        print(f"  RESULTS")
        print(f"{'='*60}")
        print(f"  JSON Validity: {baseline_json:.1f}% → {after_json:.1f}% "
              f"({'+'if after_json >= baseline_json else ''}{after_json - baseline_json:.1f}%)")
        print(f"  IMDB Accuracy: {baseline_imdb:.1f}% → {after_imdb:.1f}% "
              f"({'+'if after_imdb >= baseline_imdb else ''}{after_imdb - baseline_imdb:.1f}%)")

        if after_json > baseline_json:
            print(f"\n  >>> JSON accuracy IMPROVED by pruning! <<<")
        if after_imdb < baseline_imdb:
            print(f"  >>> IMDB accuracy decreased (expected — general capability pruned)")

        # Save model
        print(f"\nSaving to {args.output_dir}...")
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
