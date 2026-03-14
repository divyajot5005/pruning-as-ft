"""
Batch-Iterative Contrastive Pruning

Works like SGD: small batches, small prune steps, many iterations.

For each batch:
  1. Take N matched pairs (JSON prompt + prose prompt for same query)
  2. Forward pass both → compute contrastive activation difference
  3. Prune a tiny fraction of weights (nudged Wanda)
  4. Move to next batch, repeat on the now-pruned model

The model gets progressively pruned over thousands of small steps,
like how SGD progressively updates weights over training.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import argparse
import os
import json
import time


def generate_and_collect_norms(model, tokenizer, device, prompts, max_new_tokens=200):
    """
    Run generation on a batch of prompts, collect per-layer input activation norms.
    Returns dict: layer_name -> averaged activation norm vector.
    """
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
    with torch.no_grad():
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
            if "token_type_ids" not in inputs:
                inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])
            model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=0.01, pad_token_id=tokenizer.eos_token_id
            )

    for h in hooks:
        h.remove()

    for name in activation_norms:
        activation_norms[name] /= max(activation_counts[name], 1)

    return activation_norms


def prune_step(model, task_norms, general_norms, prune_pct=0.001, contrastive_strength=0.3):
    """
    Single micro-prune step: nudged Wanda on a tiny fraction of weights.
    Only prunes weights that are CURRENTLY non-zero (skips already pruned).
    """
    total_pruned = 0
    total_eligible = 0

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

        # Wanda base
        wanda_importance = W.abs() * X_task.unsqueeze(0)

        # Contrastive nudge
        eps = 1e-8
        contrast_ratio = (X_task - X_general) / (X_task + X_general + eps)
        score = wanda_importance * (1.0 + contrastive_strength * contrast_ratio.unsqueeze(0))

        # Mask: only consider currently non-zero weights
        alive_mask = (W != 0)

        # Per-row: prune the bottom prune_pct% of ALIVE weights
        for row_idx in range(score.shape[0]):
            alive_in_row = alive_mask[row_idx]
            n_alive = alive_in_row.sum().item()
            if n_alive == 0:
                continue

            n_prune = max(1, int(prune_pct * n_alive))
            row_scores = score[row_idx]

            # Set dead weights to inf so they're never re-selected
            row_scores[~alive_in_row] = float('inf')

            threshold = torch.kthvalue(row_scores, n_prune).values.item()
            prune_mask = (row_scores <= threshold) & alive_in_row

            module.weight.data[row_idx][prune_mask] = 0.0

            total_pruned += prune_mask.sum().item()
            total_eligible += n_alive

    return total_pruned, total_eligible


def get_sparsity(model):
    """Calculate overall sparsity of Linear layers (excluding lm_head/embed)."""
    total = 0
    zeroed = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "lm_head" not in name and "embed" not in name:
            total += module.weight.numel()
            zeroed += (module.weight.data == 0).sum().item()
    return zeroed / max(total, 1)


def evaluate_tool_calling(model, tokenizer, device, test_data, num_eval=500):
    """Evaluate JSON validity on a subset of test data."""
    valid = 0
    total = 0
    model.eval()

    eval_samples = test_data.select(range(min(num_eval, len(test_data))))

    for i, sample in enumerate(eval_samples):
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

    accuracy = valid / max(total, 1) * 100
    return accuracy, valid, total


def main():
    parser = argparse.ArgumentParser(description="Batch-Iterative Contrastive Pruning")
    parser.add_argument("--model_name", type=str, default="google/gemma-3-4b-it")
    parser.add_argument("--target_sparsity", type=float, default=0.20,
                        help="Stop when this sparsity is reached")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Matched pairs per batch")
    parser.add_argument("--prune_per_step", type=float, default=0.002,
                        help="Fraction of alive weights to prune per step (0.002 = 0.2%%)")
    parser.add_argument("--contrastive_strength", type=float, default=0.3)
    parser.add_argument("--eval_every", type=int, default=50,
                        help="Evaluate every N batches")
    parser.add_argument("--num_eval", type=int, default=200,
                        help="Samples per evaluation checkpoint")
    parser.add_argument("--output_dir", type=str, default="./results/prune_batch_iterative")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"  Batch-Iterative Contrastive Pruning")
    print(f"  Target sparsity: {args.target_sparsity*100:.0f}%")
    print(f"  Batch size: {args.batch_size} matched pairs")
    print(f"  Prune per step: {args.prune_per_step*100:.2f}%")
    print(f"  Eval every: {args.eval_every} batches")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    device = next(model.parameters()).device

    # Load dataset: 50K for calibration batches, 10K for eval
    print("\nLoading xlam dataset...")
    dataset = load_dataset("Salesforce/xlam-function-calling-60k")
    full_shuffled = dataset["train"].shuffle(seed=42)
    cal_data = full_shuffled.select(range(50000))
    test_data = full_shuffled.select(range(50000, 60000))
    print(f"  Calibration: {len(cal_data)} | Test: {len(test_data)}")

    # Baseline
    print("\n=== BASELINE ===")
    base_acc, base_valid, base_total = evaluate_tool_calling(
        model, tokenizer, device, test_data, num_eval=args.num_eval
    )
    print(f"  JSON Validity: {base_valid}/{base_total} = {base_acc:.1f}%")

    # ── Batch-iterative pruning loop ────────────────────────────
    log = [{"step": 0, "sparsity": 0.0, "json_acc": base_acc}]
    step = 0
    batch_start = 0

    t_start = time.time()

    while True:
        sparsity = get_sparsity(model)
        if sparsity >= args.target_sparsity:
            print(f"\n>> Reached target sparsity ({sparsity*100:.1f}%)")
            break

        # Get next batch (wrap around if needed)
        batch_end = batch_start + args.batch_size
        if batch_end > len(cal_data):
            batch_start = 0
            batch_end = args.batch_size

        batch = cal_data.select(range(batch_start, batch_end))
        batch_start = batch_end

        # Build matched prompts for this batch
        json_prompts = []
        prose_prompts = []
        for sample in batch:
            json_prompts.append(
                f"You have access to the following tools:\n{sample['tools']}\n\n"
                f"User: {sample['query']}\n\n"
                "Respond ONLY with a JSON array of tool calls, nothing else:\n"
            )
            prose_prompts.append(
                f"You have access to the following tools:\n{sample['tools']}\n\n"
                f"User: {sample['query']}\n\n"
                "Respond in natural language. Explain what you would do and why, "
                "but do NOT use JSON formatting:\n"
            )

        # Collect activations for this batch
        task_norms = generate_and_collect_norms(model, tokenizer, device, json_prompts, max_new_tokens=150)
        general_norms = generate_and_collect_norms(model, tokenizer, device, prose_prompts, max_new_tokens=100)

        # Micro-prune
        pruned, eligible = prune_step(
            model, task_norms, general_norms,
            prune_pct=args.prune_per_step,
            contrastive_strength=args.contrastive_strength
        )

        step += 1
        elapsed = time.time() - t_start

        if step % 10 == 0:
            sp = get_sparsity(model)
            print(f"  Step {step:4d} | Sparsity: {sp*100:.2f}% | "
                  f"Pruned: {pruned:,} | Elapsed: {elapsed:.0f}s")

        # Evaluate periodically
        if step % args.eval_every == 0:
            sp = get_sparsity(model)
            acc, valid, total = evaluate_tool_calling(
                model, tokenizer, device, test_data, num_eval=args.num_eval
            )
            log.append({"step": step, "sparsity": sp, "json_acc": acc})

            delta = acc - base_acc
            sign = "+" if delta >= 0 else ""
            print(f"\n  === Step {step} eval === Sparsity: {sp*100:.1f}% | "
                  f"JSON: {valid}/{total} = {acc:.1f}% ({sign}{delta:.1f}%)\n")

    # ── Final evaluation ────────────────────────────────────────
    final_sparsity = get_sparsity(model)
    print(f"\n=== FINAL EVALUATION (sparsity: {final_sparsity*100:.1f}%) ===")
    final_acc, final_valid, final_total = evaluate_tool_calling(
        model, tokenizer, device, test_data, num_eval=args.num_eval
    )
    log.append({"step": step, "sparsity": final_sparsity, "json_acc": final_acc})

    # Summary
    print(f"\n{'='*60}")
    print(f"  RESULTS")
    print(f"{'='*60}")
    print(f"\n{'Step':<8s} {'Sparsity':<12s} {'JSON Valid%':<15s} {'Δ':>8s}")
    print("-" * 43)
    for entry in log:
        delta = entry["json_acc"] - base_acc
        sign = "+" if delta >= 0 else ""
        print(f"{entry['step']:<8d} {entry['sparsity']*100:<11.1f}% "
              f"{entry['json_acc']:<14.1f}% {sign}{delta:>7.1f}")

    # Save
    print(f"\nSaving to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with open(os.path.join(args.output_dir, "training_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print("Done!")


if __name__ == "__main__":
    main()
