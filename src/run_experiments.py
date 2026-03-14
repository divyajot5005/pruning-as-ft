"""
run_experiments.py  —  Full experiment suite for ACL SRW paper.

Runs:
  E1  Main sweep  (contrastive, neutral prompt, high sample count)
  E2  Ablation    (pure Wanda vs contrastive nudge)
  E3  IMDB        (general capability at sweet spot)
  E4  Upper bound (explicit JSON prompt on pruned model)
  E5  Qualitative (print 20 examples: base vs pruned, neutral prompt)

All results are saved to --results_dir as JSON + a summary table printed at end.
"""

import subprocess
import json
import os
import sys
import time
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


# ── Config ────────────────────────────────────────────────────────────────────
MODEL          = "google/gemma-3-4b-it"
NUM_SCENARIOS  = 3000          # calibration (contrastive identification)
NUM_TEST       = 1000          # eval samples per condition (generous for stats)
IMDB_TEST      = 500           # IMDB eval samples
SWEEP_LEVELS   = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
SWEET_SPOT_PCT = 0.02          # best pruning level from initial experiments
STRENGTH       = 0.3
CACHE_DIR      = "/scratch/hrishikesh/divyajot/pruning-as-ft/cache-activations"
RESULTS_DIR    = "./results/acl_experiments"
SRC_DIR        = os.path.dirname(os.path.abspath(__file__))
PRUNE_SCRIPT   = os.path.join(SRC_DIR, "prune_contrastive_mode.py")
# ──────────────────────────────────────────────────────────────────────────────


def run(cmd, label):
    """Run a command, stream output, return JSON result path."""
    print(f"\n{'='*60}")
    print(f"  Running: {label}")
    print(f"{'='*60}")
    print(f"  CMD: {' '.join(cmd)}\n")
    t0 = time.time()
    ret = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0
    ok = "✓" if ret.returncode == 0 else "✗ FAILED"
    print(f"\n  [{ok}] {label} — {elapsed/60:.1f} min")
    return ret.returncode == 0


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def e1_main_sweep(results_dir):
    """E1: Contrastive pruning at multiple sparsity levels, neutral prompt."""
    out = os.path.join(results_dir, "e1_main_sweep")
    os.makedirs(out, exist_ok=True)
    cmd = [
        sys.executable, PRUNE_SCRIPT,
        "--model_name", MODEL,
        "--sweep",
        "--skip_imdb",
        "--num_scenarios", str(NUM_SCENARIOS),
        "--num_test", str(NUM_TEST),
        "--contrastive_strength", str(STRENGTH),
        "--cache_dir", CACHE_DIR,
        "--output_dir", out,
    ]
    return run(cmd, "E1: Main Sweep (contrastive, neutral prompt)")


def e2_ablation_wanda(results_dir):
    """E2: Pure Wanda (strength=0) — proves contrastive signal matters."""
    out = os.path.join(results_dir, "e2_ablation_wanda")
    os.makedirs(out, exist_ok=True)
    cmd = [
        sys.executable, PRUNE_SCRIPT,
        "--model_name", MODEL,
        "--sweep",
        "--skip_imdb",
        "--num_scenarios", str(NUM_SCENARIOS),
        "--num_test", str(NUM_TEST),
        "--contrastive_strength", "0.0",
        "--cache_dir", CACHE_DIR,
        "--output_dir", out,
    ]
    return run(cmd, "E2: Ablation — Pure Wanda (strength=0.0)")


def e3_imdb(results_dir):
    """E3: General capability (IMDB) at sweet spot, no --skip_imdb."""
    out = os.path.join(results_dir, "e3_imdb")
    os.makedirs(out, exist_ok=True)
    cmd = [
        sys.executable, PRUNE_SCRIPT,
        "--model_name", MODEL,
        "--prune_pct", str(SWEET_SPOT_PCT),
        "--num_scenarios", str(NUM_SCENARIOS),
        "--num_test", str(NUM_TEST),
        "--contrastive_strength", str(STRENGTH),
        "--cache_dir", CACHE_DIR,
        "--output_dir", out,
        # no --skip_imdb → IMDB runs
    ]
    return run(cmd, f"E3: IMDB General Capability at {SWEET_SPOT_PCT*100:.0f}% sparsity")


def e4_explicit_prompt(results_dir):
    """E4: Same pruned model, but explicit JSON prompt → upper bound."""
    out = os.path.join(results_dir, "e4_explicit_prompt")
    os.makedirs(out, exist_ok=True)
    cmd = [
        sys.executable, PRUNE_SCRIPT,
        "--model_name", MODEL,
        "--prune_pct", str(SWEET_SPOT_PCT),
        "--num_scenarios", str(NUM_SCENARIOS),
        "--num_test", str(NUM_TEST),
        "--contrastive_strength", str(STRENGTH),
        "--cache_dir", CACHE_DIR,
        "--skip_imdb",
        "--explicit_prompt",      # <-- uses explicit "Output ONLY JSON" prompt
        "--output_dir", out,
    ]
    return run(cmd, "E4: Explicit JSON Prompt (upper bound, circuit-intact check)")


def e5_qualitative(results_dir):
    """E5: Print 20 side-by-side examples — base vs pruned model, neutral prompt."""
    out = os.path.join(results_dir, "e5_qualitative")
    os.makedirs(out, exist_ok=True)
    qual_file = os.path.join(out, "qualitative_examples.json")

    print(f"\n{'='*60}")
    print(f"  Running: E5 — Qualitative Examples")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model
    print("  Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="auto"
    )
    device = next(base_model.parameters()).device

    # Load pruned model if it exists
    pruned_path = os.path.join(results_dir, "e1_main_sweep")
    if not os.path.exists(os.path.join(pruned_path, "config.json")):
        print(f"  [!] No pruned model found at {pruned_path}. Run E1 first.")
        print(f"  [!] Skipping E5.")
        return False

    print("  Loading pruned model...")
    pruned_model = AutoModelForCausalLM.from_pretrained(
        pruned_path, torch_dtype=torch.bfloat16, device_map="auto"
    )

    # Load test samples
    dataset = load_dataset("Salesforce/xlam-function-calling-60k")
    full_shuffled = dataset["train"].shuffle(seed=42)
    test_data = full_shuffled.select(range(50000, 50020))  # 20 samples

    examples = []
    for i, sample in enumerate(test_data):
        prompt = (
            f"You have access to the following tools:\n{sample['tools']}\n\n"
            f"User: {sample['query']}\n\n"
            "Assistant:\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt",
                           truncation=True, max_length=1024).to(device)
        if "token_type_ids" not in inputs:
            inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])

        with torch.no_grad():
            base_out = base_model.generate(**inputs, max_new_tokens=200,
                                           temperature=0.01, pad_token_id=tokenizer.eos_token_id)
            pruned_out = pruned_model.generate(**inputs, max_new_tokens=200,
                                               temperature=0.01, pad_token_id=tokenizer.eos_token_id)

        iL = inputs["input_ids"].shape[1]
        base_resp = tokenizer.decode(base_out[0][iL:], skip_special_tokens=True).strip()
        pruned_resp = tokenizer.decode(pruned_out[0][iL:], skip_special_tokens=True).strip()

        def is_valid_json(s):
            for cand in [s,
                         s.split("```json")[1].split("```")[0].strip() if "```json" in s else "",
                         s.split("```")[1].split("```")[0].strip() if "```" in s else ""]:
                try:
                    import json as _json
                    p = _json.loads(cand)
                    if isinstance(p, (list, dict)):
                        return True
                except Exception:
                    pass
            return False

        base_valid = is_valid_json(base_resp)
        pruned_valid = is_valid_json(pruned_resp)

        examples.append({
            "sample_id": i,
            "query": sample["query"],
            "base_response": base_resp,
            "base_valid_json": base_valid,
            "pruned_response": pruned_resp,
            "pruned_valid_json": pruned_valid,
            "interesting": (not base_valid and pruned_valid),
        })

        status = "✓ INTERESTING" if (not base_valid and pruned_valid) else \
                 "- same" if (base_valid == pruned_valid) else "? changed"
        print(f"  [{i+1:2d}] {status} | Q: {sample['query'][:60]}...")

    with open(qual_file, "w") as f:
        json.dump(examples, f, indent=2)

    interesting = [e for e in examples if e["interesting"]]
    print(f"\n  Saved to {qual_file}")
    print(f"  Interesting (base=prose, pruned=JSON): {len(interesting)}/20")
    return True


def print_summary(results_dir):
    """Print consolidated results table."""
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT SUMMARY")
    print(f"{'='*70}")

    # E1 + E2 side-by-side
    e1 = load_json(os.path.join(results_dir, "e1_main_sweep", "sweep_results.json"))
    e2 = load_json(os.path.join(results_dir, "e2_ablation_wanda", "sweep_results.json"))

    if e1 and e2:
        print(f"\n  E1 vs E2: Contrastive Nudge vs Pure Wanda")
        print(f"  {'Prune%':<10} {'Contrastive%':<15} {'Pure Wanda%':<15} {'Δ (nudge benefit)'}")
        print(f"  {'-'*55}")
        for r1, r2 in zip(e1, e2):
            delta = r1["json"] - r2["json"]
            sign = "+" if delta >= 0 else ""
            print(f"  {r1['prune_pct']*100:<10.0f} {r1['json']:<15.1f} {r2['json']:<15.1f} {sign}{delta:.1f}")
    else:
        print("  [E1/E2 results not yet available]")

    # E3
    print(f"\n  E3: General Capability (IMDB) at {SWEET_SPOT_PCT*100:.0f}% sparsity")
    e3_out = os.path.join(results_dir, "e3_imdb")
    for fname in ["sweep_results.json", "results.json"]:
        e3 = load_json(os.path.join(e3_out, fname))
        if e3:
            print(f"  Loaded E3 from {fname}")
            break
    else:
        print("  [E3 results not yet available]")

    # E4
    print(f"\n  E4: Explicit JSON Upper Bound at {SWEET_SPOT_PCT*100:.0f}% sparsity")
    e4_out = os.path.join(results_dir, "e4_explicit_prompt")
    for fname in ["sweep_results.json", "results.json"]:
        e4 = load_json(os.path.join(e4_out, fname))
        if e4:
            print(f"  Loaded E4 from {fname}")
            break
    else:
        print("  [E4 results not yet available]")

    # E5
    e5 = load_json(os.path.join(results_dir, "e5_qualitative", "qualitative_examples.json"))
    if e5:
        interesting = [e for e in e5 if e["interesting"]]
        print(f"\n  E5: Qualitative — {len(interesting)}/{len(e5)} samples shifted from prose → JSON")
    else:
        print(f"\n  [E5 results not yet available]")

    print(f"\n{'-'*70}")
    print(f"  All results in: {results_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run all paper experiments")
    parser.add_argument("--only", nargs="*", choices=["e1", "e2", "e3", "e4", "e5"],
                        help="Run only specified experiments (default: all)")
    parser.add_argument("--results_dir", type=str, default=RESULTS_DIR)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    run_all = args.only is None
    to_run = set(args.only) if args.only else {"e1", "e2", "e3", "e4", "e5"}

    t_total = time.time()
    statuses = {}

    if "e1" in to_run:
        statuses["E1"] = e1_main_sweep(args.results_dir)

    if "e2" in to_run:
        statuses["E2"] = e2_ablation_wanda(args.results_dir)

    if "e3" in to_run:
        statuses["E3"] = e3_imdb(args.results_dir)

    if "e4" in to_run:
        statuses["E4"] = e4_explicit_prompt(args.results_dir)

    if "e5" in to_run:
        statuses["E5"] = e5_qualitative(args.results_dir)

    print_summary(args.results_dir)

    print(f"\n  Total time: {(time.time()-t_total)/60:.1f} min")
    print(f"  Experiment status:")
    for k, v in statuses.items():
        print(f"    {k}: {'✓' if v else '✗ FAILED'}")


if __name__ == "__main__":
    main()
