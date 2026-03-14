import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import argparse
import os

def apply_pruning_to_model(model):
    print("Applying differentiable pruning masks to Linear layers...")
    model.requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)
        model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "lm_head" not in name:
            mask_scores = nn.Parameter(torch.ones_like(module.weight, dtype=module.weight.dtype))
            module.register_parameter("mask_scores", mask_scores)
            def new_forward(self, x):
                mask = torch.clamp(self.mask_scores.to(self.weight.dtype), min=0.0, max=1.0)
                masked_weight = self.weight * mask
                return nn.functional.linear(x, masked_weight, self.bias)
            import types
            module.forward = types.MethodType(new_forward, module)
    for name, param in model.named_parameters():
        if "mask_scores" in name:
            param.requires_grad = True
    return model

class PruneTrainer(Trainer):
    """Task-loss-driven pruning. No L1. Task gradient is the SOLE signal."""
    def __init__(self, *args, **kwargs):
        self.target_sparsity = kwargs.pop("target_sparsity", 0.3)
        self.sparsity_warmup_steps = kwargs.pop("sparsity_warmup_steps", 40)
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if num_items_in_batch is not None:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch=num_items_in_batch)
        return super().compute_loss(model, inputs, return_outputs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        step = self.state.global_step
        if step < self.sparsity_warmup_steps:
            current_sparsity = self.target_sparsity * (step / self.sparsity_warmup_steps) ** 3
        else:
            current_sparsity = self.target_sparsity
        if current_sparsity > 0.001:
            with torch.no_grad():
                all_scores = []
                for n, p in model.named_parameters():
                    if "mask_scores" in n:
                        all_scores.append(p.view(-1))
                all_scores = torch.cat(all_scores)
                k = int(current_sparsity * all_scores.numel())
                if k > 0 and k < all_scores.numel():
                    threshold = torch.kthvalue(all_scores, k).values.item()
                    for n, p in model.named_parameters():
                        if "mask_scores" in n:
                            p.data[p.data <= threshold] = 0.0
        if step % 10 == 0:
            with torch.no_grad():
                total, pruned = 0, 0
                for n, p in model.named_parameters():
                    if "mask_scores" in n:
                        total += p.numel()
                        pruned += (p.data <= 0).sum().item()
            task_loss_val = loss.item() if hasattr(loss, 'item') else loss
            print(f"[Step {step}] Task Loss: {task_loss_val:.4f} | "
                  f"Sparsity Target: {current_sparsity*100:.1f}% | "
                  f"Actual Pruned: {pruned}/{total} ({pruned/max(total,1)*100:.2f}%)")
        return loss

SYSTEM_PROMPT = (
    "You are a highly capable AI assistant that can use tools. "
    "You are provided with a list of tools below."
)

def build_tool_prompt(tools, query):
    return f"System: {SYSTEM_PROMPT}\n\nTools:\n{tools}\n\nUser: {query}\n\nAssistant:\n"

def main():
    parser = argparse.ArgumentParser(description="Pruning-as-FT Tool Calling Experiment")
    parser.add_argument("--model_name", type=str, default="google/gemma-3-4b-it")
    parser.add_argument("--mode", type=str, choices=["full", "lora", "prune"], required=True)
    parser.add_argument("--output_dir", type=str, default="./results_tool_calling")
    parser.add_argument("--target_sparsity", type=float, default=0.3)
    parser.add_argument("--sparsity_warmup_steps", type=int, default=40)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16, device_map="auto")
    model.gradient_checkpointing_enable()

    if args.mode == "full":
        print("--- Mode: Full Fine-tuning ---")
        for param in model.parameters():
            param.requires_grad = True
    elif args.mode == "lora":
        print("--- Mode: LoRA Fine-tuning ---")
        peft_config = LoraConfig(
            task_type="CAUSAL_LM", r=16, lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
    elif args.mode == "prune":
        print("--- Mode: Pruning-as-Fine-Tuning ---")
        model = apply_pruning_to_model(model)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable params: {trainable_params} || All params: {all_params} || Trainable %: {100 * trainable_params / all_params:.4f}")

    print("Preparing dataset (Salesforce/xlam-function-calling-60k)...")
    dataset = load_dataset("Salesforce/xlam-function-calling-60k")

    def preprocess_function(examples):
        inputs = []
        targets = []
        for tools, query, answers in zip(examples["tools"], examples["query"], examples["answers"]):
            prompt = build_tool_prompt(tools, query)
            inputs.append(prompt)
            targets.append(answers)
        model_inputs = tokenizer(inputs, max_length=1024, truncation=True)
        labels = tokenizer(targets, max_length=256, truncation=True)
        formatted_input_ids = []
        formatted_labels = []
        formatted_attention_mask = []
        formatted_token_type_ids = []
        for i in range(len(inputs)):
            input_ids = model_inputs["input_ids"][i]
            target_ids = labels["input_ids"][i][1:]
            full_ids = input_ids + target_ids + [tokenizer.eos_token_id]
            label_ids = [-100] * len(input_ids) + target_ids + [tokenizer.eos_token_id]
            formatted_input_ids.append(full_ids)
            formatted_labels.append(label_ids)
            formatted_attention_mask.append([1] * len(full_ids))
            formatted_token_type_ids.append([0] * len(full_ids))
        return {
            "input_ids": formatted_input_ids,
            "labels": formatted_labels,
            "attention_mask": formatted_attention_mask,
            "token_type_ids": formatted_token_type_ids
        }

    train_dataset = dataset["train"].shuffle(seed=42).select(range(2000))
    train_test_split = train_dataset.train_test_split(test_size=0.1)
    train_dataset = train_test_split["train"]
    eval_dataset = train_test_split["test"]
    train_dataset = train_dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)
    eval_dataset = eval_dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)

    training_args = TrainingArguments(
        output_dir=f"{args.output_dir}/{args.mode}",
        per_device_train_batch_size=2 if args.mode == "prune" else 4,
        gradient_accumulation_steps=16 if args.mode == "prune" else 8,
        learning_rate=1e-2 if args.mode == "prune" else (2e-4 if args.mode == "lora" else 2e-5),
        num_train_epochs=1,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if args.mode == "prune" else "adamw_torch",
        report_to="none",
        remove_unused_columns=False
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    if args.mode == "prune":
        trainer = PruneTrainer(
            model=model, args=training_args,
            train_dataset=train_dataset, eval_dataset=eval_dataset,
            data_collator=data_collator,
            target_sparsity=args.target_sparsity,
            sparsity_warmup_steps=args.sparsity_warmup_steps
        )
    else:
        trainer = Trainer(
            model=model, args=training_args,
            train_dataset=train_dataset, eval_dataset=eval_dataset,
            data_collator=data_collator
        )

    print("Starting training...")
    trainer.train()

    print(f"Saving model to {args.output_dir}/{args.mode}...")
    trainer.save_model(f"{args.output_dir}/{args.mode}")
    tokenizer.save_pretrained(f"{args.output_dir}/{args.mode}")

    if args.mode == "prune":
        print("\n--- Final Statistics for Pruning-as-FT ---")
        total_params, pruned_params = 0, 0
        threshold = 0.1
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "mask_scores" in name:
                    mask = torch.clamp(param, min=0.0, max=1.0)
                    total_params += mask.numel()
                    pruned_params += (mask < threshold).sum().item()
        print(f"Total masked parameters: {total_params}")
        print(f"Params pruned (Mask < {threshold}): {pruned_params}")
        print(f"Sparsity: {pruned_params/total_params * 100:.2f}% removed.")

if __name__ == "__main__":
    main()
