import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
import json

def apply_pruning_to_model(model):
    """
    Wraps linear layers with a differentiable pruning mask.
    This exactly matches the architecture created during training so we can load the state dict.
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "lm_head" not in name:
            mask_scores = nn.Parameter(torch.ones_like(module.weight, dtype=module.weight.dtype))
            module.register_parameter("mask_scores", mask_scores)
            
            def new_forward(self, x):
                # For inference, strictly enforce the binary 0/1 mask
                hard_mask = (self.mask_scores >= 0.1).to(self.weight.dtype)
                masked_weight = self.weight * hard_mask
                return nn.functional.linear(x, masked_weight, self.bias)
            
            import types
            module.forward = types.MethodType(new_forward, module)

    return model

def load_and_generate(base_m, mode, checkpoint_dir, test_samples):
    print(f"\n==================== Testing: {mode.upper()} ====================")
    tokenizer = AutoTokenizer.from_pretrained(base_m)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    print(f"Loading base architecture '{base_m}'...")
    
    if mode == "base":
        model = AutoModelForCausalLM.from_pretrained(base_m, torch_dtype=torch.bfloat16, device_map="auto")

    elif mode in ("full", "wanda"):
        # Both Full FT and Wanda-pruned models are saved as standard checkpoints
        model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, torch_dtype=torch.bfloat16, device_map="auto")
        
    elif mode == "lora":
        base_model = AutoModelForCausalLM.from_pretrained(base_m, torch_dtype=torch.bfloat16, device_map="auto")
        print(f"Loading LoRA weights from {checkpoint_dir}...")
        model = PeftModel.from_pretrained(base_model, checkpoint_dir)
        
    elif mode == "prune":
        import os
        model = AutoModelForCausalLM.from_pretrained(base_m, torch_dtype=torch.bfloat16, device_map="auto")
        print(f"Re-applying Pruning Architecture...")
        model = apply_pruning_to_model(model)
        
        print(f"Loading Prune weights from {checkpoint_dir}...")
        safetensor_file = os.path.join(checkpoint_dir, "model.safetensors")
        bin_file = os.path.join(checkpoint_dir, "pytorch_model.bin")
        
        if os.path.exists(safetensor_file):
            from safetensors.torch import load_file
            state_dict = load_file(safetensor_file)
            model.load_state_dict(state_dict, strict=False)
        elif os.path.exists(bin_file):
            state_dict = torch.load(bin_file, map_location="cpu")
            model.load_state_dict(state_dict, strict=False)
        else:
            raise FileNotFoundError(f"Could not find model weights in {checkpoint_dir}")

    model.eval()

    valid_json_count = 0

    for i, sample in enumerate(test_samples):
        tools = sample["tools"]
        query = sample["query"]
        
        # Exact prompt format used during training
        prompt = f"<|system|>\nYou are a highly capable AI assistant that can use tools. You are provided with a list of tools below.\n\nTools:\n{tools}\n\n<|user|>\n{query}\n\n<|assistant|>\n"
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        if "token_type_ids" not in inputs.keys():
            inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])

        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=200, 
                temperature=0.01, # Greedy search
                pad_token_id=tokenizer.eos_token_id
            )
            
        input_length = inputs["input_ids"].shape[1]
        response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True).strip()
        
        print(f"\n--- [Prompt {i+1}] Query: '{query}' ---")
        print(f"Target: {sample['answers']}")
        print(f"Generated: {response}")
        
        # Validate if the model learned the strict JSON formatting
        try:
            parsed_json = json.loads(response)
            if isinstance(parsed_json, list):
                print("JSON Validation: ✅ Passed")
                valid_json_count += 1
            else:
                print("JSON Validation: ❌ Failed (Not a list)")
        except json.JSONDecodeError:
            print("JSON Validation: ❌ Failed (Invalid JSON syntax)")
            
    print(f"\n>>> Model '{mode}' parsed {valid_json_count}/{len(test_samples)} valid tool calls.")

def main():
    parser = argparse.ArgumentParser(description="Test Tool Calling Models")
    parser.add_argument("--model_name", type=str, default="google/gemma-3-4b-it")
    parser.add_argument("--results_dir", type=str, default="./results_tool_calling")
    parser.add_argument("--wanda_dir", type=str, default="./results/prune_wanda",
                        help="Path to the Wanda-pruned model checkpoint")
    args = parser.parse_args()

    # We mock out a few realistic tool calling structures
    test_samples = [
        {
            "tools": json.dumps([{
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "location": {"type": "string", "description": "The city and state, e.g. San Francisco, CA"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                }
            }]),
            "query": "What's the weather like in Boston right now?",
            "answers": '[{"name": "get_current_weather", "arguments": {"location": "Boston", "unit": "fahrenheit"}}]'
        },
        {
            "tools": json.dumps([{
                "name": "calculate_mortgage",
                "description": "Calculate monthly mortgage payment",
                "parameters": {
                    "principal": {"type": "number", "description": "Loan amount"},
                    "interest_rate": {"type": "number", "description": "Annual interest rate as a decimal"},
                    "years": {"type": "integer", "description": "Loan term in years"}
                }
            }]),
            "query": "I need to take out a $400,000 loan for a 30 year mortgage at 5.5% interest. What will my payment be?",
            "answers": '[{"name": "calculate_mortgage", "arguments": {"principal": 400000, "interest_rate": 0.055, "years": 30}}]'
        }
    ]

    # Map each mode to its checkpoint directory
    mode_dirs = {
        "base":  args.model_name,               # No checkpoint needed, loads from hub
        "full":  f"{args.results_dir}/full",
        "lora":  f"{args.results_dir}/lora",
        "prune": f"{args.results_dir}/prune",
        "wanda": args.wanda_dir,
    }

    for mode, checkpoint_dir in mode_dirs.items():
        try:
            load_and_generate(args.model_name, mode, checkpoint_dir, test_samples)
        except Exception as e:
            print(f"Skipping {mode} because: {e}")

if __name__ == "__main__":
    main()
