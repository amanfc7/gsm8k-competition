# run_merge.py
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "./qwen_gsm8k_lora" # Path to your local folder
OUTPUT_PATH = "./merged_model"

# 1. Load Base
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, 
    torch_dtype=torch.float16,
    device_map="cpu"
)

# 2. Load Adapter and Merge
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model = model.merge_and_unload() # This flattens the weights into the base model

# 3. Save the result
model.save_pretrained(OUTPUT_PATH)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.save_pretrained(OUTPUT_PATH)

print(f"Model merged and saved to {OUTPUT_PATH}")