"""
GSM8K Competition Agent

Implement `answer(questions)`: it receives a list of question strings (a
batch from Env, up to 10 at a time) and must return a list of floats of
the same length — one numeric answer per question. Return `float('nan')`
(or any non-matching number) if your pipeline fails to produce one;
Env counts those as format_errors.

Optimized for Reasoning and Accuracy: This agent uses the
model (Qwen2.5-1.5B) and an improved prompt that 
forces the model to show its work clearly. 
It generates multiple reasoning paths per question and uses a
majority vote to select the final answer, 
which helps to improve accuracy on GSM8K.

"""

import re
import math
from collections import Counter
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import warnings
warnings.filterwarnings("ignore")

_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)*")

def _parse_final_number(text):
    # Aggressive parsing for the #### pattern
    if "####" in text:
        tail = text.rsplit("####", 1)[-1].strip()
        matches = _NUMBER_RE.findall(tail)
        if matches:
            try: return float(matches[-1].replace(",", "").rstrip("."))
            except ValueError: pass
    # Fallback to any number
    matches = _NUMBER_RE.findall(text)
    if matches:
        try: return float(matches[-1].replace(",", "").rstrip("."))
        except ValueError: pass
    return float("nan")

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# Prompt: Forcing the model to show its work clearly
# This reduces math hallucinations by forcing intermediate verification
FEW_SHOT_EXAMPLE = """Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
Answer:
Given:
- Natalia sold 48 clips in April.
- Natalia sold 48 / 2 = 24 clips in May.
Calculation:
- Total = 48 + 24
- Total = 72
#### 72

Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?
Answer:
Given:
- Hourly rate = $12
- Time worked = 50 minutes
Calculation:
- Convert hourly rate to per minute: 12 / 60 = $0.20 per minute
- Total earned = 50 * 0.20
- Total = 10
#### 10

"""

USER_TEMPLATE = FEW_SHOT_EXAMPLE + "Question: {q}\nAnswer:"
SYSTEM_PROMPT = "You are a math expert. For every question, show your reasoning clearly. Break down variables, perform calculations step-by-step, verify your final addition, and then output '#### ' followed by the final number."

class Agent:
    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model
        self.model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.bfloat16, 
            device_map="auto",
        )
        self.model.eval()

    def answer(self, questions: list[str]) -> tuple[list[float], list[str]]:
        N_PATHS = 4  # Number of reasoning paths to generate per question
        
        prompts = []
        for q in questions:
            for _ in range(N_PATHS):
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(q=q)}
                ]
                prompts.append(self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.model.device)
        
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=250,      
                do_sample=True,
                temperature=0.4,         
                top_p=0.95,              
                repetition_penalty=1.1,  # Prevent loops
                pad_token_id=self.tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        all_results = []
        for i in range(output_ids.shape[0]):
            output = self.tokenizer.decode(output_ids[i, prompt_len:], skip_special_tokens=True)
            val = _parse_final_number(output)
            all_results.append((val, output))
            
        solutions, traces = [], []
        
        # Majority Vote
        for i in range(len(questions)):
            group = all_results[i*N_PATHS : (i+1)*N_PATHS]
            valid = [r for r in group if not math.isnan(r[0])]
            
            if valid:
                counts = Counter([r[0] for r in valid])
                best_count = counts.most_common(1)[0][1]
                
                # Logic: Take most frequent, fallback to median
                if best_count == 1:
                    sorted_vals = sorted([r[0] for r in valid])
                    winner = sorted_vals[len(sorted_vals) // 2]
                else:
                    winner = counts.most_common(1)[0][0]
                    
                solutions.append(winner)
                traces.append(next((r[1] for r in group if r[0] == winner), group[0][1]))
            else:
                solutions.append(0.0)
                traces.append(group[0][1] if group else "")
                
        return solutions, traces