from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "vicgalle/gpt2-open-instruct-v1"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
