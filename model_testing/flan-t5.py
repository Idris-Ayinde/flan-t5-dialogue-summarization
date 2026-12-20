from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging

logging.disable_progress_bar()

MODEL_NAME = "google/flan-t5-base"

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def generate_v1(prompt):
    """Run the model on a prompt and return the decoded text."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,  # upper limit on output length (the default is about 20)
        min_new_tokens=60,  # stop the model from ending too early
        no_repeat_ngram_size=3,  # avoid repeating the same phrases
        num_beams=4,  # compare several candidate outputs and keep the best
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# Zero-shot: an instruction and a question, but no solved examples
prompt = "Please answer the following question correctly: What is the capital of the United States?"
print(f"Generated output without reasoning: {generate_v1(prompt)}")

def generate_v2(prompt):
    """Run the model on a prompt and return the decoded text."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,  # upper limit on output length (the default is about 20)
        min_new_tokens=60,  # stop the model from ending too early
        no_repeat_ngram_size=3,  # avoid repeating the same phrases
        num_beams=4,  # compare several candidate outputs and keep the best
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# Zero-shot: an instruction and a question, but no solved examples
prompt = "Please answer the following question correctly with reasoning: What is the capital of the United States?"
print(f"Generated output with reasoning: {generate_v2(prompt)}")
