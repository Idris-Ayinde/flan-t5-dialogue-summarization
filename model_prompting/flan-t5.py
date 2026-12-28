from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging

logging.disable_progress_bar()

MODEL_NAME = "google/flan-t5-base"

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def generate(prompt):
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


question = "What is the capital of the United States?"

# Both prompts are zero-shot: an instruction and a question, but no solved examples
prompts = {
    "without reasoning": f"Please answer the following question correctly: {question}",
    "with reasoning": f"Please answer the following question correctly with reasoning: {question}",
}

for label, prompt in prompts.items():
    print(f"Generated output {label}: {generate(prompt)}")
