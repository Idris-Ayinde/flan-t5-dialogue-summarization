import warnings
warnings.filterwarnings("ignore")

from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM 
from transformers import AutoTokenizer
from transformers import GenerationConfig

from transformers.utils import logging

logging.disable_progress_bar()


huggingface_dataset_name = "knkarthick/dialogsum"

dataset = load_dataset(huggingface_dataset_name)



example_indices = [40, 200]

dash_line = '-'.join('' for x in range(100))

model_name='google/flan-t5-base'

model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Load the PRE-TRAINED FLAN-T5 tokenizer
# The tokenizer comes from the same model
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

# sample of a dialogue
# print(dataset['test'][40]['dialogue'])

# Prompt engineering is an act of a human changing the prompt (input) to improve the response for a given task.

print("--------------------------------------- Prompt Engineering: Zero-Shot ---------------------------------------")


for i, index in enumerate(example_indices):
    dialogue = dataset['test'][index]['dialogue'] # Input dialogue from the dataset
    summary = dataset['test'][index]['summary'] # Baseline human summary from the dataset: Y

    prompt = f"""Summarize this dialogue. {dialogue} Summary: """ # This is a zero-shot learning prompt: the model is expected to generate a summary without any examples just by reading the instruction prompt.

    # Input constructed prompt instead of the dialogue.
    # The model is expected to generate a summary without any examples just by reading the instruction prompt.
    inputs = tokenizer(prompt, return_tensors='pt')
    output = tokenizer.decode(
        model.generate(
            inputs["input_ids"], 
            max_new_tokens=100,
        )[0], 
        skip_special_tokens=True
    )
    
    print(dash_line)
    print('Example ', i + 1)
    print(dash_line)
    print(f'INPUT PROMPT:\n{prompt}')
    print(dash_line)
    print(f'BASELINE HUMAN SUMMARY:\n{summary}')
    print(dash_line)    
    print(f'MODEL GENERATION - ZERO SHOT:\n{output}\n') # Y(Hat)