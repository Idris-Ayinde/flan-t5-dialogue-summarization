import warnings
warnings.filterwarnings("ignore")

from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM 
from transformers import AutoTokenizer
from transformers import GenerationConfig

from transformers.utils import logging

logging.disable_progress_bar()

# The line above only hides transformers' progress bars (model and tokenizer downloads).
# If load_dataset still shows progress bars, uncomment these two lines:
# import datasets
# datasets.disable_progress_bars()

'''
Generate a summary of a dialogue with the pre-trained Large Language Model (LLM) FLAN-T5 from Hugging Face.

Dataset used: DialogSum (https://huggingface.co/datasets/knkarthick/dialogsum)
'''

huggingface_dataset_name = "knkarthick/dialogsum"

dataset = load_dataset(huggingface_dataset_name)


# Couple of examples to show the input dialogue and the baseline human summary from the dataset.

example_indices = [40, 200] # range of the loop below

dash_line = '-'.join('' for x in range(100))

# Load the pre-trained FLAN-T5 model and tokenizer from Hugging Face.
model_name='google/flan-t5-base'

# Load the PRE-TRAINED FLAN-T5 model: the pre-training has already been done by Google and the model is available on Hugging Face. So the weights are already trained but can be fine-tuned for specific tasks.
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Load the PRE-TRAINED FLAN-T5 tokenizer
# The tokenizer comes from the same model
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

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