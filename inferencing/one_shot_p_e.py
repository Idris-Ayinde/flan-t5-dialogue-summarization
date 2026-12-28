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

dash_line = '-'.join('' for x in range(100))


model = AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-base')
tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-base', use_fast=True)


print("--------------------------------------- Prompt Engineering: one-Shot: using instruction with examples ---------------------------------------")

def make_prompt(example_indices_full, example_index_to_summarize):
    '''
    Inputs:
    example_indices_full: which dialogues to show as solved examples, for instance [40] or [40, 80, 120].
    example_index_to_summarize: the dialogue you want the model to summarize, for instance 200.
    '''
    
    prompt = ''

    for index in example_indices_full:
        dialogue = dataset['test'][index]['dialogue'] # the conversation in row `index`
        summary = dataset['test'][index]['summary'] # the summary written for that conversation
        
        # Add a solved example. The blank lines after the summary ('\n\n\n') mark where
        # one example ends and the next begins. Other models may prefer a different separator.
        prompt += f"""Dialogue: {dialogue}\nWhat was going on?\n{summary}\n\n\n"""

    dialogue = dataset['test'][example_index_to_summarize]['dialogue']

    # End on the question with no summary, so the model writes the answer.
    prompt += f"""Dialogue: {dialogue}\nWhat was going on?\n"""
        
    return prompt

# Construct the prompt to perform one shot inference:
example_indices_full = [40]
example_index_to_summarize = 200

one_shot_prompt = make_prompt(example_indices_full, example_index_to_summarize)

print(one_shot_prompt)

# Now pass this prompt to perform the one shot inference:
summary = dataset['test'][example_index_to_summarize]['summary']

# Turn the prompt text into token IDs, returned as PyTorch tensors ('pt').
inputs = tokenizer(one_shot_prompt, return_tensors='pt')
# generate() returns token IDs; [0] takes the first (only) sequence and decode() turns it back into text.
output = tokenizer.decode(
    model.generate(
        inputs["input_ids"],
        max_new_tokens=50, # cap on the length of the generated summary
    )[0], 
    skip_special_tokens=True
)

print(dash_line)
print(f'BASELINE HUMAN SUMMARY:\n{summary}\n')
print(dash_line)
print(f'MODEL GENERATION - ONE SHOT:\n{output}')
