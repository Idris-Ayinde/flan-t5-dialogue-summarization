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


print("--------------------------------------- Prompt Engineering: one-Shot: using instruction with examples ---------------------------------------")

def make_prompt(example_indices_full, example_index_to_summarize):
    '''
    make_prompt doesn't call the model.
    It only builds one long string: some solved examples, then one unsolved dialogue at the end.
    You then pass that string to the model exactly as you did with zero-shot.

    args:
        example_indices_full: list of indices of the examples to be used for one-shot learning. -> the dialogues to use as solved examples
        example_index_to_summarize: index of the dialogue to be summarized. -> the dialogue you want summarized
    '''
    
    prompt = ''

    for index in example_indices_full:
        dialogue = dataset['test'][index]['dialogue']
        summary = dataset['test'][index]['summary']
        
        # The stop sequence '{summary}\n\n\n' is important for FLAN-T5. Other models may have their own preferred stop sequence.
        prompt += f"""Dialogue: {dialogue} What was going on? {summary} """
    
    dialogue = dataset['test'][example_index_to_summarize]['dialogue']
    
    prompt += f"""Dialogue: {dialogue} What was going on? """
        
    return prompt

# Construct the prompt to perform one shot inference:
example_indices_full = [40]
example_index_to_summarize = 200

one_shot_prompt = make_prompt(example_indices_full, example_index_to_summarize)

print(one_shot_prompt)

# Now pass this prompt to perform the one shot inference:
summary = dataset['test'][example_index_to_summarize]['summary']

inputs = tokenizer(one_shot_prompt, return_tensors='pt')
output = tokenizer.decode(
    model.generate(
        inputs["input_ids"],
        max_new_tokens=50,
    )[0], 
    skip_special_tokens=True
)

print(dash_line)
print(f'BASELINE HUMAN SUMMARY:\n{summary}\n')
print(dash_line)
print(f'MODEL GENERATION - ONE SHOT:\n{output}')
