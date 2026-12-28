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


huggingface_dataset_name = "knkarthick/dialogsum"

dataset = load_dataset(huggingface_dataset_name)


example_indices = [40, 200]

dash_line = '-'.join('' for x in range(100))

model_name='google/flan-t5-base'
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)



def make_prompt(example_indices_full, example_index_to_summarize):
    '''
    Inputs:
example_indices_full: which dialogues to show as solved examples, for instance [40] or [40, 80, 120].
example_index_to_summarize: the dialogue you want the model to summarize, for instance 200.
    '''
    prompt = ''

    for index in example_indices_full: # dialogue + labelled summary
        dialogue = dataset['test'][index]['dialogue']
        summary = dataset['test'][index]['summary']
        
        # Add a solved example. The blank lines after the summary ('\n\n\n') mark where
        # one example ends and the next begins. Other models may prefer a different separator.
        prompt += f"""Dialogue: {dialogue}\nWhat was going on?\n{summary}\n\n\n"""

    dialogue = dataset['test'][example_index_to_summarize]['dialogue'] # dialogue without labelled summary

    # End on the question with no summary, so the model writes the answer.
    prompt += f"""Dialogue: {dialogue}\nWhat was going on?\n"""
        
    return prompt

print("--------------------------------------- Prompt Engineering: few-Shot: using instruction with examples ---------------------------------------")
# Observe the model's output when you provide it with more examples of the task to perform. The model is expected to generate a better summary with more examples. But in this case, the model's output is not better than the one-shot inference. 
# This is because the model has already seen a lot of examples during its pre-training and fine-tuning, so it may not need many examples to perform well on this task.
example_indices_full = [40, 80, 120]
example_index_to_summarize = 200

few_shot_prompt = make_prompt(example_indices_full, example_index_to_summarize)

print(few_shot_prompt)

# The human-written summary, kept out of the prompt and used only for comparison.
summary = dataset['test'][example_index_to_summarize]['summary']

# Turn the prompt text into token IDs, returned as PyTorch tensors ('pt').
inputs = tokenizer(few_shot_prompt, return_tensors='pt')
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
print(f'MODEL GENERATION - FEW SHOT:\n{output}')


print("--------------------------------------- Prompt Engineering: few-Shot: using instruction with examples and Generative Configuration Parameters ---------------------------------------")
'''
Generative Configuration Parameters for inference:
Putting the parameter do_sample = True, you activate various decoding strategies which influence the next token from the probability distribution over the entire vocabulary. You can then adjust the outputs changing temperature and other parameters (such as top_k and top_p).
Choosing max_new_tokens=10 will make the output text too short, so the dialogue summary will be cut.
Putting do_sample = True and changing the temperature value you get more flexibility in the output.
'''
# generation_config = GenerationConfig(max_new_tokens=50)
# generation_config = GenerationConfig(max_new_tokens=10)
# generation_config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=0.1)
# generation_config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=0.5)
# A high temperature (3.0) makes sampling much more random, so the output changes from run to run.
generation_config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=3.0)

inputs = tokenizer(few_shot_prompt, return_tensors='pt')
output = tokenizer.decode(
    model.generate(
        inputs["input_ids"],
        generation_config=generation_config, # pass the generation_config to the model.generate() method
    )[0], 
    skip_special_tokens=True
)

print(dash_line)
print(f'MODEL GENERATION - FEW SHOT WITH GENERATION CONFIG:\n{output}')
print(dash_line)
print(f'BASELINE HUMAN SUMMARY:\n{summary}\n')