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

for i, index in enumerate(example_indices): # Convert a tuple into an enumerate object: (i, index) pairs
    print(dash_line)
    print('Example ', i + 1)
    print(dash_line)
    print('INPUT DIALOGUE:')
    print(dataset['test'][index]['dialogue'])
    print(dash_line)
    print('BASELINE HUMAN SUMMARY:')
    print(dataset['test'][index]['summary'])
    print(dash_line)
    print()


# Load the pre-trained FLAN-T5 model and tokenizer from Hugging Face.
model_name='google/flan-t5-base'

# Load the PRE-TRAINED FLAN-T5 model: the pre-training has already been done by Google and the model is available on Hugging Face. So the weights are already trained but can be fine-tuned for specific tasks.
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Load the PRE-TRAINED FLAN-T5 tokenizer
# The tokenizer comes from the same model
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)


sentence = "Il fait froid"

sentence_encoded = tokenizer(sentence, return_tensors='pt') # tokenizing the sentence

sentence_decoded = tokenizer.decode(
        sentence_encoded["input_ids"][0], 
        skip_special_tokens=True
    )

print('ENCODED SENTENCE:')
print(sentence_encoded["input_ids"][0])
print('\nDECODED SENTENCE:')
print(sentence_decoded)



print ("--- Generating summaries for the dialogues in the dataset ---")

# Prompt engineering is an act of a human changing the prompt (input) to improve the response for a given task.

print("--------------------------------------- Without Prompt Engineering: NO PROMPT ---------------------------------------")
# There is no prompt engineering here, we are just passing the dialogue as input to the model and generating the summary.

for i, index in enumerate(example_indices):
    dialogue = dataset['test'][index]['dialogue'] # Input dialogue from the dataset
    summary = dataset['test'][index]['summary'] # Baseline human summary from the dataset: Y
    
    inputs = tokenizer(dialogue, return_tensors='pt') # Input dialogue is tokenized and converted into a tensor for the model to process. Usually, you would want to add a prompt to the input dialogue to instruct the model to perform a specific task, but here we are just passing the dialogue as input without any prompt engineering.
    output = tokenizer.decode(
        model.generate(
            inputs["input_ids"], 
            max_new_tokens=50,
        )[0], 
        skip_special_tokens=True
    )
    
    print(dash_line)
    print('Example ', i + 1)
    print(dash_line)
    print(f'INPUT PROMPT:\n{dialogue}')
    print(dash_line)
    print(f'BASELINE HUMAN SUMMARY:\n{summary}')
    print(dash_line)
    print(f'MODEL GENERATION - WITHOUT PROMPT ENGINEERING:\n{output}\n') # Y(Hat)


'''
Sample results from the above code:
---------------------------------------------------------------------------------------------------
Example  1
---------------------------------------------------------------------------------------------------
INPUT PROMPT:
#Person1#: What time is it, Tom?
#Person2#: Just a minute. It's ten to nine by my watch.
#Person1#: Is it? I had no idea it was so late. I must be off now.
#Person2#: What's the hurry?
#Person1#: I must catch the nine-thirty train.
#Person2#: You've plenty of time yet. The railway station is very close. It won't take more than twenty minutes to get there.
---------------------------------------------------------------------------------------------------
BASELINE HUMAN SUMMARY:
#Person1# is in a hurry to catch a train. Tom tells #Person1# there is plenty of time.
---------------------------------------------------------------------------------------------------
MODEL GENERATION - WITHOUT PROMPT ENGINEERING:
Person1: It's ten to nine.

------------ You can see that the guesses of the model make some sense, but it doesn't seem to be sure what task it is supposed to accomplish. Seems it just makes up the next sentence in the dialogue. Prompt engineering can help here ------------.
'''

'''
In order to improve the model's performance, we can use prompt engineering.

In order to instruct the model to perform a task i.e: summarize a dialogue:
- Take the dialogue and convert it into an instruction prompt: this is called zero-shot learning -> The model is expected to perform the task without any examples just by reading the instruction prompt.
'''
