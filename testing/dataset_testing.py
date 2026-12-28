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

example_indices = [40, 200] # dataset example

# print(dataset)

'''
dataset['test']                     # the whole test Dataset
dataset['test'][40]                 # one row, as a dict of the 4 columns
dataset['test'][40]['dialogue']     # one value, a string
dataset['test'][40]['summary']     # one value, a string
dataset['test']['dialogue']         # the whole column, all 1,500 dialogues
dataset['test'][0:3]                # 3 rows, as a dict of lists (not a list of dicts)
'''

dash_line = '-'.join('' for x in range(100))

print(dataset['test'][40]['dialogue'])
print(dash_line)
print(dataset['test'][40]['summary'])

# for i, index in enumerate(example_indices): # Convert a tuple into an enumerate object: (i, index) pairs
#     '''
#     Iteration	i	index
#     1st	        0	40
#     2nd	        1	200
#     '''
#     print(dash_line)
#     print('Example ', i + 1)
#     print(dash_line)
#     print('INPUT DIALOGUE:')
#     print(dataset['test'][index]['dialogue'])
#     print(dash_line)
#     print('BASELINE HUMAN SUMMARY:')
#     print(dataset['test'][index]['summary'])
#     print(dash_line)
#     print()
