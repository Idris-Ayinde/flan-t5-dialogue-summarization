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


# Load the PRE-TRAINED FLAN-T5 model: the pre-training has already been done by Google and the model is available on Hugging Face. So the weights are already trained but can be fine-tuned for specific tasks.
model = AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-base')

# Get the tokenizer from the model using the AutoTokenizer class from Transformers
tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-base', use_fast=True)


sentence = "Hello world"

sentence_encoded = tokenizer(sentence, return_tensors='pt')

sentence_decoded = tokenizer.decode(sentence_encoded["input_ids"][0], skip_special_tokens=True) # Drop special tokens such as </s> (end of sequence)

print('ENCODED SENTENCE:')
print(sentence_encoded["input_ids"][0])
print()
print('DECODED SENTENCE:')
print(sentence_decoded)
