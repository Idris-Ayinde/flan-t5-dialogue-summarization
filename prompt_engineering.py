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

print("--------------------------------------- Prompt Engineering: Zero-Shot ---------------------------------------")


for i, index in enumerate(example_indices):
    dialogue = dataset['test'][index]['dialogue'] # Input dialogue from the dataset
    summary = dataset['test'][index]['summary'] # Baseline human summary from the dataset: Y

    prompt = f"""Summarize the following conversation. {dialogue} Summary: """ # This is a zero-shot learning prompt: the model is expected to generate a summary without any examples just by reading the instruction prompt.

    # Input constructed prompt instead of the dialogue.
    # The model is expected to generate a summary without any examples just by reading the instruction prompt.
    inputs = tokenizer(prompt, return_tensors='pt')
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
    print(f'INPUT PROMPT:\n{prompt}')
    print(dash_line)
    print(f'BASELINE HUMAN SUMMARY:\n{summary}')
    print(dash_line)    
    print(f'MODEL GENERATION - ZERO SHOT:\n{output}\n') # Y(Hat)


print("--------------------------------------- Prompt Engineering: Zero-Shot: using a different instruction ---------------------------------------")
# Still zero-shot learning, but using a different instruction to see if the model can generate a better summary. No examples are provided to the model, just a different instruction prompt.

for i, index in enumerate(example_indices):
    dialogue = dataset['test'][index]['dialogue']
    summary = dataset['test'][index]['summary']
        
    prompt = f"""Summarize the following conversation in French: {dialogue} """

    inputs = tokenizer(prompt, return_tensors='pt')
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
    print(f'INPUT PROMPT:\n{prompt}')
    print(dash_line)
    print(f'BASELINE HUMAN SUMMARY:\n{summary}\n')
    print(dash_line)
    print(f'MODEL GENERATION - ZERO SHOT:\n{output}\n')



'''
One-shot and few-shot learning are techniques where the model is provided with one or a few examples of the task to be performed, along with the instruction prompt. This helps the model understand the task better and generate more accurate outputs.
'''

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



# More few-shot inference examples

print("--------------------------------------- Prompt Engineering: few-Shot: using instruction with examples ---------------------------------------")
# Observe the model's output when you provide it with more examples of the task to perform. The model is expected to generate a better summary with more examples. But in this case, the model's output is not better than the one-shot inference. 
# This is because the model has already seen a lot of examples during its pre-training and fine-tuning, so it may not need many examples to perform well on this task.
example_indices_full = [40, 80, 120]
example_index_to_summarize = 200

few_shot_prompt = make_prompt(example_indices_full, example_index_to_summarize)

print(few_shot_prompt)

summary = dataset['test'][example_index_to_summarize]['summary']

inputs = tokenizer(few_shot_prompt, return_tensors='pt')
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