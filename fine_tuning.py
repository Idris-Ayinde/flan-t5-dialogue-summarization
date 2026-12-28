import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings
warnings.filterwarnings("ignore")

from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig, TrainingArguments, Trainer
import torch
import time
import evaluate
import pandas as pd
import numpy as np


# Load the dataset: DialogSum dataset
dataset = load_dataset("knkarthick/dialogsum")

# Print the dataset structure
print(dataset)
'''
DatasetDict({
    train: Dataset({
        features: ['id', 'dialogue', 'summary', 'topic'],
        num_rows: 12460
    })
    validation: Dataset({
        features: ['id', 'dialogue', 'summary', 'topic'],
        num_rows: 500
    })
    test: Dataset({
        features: ['id', 'dialogue', 'summary', 'topic'],
        num_rows: 1500
    })
})
'''
'''
Validation set: 500 samples
- The validation split is data the model doesn't train on, used to check how well it's doing during fine-tuning.
It helps:
Spot overfitting: if training loss keeps falling but validation loss starts rising, the model is memorising the training dialogues.
Tune settings: compare learning rates, number of epochs, batch size and so on.
Pick the best checkpoint: keep the one with the lowest validation loss, which isn't always the last.
'''

# Load the pre-trained FLAN-T5 model and tokenizer from Hugging Face

model_name = "google/flan-t5-base"

# Set the device to GPU or CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

original_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device) # model store the weights and architecture of the pre-trained FLAN-T5 model
tokenizer = AutoTokenizer.from_pretrained(model_name, device_map="auto")
'''
- Since fine-tuning is implemented below:
    - Two important options:
        - Single/Multi Task Fine-tuning
        - How many parameters to fine-tune (full model or PEFT[Low-Rank Adaptation (LORA)/ Prefix Tuning[soft prompt tuning]])
'''

# Check how may trainable parameters and total parameters are in the model using a function
def count_parameters(model):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return f"Trainable parameters: {trainable_params}, Total parameters: {total_params}"

print(count_parameters(original_model)) # Trainable parameters: 247577856, Total parameters: 247577856


# Test the model with Zero-Shot Inference
# - Instruction + Dialogue (No examples)

index = 200

dialogue = dataset['test'][index]['dialogue']
summary = dataset['test'][index]['summary']

prompt = f"""
Summarize the following conversation.

{dialogue}

Summary:
"""

inputs = tokenizer(prompt, return_tensors='pt').to(device)
output = tokenizer.decode(
    original_model.generate(
        inputs["input_ids"],
        max_new_tokens=200,
    )[0],
    skip_special_tokens=True,
    device_map="auto"
)

dash_line = '-'.join('' for x in range(100))
print(dash_line)
print(f'INPUT PROMPT:\n{prompt}')
print(dash_line)
print(f'BASELINE HUMAN SUMMARY:\n{summary}\n')
print(dash_line)
print(f'MODEL GENERATION - ZERO SHOT:\n{output}')







dash_line = '-'.join('' for x in range(200))
print(dash_line)
print("Peform Full Fine-Tuning")
'''
STEPS TO PERFORM FULL FINE-TUNING:
1. Preprocess the dataset: Tokenize the dialogues and summaries.
2. Prepend an instruction to the dialogues to guide the model during training. (Pass the dataset as tokens to the model with an instruction).
3. Define the training arguments: Specify hyperparameters such as learning rate, batch size, number of epochs, and evaluation strategy.
4. Create a Trainer instance: Use the Hugging Face Trainer class to handle the training loop, evaluation, and checkpointing.
5. Train the model: Call the train() method on the Trainer instance to start fine-tuning the model on the DialogSum dataset
'''


def tokenize_function(example):
    start_prompt = 'Summarize the following conversation.\n\n'
    end_prompt = '\n\nSummary: '
    prompt = [start_prompt + dialogue + end_prompt for dialogue in example["dialogue"]]
    example['input_ids'] = tokenizer(prompt, padding="max_length", truncation=True, return_tensors="pt").input_ids
    example['labels'] = tokenizer(example["summary"], padding="max_length", truncation=True, return_tensors="pt").input_ids

    return example


'''
- The dataset actually contains 3 diff splits: train, validation, test.
- The tokenize_function code is handling all data across all splits in batches.
'''

tokenized_datasets = dataset.map(tokenize_function, batched=True)
tokenized_datasets = tokenized_datasets.remove_columns(['id', 'topic', 'dialogue', 'summary',])

# Print the shape of the tokenized datasets
print(f"Shapes of the tokenized datasets:")
print(f"Training: {tokenized_datasets['train'].shape}")
print(f"Validation: {tokenized_datasets['validation'].shape}")
print(f"Test: {tokenized_datasets['test'].shape}")

print(tokenized_datasets)

'''
Shapes of the tokenized datasets:
Training: (12460, 2)
Validation: (500, 2)
Test: (1500, 2)
DatasetDict({
    train: Dataset({
        features: ['input_ids', 'labels'],
        num_rows: 12460
    })
    validation: Dataset({
        features: ['input_ids', 'labels'],
        num_rows: 500
    })
    test: Dataset({
        features: ['input_ids', 'labels'],
        num_rows: 1500
    })
})
'''

'''
How are the datasets split?
They're fixed by whoever published the dataset: knkarthick/dialogsum comes with separate files for each split, and load_dataset reads them into a DatasetDict with the keys train, validation and test.
'''

'''
- Use built-in Hugging Face Trainer class to handle the training loop, evaluation, and checkpointing.
'''

base_dir = os.path.dirname(os.path.abspath(__file__))
# output_dir = os.path.join(base_dir, 'outputs', f'dialogue-summary-training-{int(time.time())}') # Store the new fine-tuned model in a directory named with the current timestamp to avoid overwriting previous runs.

# - CPU
# training_args = TrainingArguments(
#     output_dir=output_dir,
#     learning_rate=1e-5,
#     num_train_epochs=1,
#     weight_decay=0.01,
#     logging_steps=1,
#     max_steps=1,
#     report_to="none"
# )

# - GPU
# training_args = TrainingArguments(
#     output_dir=output_dir,
#     num_train_epochs=3,
#     learning_rate=5e-5,
#     per_device_train_batch_size=4,
#     gradient_accumulation_steps=2,     # effective batch size 8
#     per_device_eval_batch_size=4,
#     weight_decay=0.01,
#     warmup_ratio=0.05,
#     # bf16=True,                         # load the model in float32
#     logging_steps=50,
#     evaluation_strategy="epoch",
#     save_strategy="epoch",
#     load_best_model_at_end=True,
#     metric_for_best_model="eval_loss",
#     save_total_limit=2,
#     report_to="none",
# )

# - Initialize the Trainer class with the model, training arguments, and datasets for training and evaluation. The Trainer class will handle the training loop, evaluation, and checkpointing.
# trainer = Trainer(
#     model=original_model,
#     args=training_args,
#     train_dataset=tokenized_datasets['train'],
#     eval_dataset=tokenized_datasets['validation']
# )

'''
Trainer is the python class that has the following attributes:
    - model: The model to be trained.
    - args: TrainingArguments object that contains hyperparameters and settings for training.
    - train_dataset: The dataset used for training.
    - eval_dataset: The dataset used for evaluation during training.
- create an instance of the Trainer class called trainer
- call the train() method on the trainer instance to start fine-tuning the model on the DialogSum dataset.
'''

# trainer.train()
# trainer.save_model(os.path.join(output_dir, "final"))
# tokenizer.save_pretrained(os.path.join(output_dir, "final"))

# Load the already fine-tuned model saved locally (training above is commented out)
full_fine_tuned_model_dir = os.path.join(base_dir, 'outputs', 'dialogue-summary-training-1797989120', 'final')
full_fine_tuned_model = AutoModelForSeq2SeqLM.from_pretrained(full_fine_tuned_model_dir, torch_dtype=torch.bfloat16).to(device)

# Test the fine-tuned model against the human baseline and zero-inference
index = 200
dialogue = dataset['test'][index]['dialogue'] # input dialogue
human_summary = dataset['test'][index]['summary'] # human summary

prompt = f"""
Summarize the following conversation.
{dialogue}
Summary:
""" # Instruction + Dialogue (No examples): zero-shot inference

input_ids = tokenizer(prompt, return_tensors='pt').input_ids.to(device) # Tokenize the prompt and move it to the device (GPU or CPU)


# Add before the full fine-tuned model
original_model.to(device) # Trainer moved it to MPS on Mac; bring it back to where input_ids are
original_model_outputs = original_model.generate(input_ids, max_new_tokens=200) # Generate the summary using the original model
original_model_text_output = tokenizer.decode(original_model_outputs[0], skip_special_tokens=True) # Decode the generated summary from the original model

full_fine_tuned_model_outputs = full_fine_tuned_model.generate(input_ids, max_new_tokens=200) # Generate the summary using the fine-tuned model
full_fine_tuned_model_text_output = tokenizer.decode(full_fine_tuned_model_outputs[0], skip_special_tokens=True) # Decode the generated summary from the fine-tuned model


print(dash_line)
print(f'INPUT PROMPT:\n{prompt}')
print(dash_line)
print(f'BASELINE HUMAN SUMMARY:\n{human_summary}\n')
print(dash_line)
print(f'MODEL GENERATION - ORIGINAL MODEL:\n{original_model_text_output}\n')
print(dash_line)
print(f'MODEL GENERATION - FULL FINE-TUNED MODEL:\n{full_fine_tuned_model_text_output}\n')

# Test again using ROUGE metric to evaluate the quality of the generated summaries from both the original and fine-tuned models against the human summary.
rouge = evaluate.load("rouge")
n = 2 # number of test dialogues to score; use len(dataset['test']) for the full 1,500
dialogues = dataset['test'][:n]['dialogue']
human_baselines_summaries = dataset['test'][:n]['summary']

original_model_summaries = []
full_fine_tuned_model_summaries = []

for i, dialogue in enumerate(dialogues):
    print(f"{i + 1}/{len(dialogues)}") # show progress
    prompt = f"""
    Summarize the following conversation.
    {dialogue}
    Summary:
    """
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.to(device) # Tokenize the prompt and move it to the device (GPU or CPU)

    original_model_outputs = original_model.generate(input_ids, max_new_tokens=200)
    original_model_text_output = tokenizer.decode(original_model_outputs[0], skip_special_tokens=True)
    original_model_summaries.append(original_model_text_output)

    full_fine_tuned_model_outputs = full_fine_tuned_model.generate(input_ids, max_new_tokens=200)
    full_fine_tuned_model_text_output = tokenizer.decode(full_fine_tuned_model_outputs[0], skip_special_tokens=True)
    full_fine_tuned_model_summaries.append(full_fine_tuned_model_text_output)

# Calculate ROUGE scores, the higher the ROUGE score, the better the model's generated summaries match the human summaries.
original_model_rouge = rouge.compute(predictions=original_model_summaries, references=human_baselines_summaries)
full_fine_tuned_model_rouge = rouge.compute(predictions=full_fine_tuned_model_summaries, references=human_baselines_summaries)

print("ROUGE Scores - Original Model:")
for metric, score in original_model_rouge.items():
    print(f"{metric.upper()}: {score}")

print("\nROUGE Scores - Full Fine-Tuned Model:")
for metric, score in full_fine_tuned_model_rouge.items():
    print(f"{metric.upper()}: {score}")




dash_line = '-'.join('' for x in range(200))
print(dash_line)



print("Peform PEFT Fine-Tuning")
print("Using Low-Rank Adaptation (LoRA) for Parameter-Efficient Fine-Tuning")

# Configure LoRA parameters
from peft import LoraConfig, get_peft_model, TaskType

lora_config = LoraConfig(
    r=32,  # Rank of the low-rank matrices
    lora_alpha=32,  # Scaling factor for the low-rank matrices
    target_modules=["q", "v"],  # Target the query and value projection layers in the attention mechanism
    lora_dropout=0.1,  # Dropout rate for the low-rank matrices
    bias="none",  # No bias term for the low-rank matrices
    task_type=TaskType.SEQ_2_SEQ_LM,  # Task type: sequence-to-sequence language modeling = encoder-decoder model
)

# Add LoRA to the original model
# Extract the original model and apply LoRA to it, creating a new model that has the same architecture but with additional low-rank matrices for efficient fine-tuning.
peft_model = get_peft_model(original_model, lora_config) # Returns a Peft model object from a model and a config.

print(count_parameters(peft_model)) # Trainable parameters: 3538944, Total parameters: 251116800


# Train the peft_model/ PEFT Adapter
# base_dir = os.path.dirname(os.path.abspath(__file__))
# output_dir = os.path.join(base_dir, 'outputs', f'peft-dialogue-summary-training-{int(time.time())}') # Store the new fine-tuned model in a directory named with the current timestamp to avoid overwriting previous runs.

# Same settings as the GPU full fine-tuning above, except for a higher learning rate
# peft_training_args = TrainingArguments(
#     output_dir=output_dir,
#     num_train_epochs=3,
#     learning_rate=1e-3,                # LoRA usually needs a higher rate than full fine-tuning; try 3e-4 if eval_loss is unstable
#     per_device_train_batch_size=4,
#     gradient_accumulation_steps=2,     # effective batch size 8
#     per_device_eval_batch_size=4,
#     weight_decay=0.01,
#     warmup_ratio=0.05,
#     # bf16=True,                         # load the model in float32
#     logging_steps=50,
#     evaluation_strategy="epoch",
#     save_strategy="epoch",
#     load_best_model_at_end=True,
#     metric_for_best_model="eval_loss",
#     save_total_limit=2,
#     report_to="none",
# )

# peft_trainer = Trainer(
#     model=peft_model, # Train on the extracted Parameters
#     args=peft_training_args,
#     train_dataset=tokenized_datasets["train"],
#     eval_dataset=tokenized_datasets["validation"],
# )

# # Train PEFT model
# peft_trainer.train()

peft_model_path = os.path.join(base_dir, 'outputs', 'peft-dialogue-summary-checkpoint-local')

# peft_trainer.model.save_pretrained(peft_model_path)
# tokenizer.save_pretrained(peft_model_path)



'''
Add the PEFT Adapater back to the original model
Set is_trainable = False:
    This allows for foward pass in-place of additional training
Using the PEFT: Training was done on a MAC
'''


from peft import PeftModel, PeftConfig

peft_model_base = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base", torch_dtype=torch.bfloat16).to(device)
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base", device_map="auto")

peft_model = PeftModel.from_pretrained(peft_model_base, # Base Model: Flan-T5-base. You can reuse the same base and swap out the PEFT adapter [e.g: If the adapter was train on more data]
                                       peft_model_path, # PEFT Fine-tuning Parameter being added to the Flan-T5-base (Frozen Weight)
                                       torch_dtype=torch.bfloat16,
                                       is_trainable=False).to(device)


# The number of trainable parameters will be 0 due to is_trainable=False setting: This allows a forward pass
print(count_parameters(peft_model))

# Test the PEFT model against the human baseline and zero-inference
index = 200
dialogue = dataset['test'][index]['dialogue']
human_baseline_summary = dataset['test'][index]['summary']

prompt = f"""
Summarize the following conversation.

{dialogue}

Summary: """

input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

# Reload a clean copy: get_peft_model added LoRA layers to original_model, and Trainer moved it to MPS
original_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
original_model_outputs = original_model.generate(input_ids=input_ids, generation_config=GenerationConfig(max_new_tokens=200, num_beams=1))
original_model_text_output = tokenizer.decode(original_model_outputs[0], skip_special_tokens=True)

full_fine_tuned_model_outputs = full_fine_tuned_model.generate(input_ids, max_new_tokens=200)
full_fine_tuned_model_text_output = tokenizer.decode(full_fine_tuned_model_outputs[0], skip_special_tokens=True)

peft_model_outputs = peft_model.generate(input_ids=input_ids, generation_config=GenerationConfig(max_new_tokens=200, num_beams=1))
peft_model_text_output = tokenizer.decode(peft_model_outputs[0], skip_special_tokens=True)

print(dash_line)
print(f'BASELINE HUMAN SUMMARY:\n{human_baseline_summary}')
print(dash_line)
print(f'ORIGINAL MODEL:\n{original_model_text_output}')
print(dash_line)
print(f'FULL FINE-TUNED MODEL:\n{full_fine_tuned_model_text_output}')
print(dash_line)
print(f'PEFT FINE-TUNED MODEL:\n{peft_model_text_output}')



# Add more dialogue test
# Still zero-shot inference
'''
Perform inferences for the sample of the test dataset (only 10 dialogues and summaries to save time).
'''

dialogues = dataset['test'][0:10]['dialogue']
human_baseline_summaries = dataset['test'][0:10]['summary']

'''
The decoded output from the transformers will be added to these lists
'''
original_model_summaries = []
full_fine_tuned_model_summaries = []
peft_model_summaries = []

for idx, dialogue in enumerate(dialogues):
    prompt = f"""
Summarize the following conversation.

{dialogue}

Summary: """

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device) # Tokenizing: prompt [instruction + dialogue]

    human_baseline_text_output = human_baseline_summaries[idx]

    original_model_outputs = original_model.generate(input_ids=input_ids, generation_config=GenerationConfig(max_new_tokens=200))
    original_model_text_output = tokenizer.decode(original_model_outputs[0], skip_special_tokens=True)

    full_fine_tuned_model_outputs = full_fine_tuned_model.generate(input_ids=input_ids, generation_config=GenerationConfig(max_new_tokens=200))
    full_fine_tuned_model_text_output = tokenizer.decode(full_fine_tuned_model_outputs[0], skip_special_tokens=True)

    peft_model_outputs = peft_model.generate(input_ids=input_ids, generation_config=GenerationConfig(max_new_tokens=200))
    peft_model_text_output = tokenizer.decode(peft_model_outputs[0], skip_special_tokens=True)

    original_model_summaries.append(original_model_text_output)
    full_fine_tuned_model_summaries.append(full_fine_tuned_model_text_output)
    peft_model_summaries.append(peft_model_text_output)

zipped_summaries = list(zip(human_baseline_summaries, original_model_summaries, full_fine_tuned_model_summaries, peft_model_summaries))

df = pd.DataFrame(zipped_summaries, columns = ['human_baseline_summaries', 'original_model_summaries', 'full_fine_tuned_model_summaries', 'peft_model_summaries'])
print(df)


# Calculate the rouge score:
# ROUGE is used for text summaries
rouge = evaluate.load('rouge')

original_model_results = rouge.compute(
    predictions=original_model_summaries,
    references=human_baseline_summaries[0:len(original_model_summaries)],
    use_aggregator=True,
    use_stemmer=True,
)

full_fine_tuned_model_results = rouge.compute(
    predictions=full_fine_tuned_model_summaries,
    references=human_baseline_summaries[0:len(full_fine_tuned_model_summaries)],
    use_aggregator=True,
    use_stemmer=True,
)

peft_model_results = rouge.compute(
    predictions=peft_model_summaries,
    references=human_baseline_summaries[0:len(peft_model_summaries)],
    use_aggregator=True,
    use_stemmer=True,
)

print('ORIGINAL MODEL:')
print(original_model_results)
print('INSTRUCT MODEL:')
print(full_fine_tuned_model_results)
print('PEFT MODEL:')
print(peft_model_results)


# human_baseline_summaries = results['human_baseline_summaries'].values
# original_model_summaries = results['original_model_summaries'].values
# instruct_model_summaries = results['instruct_model_summaries'].values
# peft_model_summaries     = results['peft_model_summaries'].values

# original_model_results = rouge.compute(
#     predictions=original_model_summaries,
#     references=human_baseline_summaries[0:len(original_model_summaries)],
#     use_aggregator=True,
#     use_stemmer=True,
# )

# instruct_model_results = rouge.compute(
#     predictions=instruct_model_summaries,
#     references=human_baseline_summaries[0:len(instruct_model_summaries)],
#     use_aggregator=True,
#     use_stemmer=True,
# )

# peft_model_results = rouge.compute(
#     predictions=peft_model_summaries,
#     references=human_baseline_summaries[0:len(peft_model_summaries)],
#     use_aggregator=True,
#     use_stemmer=True,
# )

# print('ORIGINAL MODEL:')
# print(original_model_results)
# print('INSTRUCT MODEL:')
# print(instruct_model_results)
# print('PEFT MODEL:')
# print(peft_model_results)
