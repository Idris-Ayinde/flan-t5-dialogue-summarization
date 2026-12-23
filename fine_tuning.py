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
    return trainable_params, total_params

print(f"Trainable parameters: {count_parameters(original_model)[0]}")
print(f"Total parameters: {count_parameters(original_model)[1]}")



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
how are the splits selected
They're fixed by whoever published the dataset: knkarthick/dialogsum comes with separate files for each split, and load_dataset reads them into a DatasetDict with the keys train, validation and test.
'''

'''
- Use built-in Hugging Face Trainer class to handle the training loop, evaluation, and checkpointing.
'''

base_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(base_dir, 'outputs', f'dialogue-summary-training-{int(time.time())}') # Store the new fine-tuned model in a directory named with the current timestamp to avoid overwriting previous runs.

# training_args = TrainingArguments(
#     output_dir=output_dir,
#     learning_rate=1e-5,
#     num_train_epochs=1,
#     weight_decay=0.01,
#     logging_steps=1,
#     max_steps=1,
#     report_to="none"
# )

training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=3,
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,     # effective batch size 8
    per_device_eval_batch_size=4,
    weight_decay=0.01,
    warmup_ratio=0.05,
    bf16=True,                         # load the model in float32
    logging_steps=50,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    save_total_limit=2,
    report_to="none",
)

trainer = Trainer(
    model=original_model,
    args=training_args,
    train_dataset=tokenized_datasets['train'],
    eval_dataset=tokenized_datasets['validation']
)

'''
Trainer is the python class that has the following attributes:
    - model: The model to be trained.
    - args: TrainingArguments object that contains hyperparameters and settings for training.
    - train_dataset: The dataset used for training.
    - eval_dataset: The dataset used for evaluation during training.
- create an instance of the Trainer class called trainer
- call the train() method on the trainer instance to start fine-tuning the model on the DialogSum dataset.
'''

trainer.train()
trainer.save_model(os.path.join(output_dir, "final"))
tokenizer.save_pretrained(os.path.join(output_dir, "final"))