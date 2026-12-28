# Dialogue summarization with FLAN-T5

Fine-tuning Google's [FLAN-T5 base](https://huggingface.co/google/flan-t5-base) to summarize conversations from the [DialogSum](https://huggingface.co/datasets/knkarthick/dialogsum) dataset, with PyTorch and Hugging Face. The project goes through three steps:

1. **Prompting:** compare zero-shot, one-shot and few-shot prompts and generation settings on the original model.
2. **Fine-tuning:** train the full model, then train only a small LoRA adapter.
3. **Evaluation:** compare the original, fully fine-tuned and LoRA models with human-written summaries, using ROUGE.

Settings in `fine_tuning.py`:

| | Full fine-tuning | LoRA |
|---|---|---|
| Trainable parameters | 247,577,856 (all) | 3,538,944 (about 1.4%) |
| Training dialogues | 12,460 | 12,460 |
| Epochs | 3 | 3 |
| Learning rate | 5e-5 | 5e-5 |
| Effective batch size | 8 | 8 |

LoRA uses rank 32, alpha 32 and dropout 0.1 on the query and value projections (`q` and `v`).

## Files

- `prompt_engineering.py`: prompting experiments on the original model
- `inferencing/`: prompting experiments on the original model (no prompt engineering, zero-shot, one-shot, few-shot)
- `fine_tuning.py`: tokenization, full and LoRA fine-tuning, and the ROUGE evaluation
- `model_prompting/flan-t5.py`: a quick test of FLAN-T5 on a simple question
- `testing/`: dataset and tokenizer checks, and `cuda.py` to check whether PyTorch can use an NVIDIA GPU
- `NOTES.md`: notes on model loading, devices, checkpoints and the CUDA build

## Setup

The pinned packages need Python 3.9 to 3.12.

```bash
git clone https://github.com/Idris-Ayinde/flan-t5-dialogue-summarization.git
cd flan-t5-dialogue-summarization
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python testing/cuda.py              # optional: is an NVIDIA GPU available?
```

On Windows and Linux this installs the CUDA 12.4 build of PyTorch. The first run of a script also downloads the model (about 1 GB) and the dataset.

## Running

The prompting experiments work straight away:

```bash
python prompt_engineering.py
```

`fine_tuning.py` needs trained weights, which are not included in this repo. It loads them from:

- `outputs/full-fine-tuning-flan-t5-dialogue-summarization` (full model)
- `outputs/peft-dialogue-summary-checkpoint-local` (LoRA adapter)

The training code is commented out so that the script only evaluates. To create the weights, train in two separate runs, because the LoRA step builds on the same model object that full fine-tuning updates:

1. **Full model:** uncomment `output_dir`, the GPU `training_args`, the `trainer`, and its train and save lines. After saving, the script stops because the first path above doesn't exist yet. Copy the new `final` folder there, under that name.
2. **LoRA:** comment those lines out again, then uncomment the second `output_dir`, `peft_training_args`, `peft_trainer`, and their train and save lines. The adapter is saved to the second path.

Then comment the training code out again and run the evaluation:

```bash
python fine_tuning.py
```

## Evaluation

The script scores all three models with ROUGE on the first 10 test dialogues, to keep the run short. That is too small a sample to rank the models, so no scores are listed here. For the full test set of 1,500 dialogues, replace the two `[0:10]` slices near the end of `fine_tuning.py`.

## Background

I built this while studying [Generative AI with Large Language Models](https://www.deeplearning.ai/courses/generative-ai-with-llms/) by DeepLearning.AI and AWS, and the scripts follow the course labs.
