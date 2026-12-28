# Project Notes

## How the dataset is structured

`dataset` is a `DatasetDict`, which works like a Python dictionary whose three values are `Dataset` objects:

```
dataset                      DatasetDict
├── 'train'                  Dataset, 12,460 rows
├── 'validation'             Dataset,    500 rows
└── 'test'                   Dataset,  1,500 rows
      columns: id | dialogue | summary | topic
```

Each `Dataset` is a table. Every row is one conversation, and all three splits have the same four columns:

| Column | Contents |
|---|---|
| `id` | identifier for the example |
| `dialogue` | the conversation (the model's input) |
| `summary` | the human-written summary (the target) |
| `topic` | a short label for what it's about |

You drill into it one level at a time:

```python
dataset['test']                     # the whole test Dataset
dataset['test'][40]                 # one row, as a dict of the 4 columns
dataset['test'][40]['dialogue']     # one value, a string
dataset['test']['dialogue']         # the whole column, all 1,500 dialogues
dataset['test'][0:3]                # 3 rows, as a dict of lists (not a list of dicts)
```

Row numbers start at 0 and restart in each split, so `train[40]` and `test[40]` are different conversations.

The splits have different jobs:

- **train:** the model learns from these during fine-tuning.
- **validation:** used to check progress during training and to compare settings.
- **test:** held back for the final evaluation, so the score reflects dialogues the model hasn't trained on.

## Loading the model

```python
original_model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
```

- **First run:** downloads `google/flan-t5-base` (about 1 GB) from the Hugging Face Hub and saves it in a local cache. On Windows, the default is `C:\Users\<you>\.cache\huggingface\hub`.
- **Later runs:** load the model from the cache, with no need to download the weights again.
- **`.to(device)`:** moves the model to the GPU if there is one. The model and its inputs must be on the same device, or `generate()` fails.
- **`torch_dtype`:** sets the precision the weights are loaded in, not what is downloaded. For fine-tuning, leave it out so the weights load in float32. In `bfloat16`, many small training updates are rounded away.

## Changes to `requirements.txt`

```diff
-torch==2.5.1
+--extra-index-url https://download.pytorch.org/whl/cu124
+torch==2.5.1+cu124
```

**Why:** on Windows, plain `torch==2.5.1` installs the CPU-only version from PyPI, so PyTorch can't use the GPU and training is very slow.

- **`+cu124`** selects the PyTorch build for CUDA 12.4, which can use an NVIDIA GPU.
- **`--extra-index-url`** tells pip to also look on PyTorch's own site, because PyPI doesn't host that build.

The PyTorch version is still 2.5.1, and no other packages changed.

### Install and check

```powershell
pip install -r requirements.txt
python cuda.py
```

This should print `CUDA available: True`.

If the CPU version was already installed and it prints `False`, run `pip uninstall torch`, then install again.

## Training output: checkpoints and `final`

Each training run creates a folder in `outputs/` with two kinds of subfolder:

- **`checkpoint-<step>`**: saved after each epoch (`save_strategy="epoch"`). Only two are kept (`save_total_limit=2`). The number is the training step, not the epoch.
- **`final`**: the finished model, using the weights from the checkpoint with the lowest `eval_loss` (`load_best_model_at_end=True`).

### Why `final` is smaller

Sizes from the first 3-epoch run:

| | `final` | Each checkpoint |
|---|---|---|
| Model weights (`model.safetensors`) | 472 MB | 472 MB |
| Optimizer data (`optimizer.pt`) | None | about 945 MB |
| Tokenizer and small files | about 2 MB | under 1 MB |
| **Total** | **475 MB** | **1,417 MB** |

`final` contains the complete model. It only leaves out the optimizer data, which is needed to resume training but not to use the model.

That data is about twice the size of the model because the optimizer (AdamW) keeps two extra numbers for every weight: a running average of its recent gradients, and one of their squares.

The checkpoints can be deleted once training is finished, unless you want to resume the run or compare epochs.

## PEFT (LoRA) training

LoRA freezes the original model and trains small extra matrices (the adapter) added to its attention layers. Here that is 3,538,944 trainable parameters, about 1.4% of the total.

### Settings

| Setting | Full fine-tuning | PEFT (LoRA) |
|---|---|---|
| Learning rate | 5e-5 | 1e-3 |
| LoRA rank / alpha / dropout | None | 32 / 32 / 0.1 |
| Layers trained | All | Adapter on `q` and `v` (query and value) |

Epochs (3), batch size (4, effective 8), weight decay (0.01) and warmup ratio (0.05) are the same for both.

- **Learning rate:** LoRA usually needs a higher rate than full fine-tuning. If `eval_loss` is unstable, try `3e-4`.
- **Precision:** the frozen base model can stay in `bfloat16`, because its weights are never updated. The adapter weights are float32, so small updates aren't rounded away.

### Results

| Epoch | Full fine-tuning `eval_loss` | PEFT `eval_loss` |
|---|---|---|
| 1 | 0.2937 | 0.1590 |
| 2 | 0.2738 | 0.0937 |
| 3 | 0.2734 | 0.0901 |

**These numbers don't show that PEFT writes better summaries.** Both runs count padding in the loss (see below), so a model can score well just by predicting padding. Compare the models with ROUGE on the test set instead, using far more than `n = 2` examples.

### Output folders

- **`outputs/peft-dialogue-summary-training-<time>`**: checkpoints from the run.
- **`outputs/peft-dialogue-summary-checkpoint-local`**: the finished adapter, from epoch 3 (lowest `eval_loss`).

The adapter is only about 14 MB because it doesn't contain the base model. To use it, load `google/flan-t5-base` first, then add the adapter with `PeftModel.from_pretrained`.

`get_peft_model` changes `original_model` in place, so load a fresh copy before using it as the baseline.

## Known issue: padding in the training data

This affects both the full and PEFT runs. `tokenize_function` pads every dialogue and summary to 512 tokens, which causes two problems:

- **Padding counts in the loss:** most of each summary's 512 tokens are padding, so the model is mostly trained to predict padding. On one short test batch, before PEFT training, the loss was 45.0 with padding and 2.1 without.
- **No attention mask:** the model reads the padding in the dialogues as if it were text.

**Fix (not applied yet):** don't pad in `tokenize_function`, keep the `attention_mask`, and pass `DataCollatorForSeq2Seq` to the `Trainer`. It pads each batch only as far as needed and sets label padding to `-100`, which the loss ignores. Both models then need retraining.

## Why `original_model.to(device)` is needed before `generate()`

- On a Mac there is no CUDA, so `device` is set to CPU.
- Creating the `Trainer` moves `original_model` to MPS (the Mac GPU), even if `trainer.train()` is never called.
- Moving is not training: the weights stay the same, only their location changes.
- `input_ids` are still on the CPU, so the model has to be moved back, because the model and its inputs must be on the same device.
- `full_fine_tuned_model` is never passed to the `Trainer`, so it stays on the CPU.

## What `enumerate` does

`enumerate` pairs each element with its index, starting at 0. On each loop it gives an `(index, element)` pair:

```python
names = ["a", "b"]
list(enumerate(names))           # [(0, 'a'), (1, 'b')]
list(enumerate(names, start=1))  # [(1, 'a'), (2, 'b')]
names                            # still ['a', 'b']
```

It doesn't change the list itself.

In `for _, dialogue in enumerate(dialogues):` the index goes into `_`, the usual name for an unused value, so `for dialogue in dialogues:` does the same thing. Keep the index if you need it, for example to show progress:

```python
for i, dialogue in enumerate(dialogues):
    if i % 50 == 0:
        print(f"{i}/{len(dialogues)}")
```
