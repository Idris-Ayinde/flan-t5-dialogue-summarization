# Project Notes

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
