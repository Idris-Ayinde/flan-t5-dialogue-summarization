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
