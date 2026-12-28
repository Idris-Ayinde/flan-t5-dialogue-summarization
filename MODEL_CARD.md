---
language: en
license: cc-by-nc-sa-4.0
library_name: transformers
pipeline_tag: summarization
base_model: google/flan-t5-base
datasets:
- knkarthick/dialogsum
tags:
- flan-t5
- dialogue-summarization
---

# FLAN-T5 Base for Dialogue Summarization

[google/flan-t5-base](https://huggingface.co/google/flan-t5-base) fine-tuned on [DialogSum](https://huggingface.co/datasets/knkarthick/dialogsum) to write short summaries of English conversations.

**Status: early experimental version.** It can produce inaccurate summaries, and it has known training problems (see [Limitations](#limitations)). A retrained version is recommended before any real use.

## How to use

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

repo = "IdrisAyinde/flan-t5-dialogue-summarization"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSeq2SeqLM.from_pretrained(repo)

dialogue = """#Person1#: Are you free for lunch tomorrow?
#Person2#: Yes, how about noon at the cafe?
#Person1#: Perfect, see you there."""

prompt = f"Summarize the following conversation.\n\n{dialogue}\n\nSummary: "
inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
output = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

Use the same prompt wording as above, since the model was trained with it. Speakers are labelled `#Person1#`, `#Person2#` and so on, as in DialogSum.

## Training

The model was fully fine-tuned (all weights) on the 12,460 DialogSum training examples.

| Setting | Value |
|---|---|
| Epochs | 3 |
| Learning rate | 5e-5 |
| Batch size | 4, with 2 gradient accumulation steps (effective 8) |
| Weight decay | 0.01 |
| Warmup ratio | 0.05 |
| Weight precision | bfloat16 |
| Seed | 42 |

## Evaluation

Loss on the 500 validation examples:

| Epoch | Validation loss |
|---|---|
| 1 | 0.2937 |
| 2 | 0.2738 |
| 3 | 0.2734 |

The published weights are from epoch 3. These losses include padding tokens, so they look lower than the true loss on the summaries and shouldn't be compared with other models. ROUGE has not been measured, and the model has not been compared with the original FLAN-T5.

## Limitations

- **Inaccurate summaries:** the model can state things that aren't in the conversation. In one test example about upgrading a computer system, it wrongly described a speaker as a painter. Check summaries against the original text.
- **Known training problems:**
  - Weights were trained in pure bfloat16, which rounds away many small updates.
  - Padding was included in the loss.
  - No attention mask was used, so padding was treated as text.
- **Long conversations:** input over 512 tokens is cut off, which can also remove the `Summary:` cue at the end of the prompt.
- **Scope:** trained only on English, mostly everyday conversations. Other languages and specialist topics are untested.

## License

Released under CC BY-NC-SA 4.0 (non-commercial), matching the license listed for DialogSum. The base model, FLAN-T5, is licensed under Apache 2.0.
