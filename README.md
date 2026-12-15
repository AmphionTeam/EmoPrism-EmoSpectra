<div align="center">

# <img src="docs/wordmark.svg" width="570" alt="EmoPrism &amp; EmoSpectra">

**English** · [中文](README_zh.md)

[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=flat-square&labelColor=000000&logo=huggingface&logoColor=white)](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra)
[![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-6657CF?style=flat-square&labelColor=000000)](LICENSE)

[![Open EmoPrism-4B in Colab](https://img.shields.io/badge/Colab-EmoPrism--4B-2563EB?style=flat-square&labelColor=000000&logo=googlecolab&logoColor=F9AB00)](https://colab.research.google.com/github/AmphionTeam/EmoPrism-EmoSpectra/blob/main/docs/quickstart.ipynb)
[![Open EmoSpectra in Colab](https://img.shields.io/badge/Colab-EmoSpectra-2563EB?style=flat-square&labelColor=000000&logo=googlecolab&logoColor=F9AB00)](https://colab.research.google.com/github/AmphionTeam/EmoPrism-EmoSpectra/blob/main/docs/emospectra.ipynb)
[![Open EmoSpectra-LLM-1.7B in Colab](https://img.shields.io/badge/Colab-EmoSpectra--LLM--1.7B-2563EB?style=flat-square&labelColor=000000&logo=googlecolab&logoColor=F9AB00)](https://colab.research.google.com/github/AmphionTeam/EmoPrism-EmoSpectra/blob/main/docs/emospectra-llm.ipynb)

EmoPrism describes emotion in English and Chinese speech and rates its intensity.<br>
EmoSpectra measures emotional similarity. EmoSpectra-LLM adds speech recognition.

</div>

## Choose a model

[Request access on Hugging Face](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra). Once approved, you can download all three models.

| Model | Inference tasks | Recommended device |
|---|---|---|
| [EmoPrism-4B](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra/tree/main/EmoPrism-4B) | Emotion category, intensity and description | 24 GB GPU with BF16 support |
| [EmoSpectra](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra/tree/main/EmoSpectra) | Emotion category, embeddings and similarity | CPU, FP32 |
| [EmoSpectra-LLM-1.7B](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra/tree/main/EmoSpectra-LLM-1.7B) | Transcription, emotion category, intensity and description | 12 GB GPU with BF16 support |

## Quick start

Use Python 3.11 and FFmpeg shared libraries. From the repository root, run the following commands after approval. Sign in with a read token for the approved account.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/env/requirements-quickstart.txt
hf auth login
```

Run one example at a time and replace the filenames with your own recordings. Each example loads one model. The option `trust_remote_code=True` runs model code from the pinned Hugging Face revision. Use single-speaker clips up to 30 seconds. EmoPrism processes the full clip. The other two models use the first 30 seconds.

## EmoPrism

Use `predict(..., with_intensity=True)` to get the emotion and intensity in one pass. Call `describe` separately. Set `language` to `"zh"` or `"en"` to request Chinese or English, or omit it to let the model choose.

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "WaterDropjack/EmoPrism-EmoSpectra", subfolder="EmoPrism-4B",
    revision="e6730cd6ea11c66784f7b68c00d77d1cca3aebba",
    trust_remote_code=True, dtype=torch.bfloat16,
).cuda().eval()

result = model.predict("clip.wav", with_intensity=True)
print(result["label"], result["intensity"], result["scores"])
print(model.describe("clip.wav", language="en"))
```

### Batch prediction

Put the recordings in `audio/`. Each JSONL row needs a unique `id` and a `wav_path` relative to that folder. These commands download only EmoPrism-4B and write one prediction per row in input order.

```bash
hf download WaterDropjack/EmoPrism-EmoSpectra --revision e6730cd6ea11c66784f7b68c00d77d1cca3aebba \
    --include 'EmoPrism-4B/*' --local-dir models
cat > clips.jsonl <<'JSONL'
{"id":"a","wav_path":"a.wav"}
{"id":"b","wav_path":"b.wav"}
JSONL
python scripts/predict/batch_predict.py --model-dir models/EmoPrism-4B \
    --manifest clips.jsonl --audio-root audio --out predictions.jsonl \
    --batch-size 2 --with-intensity --with-description --language en
```

Reduce `--batch-size` if memory is limited. For category and intensity only, omit `--with-description` and `--language en`. After an interruption, keep the model and options unchanged and add `--resume` to skip completed IDs.

## EmoSpectra

The most probable of the seven emotions is the predicted label. Pass a list to `encode` for one spectrum and one 512-dimensional embedding per clip. Use `similarity` for the cosine similarity of two emotion spectra.

```python
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "WaterDropjack/EmoPrism-EmoSpectra", subfolder="EmoSpectra",
    revision="e6730cd6ea11c66784f7b68c00d77d1cca3aebba",
    trust_remote_code=True,
).eval()

out = model.encode("clip.wav")
probs = out["spectrum"][0]
print(out["emotions"][probs.argmax().item()])
print(dict(zip(out["emotions"], probs.tolist(), strict=True)))
print(model.similarity("clip.wav", "other.wav"))
```

## EmoSpectra-LLM-1.7B

Each task uses a separate prompt. The call to `predict(..., with_intensity=True)` runs one forward pass for emotion and another for intensity.

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "WaterDropjack/EmoPrism-EmoSpectra", subfolder="EmoSpectra-LLM-1.7B",
    revision="e6730cd6ea11c66784f7b68c00d77d1cca3aebba",
    trust_remote_code=True, dtype=torch.bfloat16,
).cuda().eval()

print(model.transcribe("clip.wav"))
print(model.predict("clip.wav", with_intensity=True))
print(model.describe("clip.wav", language="en"))
```

## License and use

The inference code and model weights use the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for upstream credits.

The models describe perceived vocal expression. Probabilities are uncalibrated. Do not use these outputs to infer a speaker’s internal state or for clinical diagnosis, surveillance, impersonation or other high-stakes profiling.
