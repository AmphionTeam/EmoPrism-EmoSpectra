<div align="center">

# <img src="docs/wordmark.svg" width="570" alt="EmoPrism &amp; EmoSpectra">

[English](README.md) · **中文**

[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=flat-square&labelColor=000000&logo=huggingface&logoColor=white)](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra)
[![Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-6657CF?style=flat-square&labelColor=000000)](LICENSE)

[![Open EmoPrism-4B in Colab](https://img.shields.io/badge/Colab-EmoPrism--4B-2563EB?style=flat-square&labelColor=000000&logo=googlecolab&logoColor=F9AB00)](https://colab.research.google.com/github/AmphionTeam/EmoPrism-EmoSpectra/blob/main/docs/quickstart.ipynb)
[![Open EmoSpectra in Colab](https://img.shields.io/badge/Colab-EmoSpectra-2563EB?style=flat-square&labelColor=000000&logo=googlecolab&logoColor=F9AB00)](https://colab.research.google.com/github/AmphionTeam/EmoPrism-EmoSpectra/blob/main/docs/emospectra.ipynb)
[![Open EmoSpectra-LLM-1.7B in Colab](https://img.shields.io/badge/Colab-EmoSpectra--LLM--1.7B-2563EB?style=flat-square&labelColor=000000&logo=googlecolab&logoColor=F9AB00)](https://colab.research.google.com/github/AmphionTeam/EmoPrism-EmoSpectra/blob/main/docs/emospectra-llm.ipynb)

EmoPrism 识别并描述中英文语音中的情感，判断情感强度。<br>
EmoSpectra 衡量两段语音的情感相似度。EmoSpectra-LLM 还支持语音转写。

</div>

## 选择模型

在 [Hugging Face](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra) 提交一次访问申请，人工审核通过后即可下载三个模型。

| 模型 | 推理任务 | 推荐设备 |
|---|---|---|
| [EmoPrism-4B](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra/tree/main/EmoPrism-4B) | 情感分类、强度判断和描述 | 支持 BF16 的 24 GB 显卡 |
| [EmoSpectra](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra/tree/main/EmoSpectra) | 情感分类、向量提取和相似度计算 | CPU，FP32 |
| [EmoSpectra-LLM-1.7B](https://huggingface.co/WaterDropjack/EmoPrism-EmoSpectra/tree/main/EmoSpectra-LLM-1.7B) | 语音转写、情感分类、强度判断和描述 | 支持 BF16 的 12 GB 显卡 |

## 快速开始

请准备 Python 3.11 和 FFmpeg 动态库。申请通过后，在仓库根目录执行以下命令，用获批账号的只读令牌登录。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/env/requirements-quickstart.txt
hf auth login
```

以下示例可独立运行。每次只加载一个模型，`trust_remote_code=True` 会执行指定版本的模型代码。请将示例文件名替换为自己的单人语音。建议先将长录音切成不超过 30 秒的片段。EmoPrism 处理完整音频，另外两个模型只取前 30 秒。

## EmoPrism

调用 `predict(..., with_intensity=True)` 一次获得七类情感的概率和三档强度。单独调用 `describe` 生成描述。指定 `language="zh"` 或 `language="en"` 可控制描述语言，省略时由模型选择。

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
print(model.describe("clip.wav", language="zh"))
```

### 批量预测

将音频放进 `audio/` 目录。每条 JSONL 记录包含唯一的 `id` 和相对于该目录的 `wav_path`。以下命令只下载 EmoPrism-4B，按输入顺序逐条写出结果。

```bash
hf download WaterDropjack/EmoPrism-EmoSpectra --revision e6730cd6ea11c66784f7b68c00d77d1cca3aebba \
    --include 'EmoPrism-4B/*' --local-dir models
cat > clips.jsonl <<'JSONL'
{"id":"a","wav_path":"a.wav"}
{"id":"b","wav_path":"b.wav"}
JSONL
python scripts/predict/batch_predict.py --model-dir models/EmoPrism-4B \
    --manifest clips.jsonl --audio-root audio --out predictions.jsonl \
    --batch-size 2 --with-intensity --with-description --language zh
```

显存不足时调小 `--batch-size`。只需要分类和强度时，去掉 `--with-description` 和 `--language zh`。任务中断后，保持模型和参数不变，加上 `--resume` 跳过已完成的记录。

## EmoSpectra

对单条语音，取七维情感光谱中概率最高的类别。传入文件列表可批量获得每段语音的光谱和 512 维向量。用 `similarity` 比较两段语音的情感光谱。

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

转写、情感类别、强度和描述各自使用独立的提示词。`predict(..., with_intensity=True)` 在一次调用中分别计算情感类别和强度。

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
print(model.describe("clip.wav", language="zh"))
```

## 许可与使用

推理代码和模型权重采用 [Apache 2.0 许可](LICENSE)。上游模型及软件归属见 [NOTICE](NOTICE)。

模型输出反映语音中可感知的情感表达，概率未经校准。请勿据此判断说话人的真实心理状态，或用于临床诊断、监控、身份冒用等用途。
