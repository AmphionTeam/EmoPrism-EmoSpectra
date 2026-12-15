"""EmoSpectra-LLM: the EmoSpectra encoder joined to Qwen3-1.7B, for speech recognition and emotion understanding.

The EmoSpectra encoder (Qwen3-ASR-0.6B audio tower with EmoSpectra weights, window attention, fp32) feeds a two-layer
projector into Qwen3-1.7B. Each prompt contains one audio clip and one instruction::

    <|im_start|>user\\n<start_speech>{<speech> x frames}<end_speech>\\n{instruction}<|im_end|>
    <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{answer}<|im_end|>

Tasks: ``transcribe`` (greedy transcript), ``predict`` (emotion category over seven classes and, optionally,
intensity over three levels, both read from the first answer token's log-probabilities renormalised over the
candidates) and ``describe`` (greedy emotion description).

Usage::

    import torch
    from transformers import AutoModel
    model = AutoModel.from_pretrained("WaterDropjack/EmoPrism-EmoSpectra", subfolder="EmoSpectra-LLM-1.7B",
                                      trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    model.transcribe("clip.wav")
    model.predict("clip.wav", with_intensity=True)
    model.describe("clip.wav")                  # model chooses the description language
    model.describe("clip.wav", language="zh")   # Chinese, starts with 说话人

Self-contained: needs torch, torchaudio (file loading / resampling) and transformers. The model uses 128-bin
Whisper log-mel spectra and processes the first ``max_seconds`` (30 s) of each clip.
"""

from __future__ import annotations

import inspect
import math
import warnings
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import PretrainedConfig, PreTrainedModel, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

SAMPLE_RATE = 16_000
N_FFT = 400
HOP_LENGTH = 160
CHUNK = 16  # utterances per encoder call
EMO7 = ("neutral", "happy", "sad", "angry", "surprise", "fear", "disgust")
INT3 = ("low", "mid", "high")

DEFAULT_SPEECH_TOKEN = "<speech>"
START_TEXT_TOKEN = "<start_text>"
END_TEXT_TOKEN = "<end_text>"
START_SPEECH_TOKEN = "<start_speech>"
END_SPEECH_TOKEN = "<end_speech>"
SPECIAL_TOKENS = (DEFAULT_SPEECH_TOKEN, START_TEXT_TOKEN, END_TEXT_TOKEN, START_SPEECH_TOKEN, END_SPEECH_TOKEN)
PROMPT_EMBEDDING_TOKENS = (START_TEXT_TOKEN, END_TEXT_TOKEN, START_SPEECH_TOKEN, END_SPEECH_TOKEN)
PREFIX_HEAD = "<|im_start|>user\n" + START_SPEECH_TOKEN
BRANCH_PROMPT = "\n{question}<|im_end|>\n<|im_start|>assistant\n{assistant_prefix}"
ANSWER_SUFFIX = "<|im_end|>"

PROMPTS = {
    "asr": "Transcribe the following audio.",
    "ser": "Classify the emotion of the following audio.",
    "sei": "Rate the emotional intensity of the following audio as low, medium or high.",
    "sec": "Describe the emotion of the following audio.",
}
# The first token of each answer word is the forced-choice candidate.
SER_WORDS = {"neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry", "surprise": "surprise",
             "fear": "fear", "disgust": "disgust"}
SEI_WORDS = {"low": "low", "mid": "medium", "high": "high"}
MAX_NEW_TOKENS = {"asr": 256, "sec": 160}
# Prefill the opening of the answer without changing the instruction.
SEC_ANSWER_PREFIXES = {"zh": "说话人", "en": "The speaker"}


def sec_answer_prefix(language: str | None) -> str:
    """Answer opening for ``language`` ("zh", "en"); "" for None (the model chooses the language)."""
    if language is None:
        return ""
    if language not in SEC_ANSWER_PREFIXES:
        raise ValueError(f"language must be one of {sorted(SEC_ANSWER_PREFIXES)} or None, got {language!r}")
    return SEC_ANSWER_PREFIXES[language]


class EmoSpectraLLMConfig(PretrainedConfig):
    model_type = "emospectra_llm"

    def __init__(
        self,
        encoder_d_model: int = 896,
        encoder_layers: int = 18,
        encoder_attention_heads: int = 14,
        encoder_ffn_dim: int = 3584,
        encoder_n_window: int = 50,
        encoder_n_window_infer: int = 800,
        encoder_conv_chunksize: int = 500,
        encoder_num_mel_bins: int = 128,
        encoder_max_source_positions: int = 1500,
        encoder_output_dim: int = 1024,
        encoder_downsample_hidden_size: int = 480,
        llm_config: dict[str, Any] | None = None,
        projector_dropout: float = 0.1,
        num_prompt_tokens: int = 4,
        assistant_prefix: str = "<think>\n\n</think>\n\n",
        max_seconds: float = 30.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.encoder_d_model = encoder_d_model
        self.encoder_layers = encoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.encoder_n_window = encoder_n_window
        self.encoder_n_window_infer = encoder_n_window_infer
        self.encoder_conv_chunksize = encoder_conv_chunksize
        self.encoder_num_mel_bins = encoder_num_mel_bins
        self.encoder_max_source_positions = encoder_max_source_positions
        self.encoder_output_dim = encoder_output_dim
        self.encoder_downsample_hidden_size = encoder_downsample_hidden_size
        self.llm_config = dict(llm_config) if llm_config is not None else {}  # Qwen3Config.to_dict() of Qwen3-1.7B
        self.projector_dropout = projector_dropout
        self.num_prompt_tokens = num_prompt_tokens
        self.assistant_prefix = assistant_prefix  # Qwen3-1.7B's chat template with thinking off
        self.max_seconds = max_seconds


# ── features ────────────────────────────────────────────────────────────────────

_SLANEY_F_SP = 200.0 / 3          # Hz per mel below 1 kHz
_SLANEY_MIN_LOG_HZ = 1000.0
_SLANEY_MIN_LOG_MEL = _SLANEY_MIN_LOG_HZ / _SLANEY_F_SP
_SLANEY_LOGSTEP = math.log(6.4) / 27.0


def _hz_to_mel(f: float) -> float:
    """Slaney mel scale (librosa ``htk=False``, the scale of Whisper and lhotse ``WhisperFbank``)."""
    if f < _SLANEY_MIN_LOG_HZ:
        return f / _SLANEY_F_SP
    return _SLANEY_MIN_LOG_MEL + math.log(f / _SLANEY_MIN_LOG_HZ) / _SLANEY_LOGSTEP


def _mel_to_hz(m: float) -> float:
    if m < _SLANEY_MIN_LOG_MEL:
        return _SLANEY_F_SP * m
    return _SLANEY_MIN_LOG_HZ * math.exp(_SLANEY_LOGSTEP * (m - _SLANEY_MIN_LOG_MEL))


def _mel_frequencies(n_mels: int, fmin: float, fmax: float) -> torch.Tensor:
    mels = torch.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2, dtype=torch.float64)
    return torch.tensor([_mel_to_hz(float(m)) for m in mels], dtype=torch.float64)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> torch.Tensor:
    """(n_mels, n_fft//2+1) triangular Slaney-scale mel filterbank with Slaney normalization, equal to
    ``librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)`` (float64 math, float32 result)."""
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
    mel_f = _mel_frequencies(n_mels, 0.0, sr / 2)
    fdiff = mel_f[1:] - mel_f[:-1]
    ramps = mel_f[:, None] - freqs[None, :]
    fb = torch.zeros(n_mels, n_fft // 2 + 1, dtype=torch.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        fb[i] = torch.clamp(torch.minimum(lower, upper), min=0)
        # slaney normalization
        enorm = 2.0 / (mel_f[i + 2] - mel_f[i])
        fb[i] *= enorm
    return fb.float()


_CACHED_FILTERS: dict[tuple[int, str], torch.Tensor] = {}


def whisper_fbank(waveform: torch.Tensor, n_mels: int = 128) -> torch.Tensor:
    """Whisper-style log-mel spectrogram: (samples,) → (T, n_mels).

    Matches ``lhotse.features.WhisperFbank(WhisperFbankConfig(num_filters=128))``:
    Slaney mel filters, and zero frames appended up to ``(samples + hop // 2) // hop`` frames.
    """
    # Reflect padding in torch.stft needs more than half a window.
    if waveform.shape[-1] <= N_FFT // 2:
        raise ValueError(f"audio must contain at least {N_FFT // 2 + 1} samples at {SAMPLE_RATE} Hz")
    key = (n_mels, waveform.device.type)
    if key not in _CACHED_FILTERS:
        _CACHED_FILTERS[key] = _mel_filterbank(SAMPLE_RATE, N_FFT, n_mels).to(waveform.device)
    filters = _CACHED_FILTERS[key]
    window = torch.hann_window(N_FFT, device=waveform.device)
    stft = torch.stft(waveform, N_FFT, HOP_LENGTH, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs() ** 2
    mel_spec = filters @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    frames = (waveform.shape[-1] + HOP_LENGTH // 2) // HOP_LENGTH
    if frames > log_spec.shape[1]:
        log_spec = F.pad(log_spec, (0, frames - log_spec.shape[1]))
    return log_spec.T


def load_audio(source: str | Path | torch.Tensor, sample_rate: int | None = None) -> torch.Tensor:
    """Load audio from a file path or accept a tensor, return 16 kHz mono waveform."""
    if isinstance(source, torch.Tensor):
        if source.ndim not in (1, 2) or (source.ndim == 2 and not source.shape[0]):
            raise ValueError("waveform must have shape (samples,) or (channels, samples)")
        waveform = source.float()
        sr = SAMPLE_RATE if sample_rate is None else sample_rate
    else:
        import torchaudio
        waveform, sr = torchaudio.load(str(source))
    if waveform.ndim == 2:
        waveform = waveform.mean(0)
    if sr != SAMPLE_RATE:
        import torchaudio.functional as AF
        waveform = AF.resample(waveform, sr, SAMPLE_RATE)
    return waveform


# ── encoder and projector ───────────────────────────────────────────────────────


def aut_output_lengths(feature_lens: torch.Tensor) -> torch.Tensor:
    leave = feature_lens % 100
    frames = (leave - 1) // 2 + 1
    return ((frames - 1) // 2 + 1 - 1) // 2 + 1 + (feature_lens // 100) * 13


def encode_window(encoder: nn.Module, features: torch.Tensor,
                  feature_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, T, 128) mel + lengths -> (B, T', D) ``ln_post`` outputs and frame lengths, with the official window
    attention (``n_window_infer`` mel frames)."""
    feature_lens = feature_lens.long()
    window = encoder.n_window * 2
    flat = torch.cat([features[row, : int(n)] for row, n in enumerate(feature_lens)], 0).T
    aftercnn_lens = aut_output_lengths(feature_lens)
    chunk_num = torch.ceil(feature_lens / window).long()
    chunk_lengths = torch.full((int(chunk_num.sum()),), window, dtype=torch.long, device=feature_lens.device)
    tail = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
    chunk_lengths[tail] = feature_lens % window
    chunk_lengths[chunk_lengths == 0] = window
    chunks = flat.T.split(chunk_lengths.tolist(), dim=0)
    padded = pad_sequence(chunks, batch_first=True).transpose(1, 2).unsqueeze(1)
    lens_after_cnn = aut_output_lengths(chunk_lengths)
    valid = pad_sequence(
        [torch.ones(int(n), dtype=torch.bool, device=padded.device) for n in lens_after_cnn], batch_first=True)
    embeds = []
    for part in padded.split(encoder.conv_chunksize, dim=0):
        part = F.gelu(encoder.conv2d1(part))
        part = F.gelu(encoder.conv2d2(part))
        embeds.append(F.gelu(encoder.conv2d3(part)))
    embed = torch.cat(embeds, 0)
    b, c, f, t = embed.size()
    embed = encoder.conv_out(embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
    embed = embed + encoder.positional_embedding.positional_embedding[: embed.shape[1]].unsqueeze(0).to(embed.dtype)
    hidden = embed[valid]
    window_after_cnn = valid.shape[-1] * (encoder.n_window_infer // window)
    segments: list[int] = []
    for n in aftercnn_lens.tolist():
        segments += [window_after_cnn] * (n // window_after_cnn)
        if n % window_after_cnn:
            segments.append(n % window_after_cnn)
    # Older Qwen3-Omni layers take an explicit mask. Newer layers split
    # attention by cu_seqlens internally, so passing both masks is invalid.
    layer_kwargs = {}
    if "attention_mask" in inspect.signature(encoder.layers[0].forward).parameters:
        segment_ids = torch.repeat_interleave(torch.arange(len(segments), device=hidden.device),
                                              torch.tensor(segments, device=hidden.device))
        same = segment_ids[:, None] == segment_ids[None, :]
        mask = torch.zeros(same.shape, dtype=hidden.dtype, device=hidden.device)
        mask = mask.masked_fill(~same, torch.finfo(hidden.dtype).min)[None, None]
        layer_kwargs["attention_mask"] = mask
    cu_seqlens = F.pad(torch.tensor(segments, device=hidden.device).cumsum(0, dtype=torch.int32), (1, 0))
    for layer in encoder.layers:
        hidden = layer(hidden, cu_seqlens, **layer_kwargs)[0]
    hidden = encoder.ln_post(hidden)
    return pad_sequence(hidden.split(aftercnn_lens.tolist(), dim=0), batch_first=True), aftercnn_lens


class SwooshR(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.logaddexp(torch.zeros_like(x), x - 1) - 0.08 * x - 0.313261687


class EncoderProjector(nn.Module):
    def __init__(self, encoder_dim: int, llm_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder_dim, llm_dim), SwooshR(),
                                  nn.Linear(llm_dim, llm_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ── model ───────────────────────────────────────────────────────────────────────


class EmoSpectraLLM(PreTrainedModel):
    """EmoSpectra encoder (fp32) -> projector -> Qwen3-1.7B."""

    config_class = EmoSpectraLLMConfig
    supports_gradient_checkpointing = False
    _keep_in_fp32_modules_strict = ["encoder"]  # keep the encoder in FP32 for inference
    _tied_weights_keys = {"llm.lm_head.weight": "llm.model.embed_tokens.weight"}

    def __init__(self, config: EmoSpectraLLMConfig) -> None:
        super().__init__(config)
        enc_cfg = Qwen3OmniMoeAudioEncoderConfig(
            d_model=config.encoder_d_model, encoder_layers=config.encoder_layers,
            encoder_attention_heads=config.encoder_attention_heads, encoder_ffn_dim=config.encoder_ffn_dim,
            n_window=config.encoder_n_window, n_window_infer=config.encoder_n_window_infer,
            conv_chunksize=config.encoder_conv_chunksize, num_mel_bins=config.encoder_num_mel_bins,
            max_source_positions=config.encoder_max_source_positions, output_dim=config.encoder_output_dim,
            downsample_hidden_size=config.encoder_downsample_hidden_size,
        )
        enc_cfg._attn_implementation = "sdpa"
        self.encoder = Qwen3OmniMoeAudioEncoder(enc_cfg)
        self.encoder.proj1 = nn.Identity()  # the ASR output projection is not used
        self.encoder.act = nn.Identity()
        self.encoder.proj2 = nn.Identity()
        llm_cfg = Qwen3Config(**config.llm_config)
        llm_cfg._attn_implementation = "sdpa"
        self.llm = Qwen3ForCausalLM(llm_cfg)
        self.projector = EncoderProjector(config.encoder_d_model, llm_cfg.hidden_size, config.projector_dropout)
        self.prompt_embedding = nn.Embedding(config.num_prompt_tokens, llm_cfg.hidden_size)
        self._tokenizer = None
        self._tokenizer_source: tuple[str, str] | None = None
        self._tokenizer_kwargs: dict[str, Any] = {}
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:  # weights always come from the checkpoint
        pass

    def get_input_embeddings(self) -> nn.Module:
        return self.llm.get_input_embeddings()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, *args: Any, **kwargs: Any) -> "EmoSpectraLLM":
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        model._tokenizer_source = (str(pretrained_model_name_or_path), kwargs.get("subfolder") or "")
        hub = ("revision", "token", "cache_dir", "local_files_only")
        model._tokenizer_kwargs = {k: kwargs[k] for k in hub if kwargs.get(k) is not None}
        return model

    # ── tokenizer and prompts ───────────────────────────────────────

    def _ensure_tokenizer(self) -> None:
        if self._tokenizer is not None:
            return
        from transformers import AutoTokenizer
        path, subfolder = self._tokenizer_source or (self.config._name_or_path, "")
        tokenizer = AutoTokenizer.from_pretrained(
            path, config=self.config, subfolder=subfolder, fix_mistral_regex=False, **self._tokenizer_kwargs,
        )
        ids = [tokenizer.encode(t, add_special_tokens=False) for t in SPECIAL_TOKENS]
        if any(len(i) != 1 for i in ids):
            raise ValueError(f"special tokens are not single tokens: {dict(zip(SPECIAL_TOKENS, ids))}")
        self._tokenizer = tokenizer
        self._speech_id = ids[0][0]
        self._prompt_token_ids = tuple(tokenizer.convert_tokens_to_ids(t) for t in PROMPT_EMBEDDING_TOKENS)
        self._eos_id = self._single_id(ANSWER_SUFFIX)
        self._candidates = {"ser": self._first_tokens([SER_WORDS[e] for e in EMO7]),
                            "sei": self._first_tokens([SEI_WORDS[i] for i in INT3])}

    def _encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def _single_id(self, token: str) -> int:
        ids = self._encode(token)
        if len(ids) != 1:
            raise ValueError(f"{token!r} is not a single token: {ids}")
        return int(ids[0])

    def _first_tokens(self, words: list[str]) -> list[int]:
        ids = [self._encode(w)[0] for w in words]
        if len(set(ids)) != len(ids):
            raise ValueError(f"candidate answers share a first token: {dict(zip(words, ids))}")
        return ids

    def prompt_ids(self, frames: int, task: str, answer_prefix: str = "") -> tuple[list[int], int]:
        """Token ids of one prompt (``frames`` speech slots, then ``answer_prefix`` after the assistant turn start)
        and the index of its first speech slot."""
        self._ensure_tokenizer()
        head = self._encode(PREFIX_HEAD)
        branch = self._encode(BRANCH_PROMPT.format(question=PROMPTS[task],
                                                   assistant_prefix=self.config.assistant_prefix))
        answer = self._encode(answer_prefix) if answer_prefix else []
        return head + [self._speech_id] * frames + self._encode(END_SPEECH_TOKEN) + branch + answer, len(head)

    # ── forward pieces ──────────────────────────────────────────────

    def features(self, audio: str | Path | torch.Tensor | list, sample_rate: int | None = None) -> list[torch.Tensor]:
        inputs = audio if isinstance(audio, list) else [audio]
        if not inputs:
            raise ValueError("empty audio list")
        device = self.encoder.conv2d1.weight.device
        limit = int(self.config.max_seconds * SAMPLE_RATE)
        features = []
        for src in inputs:
            wave = load_audio(src, sample_rate)
            if len(wave) > limit:
                warnings.warn(f"Only the first {self.config.max_seconds:g} seconds of this clip are used. "
                              "Split longer recordings before inference.", stacklevel=3)
            features.append(whisper_fbank(wave[:limit].to(device), self.config.encoder_num_mel_bins))
        return features

    def encode_speech(self, features_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """Fbank per clip -> projected speech embeddings per clip, (frames, hidden). The encoder output is rounded
        to bf16 before the projector."""
        rows: list[torch.Tensor] = []
        dtype = self.encoder.conv2d1.weight.dtype
        for start in range(0, len(features_list), CHUNK):
            part = features_list[start:start + CHUNK]
            lens = torch.tensor([f.shape[0] for f in part], device=part[0].device)
            out, out_lens = encode_window(self.encoder, pad_sequence(part, batch_first=True).to(dtype), lens)
            rows += [out[i, : int(n)] for i, n in enumerate(out_lens)]
        proj_dtype = self.projector.proj[1].weight.dtype
        return [self.projector(r.to(torch.bfloat16).to(proj_dtype)) for r in rows]

    def prompt_embeds(self, features_list: list[torch.Tensor], task: str,
                      answer_prefix: str = "") -> list[torch.Tensor]:
        """(L_i, hidden) prompt embeddings per clip for ``task`` (asr / ser / sei / sec), ending with
        ``answer_prefix``."""
        self._ensure_tokenizer()
        pieces = []
        embed_tokens = self.llm.get_input_embeddings()
        for speech in self.encode_speech(features_list):
            ids, first = self.prompt_ids(int(speech.shape[0]), task, answer_prefix)
            ids = torch.tensor(ids, device=speech.device)
            embeds = embed_tokens(ids)
            for row, token_id in enumerate(self._prompt_token_ids):
                embeds = torch.where((ids == token_id)[:, None], self.prompt_embedding.weight[row].to(embeds.dtype),
                                     embeds)
            embeds = embeds.clone()
            embeds[first:first + speech.shape[0]] = speech.to(embeds.dtype)
            pieces.append(embeds)
        return pieces

    def first_token_logprobs(self, features_list: list[torch.Tensor], task: str) -> torch.Tensor:
        """log p of the first answer token over the vocabulary at the end of each prompt: (B, V) fp32."""
        pieces = self.prompt_embeds(features_list, task)
        lens = torch.tensor([p.shape[0] for p in pieces], device=pieces[0].device)
        embeds = pad_sequence(pieces, batch_first=True)  # right padding
        mask = (torch.arange(embeds.shape[1], device=lens.device)[None, :] < lens[:, None]).long()
        hidden = self.llm.model(inputs_embeds=embeds, attention_mask=mask, use_cache=False).last_hidden_state
        last = hidden[torch.arange(hidden.shape[0], device=hidden.device), lens - 1]
        return torch.log_softmax(self.llm.lm_head(last).float(), dim=-1)

    def generate_text(self, features_list: list[torch.Tensor], task: str, max_new_tokens: int | None = None,
                      answer_prefix: str = "") -> list[tuple[str, bool]]:
        """Greedy answer per clip -> (text, hit_eos); the text starts with ``answer_prefix``."""
        pieces = self.prompt_embeds(features_list, task, answer_prefix)
        prefix_ids = self._encode(answer_prefix) if answer_prefix else []
        width = max(p.shape[0] for p in pieces)
        embeds = pieces[0].new_zeros((len(pieces), width, pieces[0].shape[-1]))
        mask = torch.zeros((len(pieces), width), dtype=torch.long, device=embeds.device)
        for b, p in enumerate(pieces):  # left padding
            embeds[b, width - p.shape[0]:] = p
            mask[b, width - p.shape[0]:] = 1
        generated = self.llm.generate(
            inputs_embeds=embeds, attention_mask=mask, do_sample=False,
            max_new_tokens=max_new_tokens or MAX_NEW_TOKENS[task], eos_token_id=self._eos_id,
            pad_token_id=int(self._tokenizer.pad_token_id), top_p=None, top_k=None, temperature=None,
        )
        results = []
        for row in generated.tolist():
            hit = self._eos_id in row
            tokens = row[: row.index(self._eos_id)] if hit else row
            results.append((self._tokenizer.decode(prefix_ids + tokens, skip_special_tokens=True).strip(), hit))
        return results

    def forward(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("use model.transcribe(), model.predict() or model.describe()")

    # ── high-level API ──────────────────────────────────────────────

    @torch.no_grad()
    def transcribe(self, audio: str | Path | torch.Tensor | list, *, sample_rate: int | None = None,
                   max_new_tokens: int = MAX_NEW_TOKENS["asr"]) -> str | list[str]:
        """Transcript of file path(s) or waveform(s) (first 30 s of each)."""
        texts = [t for t, _ in self.generate_text(self.features(audio, sample_rate), "asr", max_new_tokens)]
        return texts if isinstance(audio, list) else texts[0]

    @torch.no_grad()
    def describe(self, audio: str | Path | torch.Tensor | list, *, sample_rate: int | None = None,
                 max_new_tokens: int = MAX_NEW_TOKENS["sec"], language: str | None = None) -> str | list[str]:
        """Emotion description of file path(s) or waveform(s). ``language`` ("zh" / "en") gives a description in
        that language, starting with "说话人" / "The speaker". With None (default) the model chooses the language."""
        texts = [t for t, _ in self.generate_text(self.features(audio, sample_rate), "sec", max_new_tokens,
                                                  sec_answer_prefix(language))]
        return texts if isinstance(audio, list) else texts[0]

    @torch.no_grad()
    def predict(self, audio: str | Path | torch.Tensor | list, *, sample_rate: int | None = None,
                with_intensity: bool = False) -> dict[str, Any] | list[dict[str, Any]]:
        """Emotion category (and intensity) of file path(s) or waveform(s): ``label``, ``confidence``, ``scores``
        (and ``intensity``, ``intensity_probs``), probabilities over the candidates' first answer tokens."""
        feats = self.features(audio, sample_rate)
        self._ensure_tokenizer()
        ser = self.first_token_logprobs(feats, "ser")[:, self._candidates["ser"]].softmax(-1).cpu()
        sei = self.first_token_logprobs(feats, "sei")[:, self._candidates["sei"]].softmax(-1).cpu() \
            if with_intensity else None
        results = []
        for i in range(len(feats)):
            best = int(ser[i].argmax())
            rec: dict[str, Any] = {"label": EMO7[best], "confidence": round(float(ser[i, best]), 4),
                                   "scores": {e: round(float(ser[i, j]), 4) for j, e in enumerate(EMO7)}}
            if sei is not None:
                rec["intensity"] = INT3[int(sei[i].argmax())]
                rec["intensity_probs"] = {s: round(float(sei[i, j]), 4) for j, s in enumerate(INT3)}
            results.append(rec)
        return results if isinstance(audio, list) else results[0]
