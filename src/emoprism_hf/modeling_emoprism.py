"""EmoPrism: Emotion Speech Language Model.

A multimodal model for speech emotion recognition (SER), emotion intensity
estimation (SEI), and speech emotion captioning (SEC). Architecture:
Audio Transformer (AuT) encoder → projector → Qwen3-4B LLM → task heads.

Usage::

    import torch
    from transformers import AutoModel
    model = AutoModel.from_pretrained(
        "WaterDropjack/EmoPrism-EmoSpectra", subfolder="EmoPrism-4B",
        trust_remote_code=True, dtype=torch.bfloat16,
    ).cuda().eval()

    result = model.predict("audio.wav")
    # {"label": "happy", "confidence": 0.87,
    #  "scores": {"neutral": 0.05, "happy": 0.87, ...}}

    result = model.predict("audio.wav", with_intensity=True)
    # adds "intensity", "intensity_probs", "intensity_confidence"

    text = model.describe("audio.wav", language="en")
    # "The speaker sounds happy and energetic, ..."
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
from torch.nn.attention.flex_attention import BlockMask, create_block_mask
from torch.nn.utils.rnn import pad_sequence
from transformers import PretrainedConfig, PreTrainedModel
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
)


# ── config ──────────────────────────────────────────────────────────────────────


class EmoPrismConfig(PretrainedConfig):
    """Configuration for :class:`EmoPrismForEmotionRecognition`.

    Stores the full architecture so the model can be rebuilt from ``config.json``
    alone — no external encoder config or LLM path needed.
    """

    model_type = "emoprism"

    def __init__(
        self,
        # AuT encoder
        encoder_d_model: int = 1280,
        encoder_layers: int = 32,
        encoder_attention_heads: int = 20,
        encoder_ffn_dim: int = 5120,
        encoder_n_window: int = 50,
        encoder_conv_chunksize: int = 500,
        encoder_num_mel_bins: int = 128,
        encoder_max_source_positions: int = 1500,
        encoder_output_dim: int = 2048,
        encoder_downsample_hidden_size: int = 480,
        # LLM (Qwen3-4B)
        vocab_size: int = 151936,
        hidden_size: int = 2560,
        intermediate_size: int = 9728,
        num_hidden_layers: int = 36,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        max_position_embeddings: int = 262144,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 5_000_000,
        hidden_act: str = "silu",
        # projector
        projector_dropout: float = 0.1,
        # heads
        choice_slots: int = 64,
        score_slots: int = 10,
        # labels
        emotions: list[str] | None = None,
        emotion_labels: dict[str, str] | None = None,
        intensities: list[str] | None = None,
        intensity_labels: dict[str, str] | None = None,
        # special tokens
        num_prompt_tokens: int = 4,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.encoder_d_model = encoder_d_model
        self.encoder_layers = encoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.encoder_n_window = encoder_n_window
        self.encoder_conv_chunksize = encoder_conv_chunksize
        self.encoder_num_mel_bins = encoder_num_mel_bins
        self.encoder_max_source_positions = encoder_max_source_positions
        self.encoder_output_dim = encoder_output_dim
        self.encoder_downsample_hidden_size = encoder_downsample_hidden_size
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.hidden_act = hidden_act
        self.projector_dropout = projector_dropout
        self.choice_slots = choice_slots
        self.score_slots = score_slots
        self.emotions = emotions or [
            "Neutral", "Happy", "Sad", "Angry", "Surprise", "Fear", "Disgust",
        ]
        self.emotion_labels = emotion_labels or {
            "Neutral": "neutral", "Happy": "happy", "Sad": "sad",
            "Angry": "angry", "Surprise": "surprised",
            "Fear": "fearful", "Disgust": "disgusted",
        }
        self.intensities = intensities or ["low", "mid", "high"]
        self.intensity_labels = intensity_labels or {
            "low": "low", "mid": "medium", "high": "high",
        }
        self.num_prompt_tokens = num_prompt_tokens

# ── constants ───────────────────────────────────────────────────────────────────

DEFAULT_SPEECH_TOKEN = "<speech>"
START_TEXT_TOKEN = "<start_text>"
END_TEXT_TOKEN = "<end_text>"
START_SPEECH_TOKEN = "<start_speech>"
END_SPEECH_TOKEN = "<end_speech>"
SPECIAL_TOKENS = (
    DEFAULT_SPEECH_TOKEN, START_TEXT_TOKEN, END_TEXT_TOKEN,
    START_SPEECH_TOKEN, END_SPEECH_TOKEN,
)
PROMPT_EMBEDDING_TOKENS = (
    START_TEXT_TOKEN, END_TEXT_TOKEN, START_SPEECH_TOKEN, END_SPEECH_TOKEN,
)

SER_PROMPT = (
    "Which emotion does the speaker express? Answer with the option number.\n"
    "{options}"
)
SEI_PROMPT = (
    "How intense is the speaker's emotion? Answer with the level number.\n"
    "{options}"
)
SEC_PROMPT = "Describe the speaker's emotion."
# Prefill the opening of the answer without changing the instruction.
SEC_ANSWER_PREFIXES = {"zh": "说话人", "en": "The speaker"}


def sec_answer_prefix(language: str | None) -> str:
    """Answer opening for ``language`` ("zh", "en"); "" for None (language not controlled)."""
    if language is None:
        return ""
    if language not in SEC_ANSWER_PREFIXES:
        raise ValueError(f"language must be one of {sorted(SEC_ANSWER_PREFIXES)} or None, got {language!r}")
    return SEC_ANSWER_PREFIXES[language]

PREFIX_HEAD = "<|im_start|>user\n" + START_SPEECH_TOKEN
BRANCH_PROMPT = "\n{question}<|im_end|>\n<|im_start|>assistant\n"
ANSWER_SUFFIX = "<|im_end|>"

EMO7 = ("neutral", "happy", "sad", "angry", "surprise", "fear", "disgust")
INT3 = ("low", "mid", "high")

SAMPLE_RATE = 16_000
N_FFT = 400
HOP_LENGTH = 160

# ── audio preprocessing ─────────────────────────────────────────────────────────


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


_CACHED_FILTERS: dict[tuple[int, int], torch.Tensor] = {}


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
        _CACHED_FILTERS[key] = _mel_filterbank(SAMPLE_RATE, N_FFT, n_mels).to(
            waveform.device
        )
    filters = _CACHED_FILTERS[key]
    window = torch.hann_window(N_FFT, device=waveform.device)
    stft = torch.stft(
        waveform, N_FFT, HOP_LENGTH, window=window, return_complex=True
    )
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


# ── SwooshR activation ──────────────────────────────────────────────────────────


class SwooshR(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.logaddexp(torch.zeros_like(x), x - 1) - 0.08 * x - 0.313261687


# ── projector ────────────────────────────────────────────────────────────────────


class EncoderProjector(nn.Module):
    def __init__(self, encoder_dim: int, llm_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(encoder_dim, llm_dim),
            SwooshR(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ── heads ────────────────────────────────────────────────────────────────────────


class JevHeads(nn.Module):
    def __init__(self, hidden: int, choice_slots: int = 64, score_slots: int = 10) -> None:
        super().__init__()
        self.choice = nn.Linear(hidden, choice_slots)
        self.noul = nn.Linear(hidden, 1)
        self.score = nn.Linear(hidden, score_slots)


def masked_log_probs(logits: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    valid = torch.arange(logits.shape[1], device=sizes.device)[None, :] < sizes[:, None]
    return logits.float().masked_fill(~valid, float("-inf")).log_softmax(-1)


def jev_confidence(probs: torch.Tensor) -> torch.Tensor:
    n = probs.shape[-1]
    return (n * probs.max(-1).values - 1) / (n - 1)


def expected_score(probs: torch.Tensor) -> torch.Tensor:
    n = probs.shape[-1]
    grid = torch.arange(n, device=probs.device, dtype=probs.dtype)
    return (probs * grid).sum(-1)


# ── AuT utilities ───────────────────────────────────────────────────────────────


def aut_output_lengths(feature_lens: torch.Tensor) -> torch.Tensor:
    leave = feature_lens % 100
    frames = (leave - 1) // 2 + 1
    return ((frames - 1) // 2 + 1 - 1) // 2 + 1 + (feature_lens // 100) * 13


def encode_aut(
    encoder: nn.Module, features: torch.Tensor, feature_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched AuT forward (utterance scope): (B, T, 128) → (B, T', 1280) + lengths."""
    feature_lens = feature_lens.long()
    window = encoder.n_window * 2
    flat = torch.cat([features[r, :int(n)] for r, n in enumerate(feature_lens)], 0).T
    aftercnn_lens = aut_output_lengths(feature_lens)
    chunk_num = torch.ceil(feature_lens / window).long()
    chunk_lengths = torch.full(
        (int(chunk_num.sum()),), window, dtype=torch.long, device=feature_lens.device,
    )
    tail = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
    chunk_lengths[tail] = feature_lens % window
    chunk_lengths[chunk_lengths == 0] = window
    chunks = flat.T.split(chunk_lengths.tolist(), dim=0)
    padded = pad_sequence(chunks, batch_first=True).transpose(1, 2).unsqueeze(1)
    lens_after_cnn = aut_output_lengths(chunk_lengths)
    valid = pad_sequence(
        [torch.ones(int(n), dtype=torch.bool, device=padded.device) for n in lens_after_cnn],
        batch_first=True,
    )
    embeds = []
    for part in padded.split(encoder.conv_chunksize, dim=0):
        part = F.gelu(encoder.conv2d1(part))
        part = F.gelu(encoder.conv2d2(part))
        embeds.append(F.gelu(encoder.conv2d3(part)))
    embed = torch.cat(embeds, 0)
    b, c, f, t = embed.size()
    embed = encoder.conv_out(embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
    embed = embed + encoder.positional_embedding.positional_embedding[:embed.shape[1]].unsqueeze(0).to(embed.dtype)
    hidden = embed[valid]
    segments = aftercnn_lens.tolist()
    # Older Qwen3-Omni layers take an explicit mask. Newer layers split
    # attention by cu_seqlens internally, so passing both masks is invalid.
    layer_kwargs = {}
    if "attention_mask" in inspect.signature(encoder.layers[0].forward).parameters:
        segment_ids = torch.repeat_interleave(
            torch.arange(len(segments), device=hidden.device),
            torch.tensor(segments, device=hidden.device),
        )
        same = segment_ids[:, None] == segment_ids[None, :]
        mask = torch.zeros(same.shape, dtype=hidden.dtype, device=hidden.device)
        mask = mask.masked_fill(~same, torch.finfo(hidden.dtype).min)[None, None]
        layer_kwargs["attention_mask"] = mask
    cu_seqlens = F.pad(
        torch.tensor(segments, device=hidden.device).cumsum(0, dtype=torch.int32), (1, 0),
    )
    for layer in encoder.layers:
        hidden = layer(hidden, cu_seqlens, **layer_kwargs)[0]
    hidden = encoder.ln_post(hidden)
    rows = hidden.split(segments, dim=0)
    return pad_sequence(rows, batch_first=True), aftercnn_lens


# ── packing (inference only) ────────────────────────────────────────────────────


def _options(texts: list[str]) -> str:
    return "\n".join(f"{i}. {t}" for i, t in enumerate(texts))


def tree_dense_mask(doc_ids: torch.Tensor, branch_ids: torch.Tensor) -> torch.Tensor:
    """(L, L) bool, True = query may attend key: same clip, causal, key in the shared prefix or the query's branch."""
    q = torch.arange(doc_ids.shape[0], device=doc_ids.device)
    same_doc = doc_ids[:, None] == doc_ids[None, :]
    causal = q[None, :] <= q[:, None]
    visible = (branch_ids[None, :] == 0) | (branch_ids[None, :] == branch_ids[:, None])
    return same_doc & causal & visible


def tree_block_mask(doc_ids: torch.Tensor, branch_ids: torch.Tensor) -> BlockMask:
    """FlexAttention form of :func:`tree_dense_mask`. Blocks between different clips are skipped, so a packed batch
    costs about the sum of its clips' squared lengths instead of the square of the total length."""

    def mask_mod(b, h, q, kv):  # noqa: ANN001 - flex signature
        same_doc = doc_ids[q] == doc_ids[kv]
        visible = (branch_ids[kv] == 0) | (branch_ids[kv] == branch_ids[q])
        return same_doc & (kv <= q) & visible

    length = int(doc_ids.shape[0])
    return create_block_mask(mask_mod, B=None, H=None, Q_LEN=length, KV_LEN=length, device=doc_ids.device)


ATTENTION = ("auto", "sdpa", "flex")


def resolve_attention(attention: str, clips: int, device: torch.device) -> str:
    """``auto``: dense SDPA for one clip, block-sparse FlexAttention for a batch on CUDA."""
    if attention not in ATTENTION:
        raise ValueError(f"attention must be one of {ATTENTION}, got {attention!r}")
    if attention == "auto":
        return "flex" if clips > 1 and device.type == "cuda" else "sdpa"
    return attention


# ── model ────────────────────────────────────────────────────────────────────────


def llm_config(config: EmoPrismConfig) -> PretrainedConfig:
    """Qwen3 config of the language model inside EmoPrism.
    ``lm_head`` is stored apart from the input embedding, so the embeddings are not tied."""
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        max_position_embeddings=config.max_position_embeddings,
        rms_norm_eps=config.rms_norm_eps,
        rope_theta=config.rope_theta,
        hidden_act=config.hidden_act,
        tie_word_embeddings=False,
        attn_implementation="sdpa",
    )


class EmoPrismForEmotionRecognition(PreTrainedModel):
    """EmoPrism: speech emotion understanding via AuT + Qwen3-4B + JevHeads.

    Supports three tasks:
      - **SER** (Speech Emotion Recognition): 7-class emotion classification
      - **SEI** (Speech Emotion Intensity): 3-level intensity estimation
      - **SEC** (Speech Emotion Captioning): free-text emotion description
    """

    config_class = EmoPrismConfig
    supports_gradient_checkpointing = False

    def __init__(self, config: EmoPrismConfig) -> None:
        super().__init__(config)

        # ── AuT encoder ─────────────────────────────────────────────
        enc_cfg = Qwen3OmniMoeAudioEncoderConfig(
            d_model=config.encoder_d_model,
            encoder_layers=config.encoder_layers,
            encoder_attention_heads=config.encoder_attention_heads,
            encoder_ffn_dim=config.encoder_ffn_dim,
            n_window=config.encoder_n_window,
            conv_chunksize=config.encoder_conv_chunksize,
            num_mel_bins=config.encoder_num_mel_bins,
            max_source_positions=config.encoder_max_source_positions,
            output_dim=config.encoder_output_dim,
            downsample_hidden_size=config.encoder_downsample_hidden_size,
        )
        enc_cfg._attn_implementation = "sdpa"
        self.encoder = Qwen3OmniMoeAudioEncoder(enc_cfg)
        self.encoder.proj1 = nn.Identity()
        self.encoder.act = nn.Identity()
        self.encoder.proj2 = nn.Identity()

        # ── projector ───────────────────────────────────────────────
        self.encoder_projector = EncoderProjector(
            config.encoder_d_model, config.hidden_size, config.projector_dropout,
        )

        # ── LLM ─────────────────────────────────────────────────────
        from transformers import Qwen3ForCausalLM

        self.llm = Qwen3ForCausalLM(llm_config(config))

        # ── heads ───────────────────────────────────────────────────
        self.heads = JevHeads(config.hidden_size, config.choice_slots, config.score_slots)

        # ── prompt embedding ────────────────────────────────────────
        self.prompt_embedding = nn.Embedding(config.num_prompt_tokens, config.hidden_size)

        # ── tokenizer + prompt token ids (set after loading) ────────
        self._tokenizer = None
        self._tokenizer_kwargs: dict[str, Any] = {}
        self._prompt_token_ids: tuple[int, ...] = ()
        self._speech_id: int = -1
        self.post_init()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, *args: Any, **kwargs: Any):
        """Records where the weights came from, so the tokenizer loads from the same place (also a Hub subfolder,
        e.g. ``subfolder="EmoPrism-4B"``, which ``config.name_or_path`` does not keep)."""
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        hub = ("subfolder", "revision", "token", "cache_dir", "local_files_only")
        model._tokenizer_kwargs = {k: kwargs[k] for k in hub if kwargs.get(k) is not None}
        return model

    def _ensure_tokenizer(self) -> None:
        if self._tokenizer is not None:
            return
        from transformers import AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.name_or_path, config=self.config, fix_mistral_regex=False, **self._tokenizer_kwargs,
        )
        ids = self._tokenizer.encode(DEFAULT_SPEECH_TOKEN, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{DEFAULT_SPEECH_TOKEN!r} not a single token")
        self._speech_id = ids[0]
        self._prompt_token_ids = tuple(
            self._tokenizer.convert_tokens_to_ids(t) for t in PROMPT_EMBEDDING_TOKENS
        )

    def _encode(self, text: str) -> list[int]:
        self._ensure_tokenizer()
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    # ── forward components ──────────────────────────────────────────

    def _embed(
        self, input_ids: torch.Tensor, audio_positions: torch.Tensor, speech: torch.Tensor,
    ) -> torch.Tensor:
        embeds = self.llm.get_input_embeddings()(input_ids)
        embeds = embeds.index_put((audio_positions,), speech.to(embeds.dtype))
        for row, token_id in enumerate(self._prompt_token_ids):
            where = input_ids == token_id
            embeds = torch.where(
                where[:, None], self.prompt_embedding.weight[row].to(embeds.dtype), embeds,
            )
        return embeds

    def _pack_decision(
        self, features_list: list[torch.Tensor], *, with_intensity: bool = False,
    ) -> dict[str, Any]:
        """Pack items for SER (+ optional SEI) decision readout."""
        self._ensure_tokenizer()
        cfg = self.config
        emotions = cfg.emotions
        intensities = cfg.intensities

        ser_text = SER_PROMPT.format(
            options=_options([cfg.emotion_labels[e] for e in emotions])
        )
        sei_text = SEI_PROMPT.format(
            options=_options([cfg.intensity_labels[i] for i in intensities])
        )
        ser_branch = self._encode(BRANCH_PROMPT.format(question=ser_text))
        sei_branch = self._encode(BRANCH_PROMPT.format(question=sei_text))
        prefix_head = self._encode(PREFIX_HEAD)
        prefix_tail = self._encode(END_SPEECH_TOKEN)

        all_ids: list[int] = []
        all_pos: list[int] = []
        all_doc: list[int] = []
        all_branch: list[int] = []
        audio_positions: list[int] = []
        choice_positions: list[int] = []
        score_positions: list[int] = []

        for doc, feats in enumerate(features_list):
            frames = int(aut_output_lengths(torch.tensor([feats.shape[0]]))[0])
            prefix = prefix_head + [self._speech_id] * frames + prefix_tail
            start = len(all_ids)
            audio_positions.extend(range(start + len(prefix_head), start + len(prefix_head) + frames))
            all_ids += prefix
            all_pos += list(range(len(prefix)))
            all_doc += [doc] * len(prefix)
            all_branch += [0] * len(prefix)
            # SER branch
            base = len(all_ids)
            all_ids += ser_branch
            all_pos += list(range(len(prefix), len(prefix) + len(ser_branch)))
            all_doc += [doc] * len(ser_branch)
            all_branch += [1] * len(ser_branch)
            choice_positions.append(base + len(ser_branch) - 1)
            # SEI branch
            if with_intensity:
                base = len(all_ids)
                all_ids += sei_branch
                all_pos += list(range(len(prefix), len(prefix) + len(sei_branch)))
                all_doc += [doc] * len(sei_branch)
                all_branch += [2] * len(sei_branch)
                score_positions.append(base + len(sei_branch) - 1)

        device = features_list[0].device
        return {
            "features": features_list,
            "input_ids": torch.tensor(all_ids, device=device),
            "position_ids": torch.tensor(all_pos, device=device),
            "doc_ids": torch.tensor(all_doc, device=device),
            "branch_ids": torch.tensor(all_branch, device=device),
            "audio_positions": torch.tensor(audio_positions, device=device),
            "choice_positions": torch.tensor(choice_positions, device=device),
            "choice_sizes": torch.full((len(choice_positions),), len(self.config.emotions), dtype=torch.long, device=device),
            "score_positions": torch.tensor(score_positions, device=device),
            "score_sizes": torch.full((len(score_positions),), len(self.config.intensities), dtype=torch.long, device=device),
        }

    def _encode_speech(
        self, features_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fbank features list → (speech_flat, frame_lens).

        ``speech_flat`` is the projected embeddings for all valid frames concatenated;
        ``frame_lens`` gives the per-item count so callers can split or index.
        """
        padded = pad_sequence(features_list, batch_first=True)
        feat_lens = torch.tensor(
            [f.shape[0] for f in features_list], device=padded.device,
        )
        enc_dtype = self.encoder.conv2d1.weight.dtype
        frames, frame_lens = encode_aut(self.encoder, padded.to(enc_dtype), feat_lens)
        valid = (
            torch.arange(frames.shape[1], device=frames.device)[None, :]
            < frame_lens[:, None]
        )
        return self.encoder_projector(frames[valid]), frame_lens

    def _readout(
        self,
        hidden: torch.Tensor,
        packed: dict[str, Any],
        *,
        with_intensity: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Read SER/SEI probabilities from LLM hidden states."""
        cfg = self.config
        choice_lp = masked_log_probs(
            self.heads.choice(hidden[packed["choice_positions"]]),
            packed["choice_sizes"],
        )
        ser_probs = choice_lp[:, : len(cfg.emotions)].exp().float()
        sei_probs = None
        if with_intensity and packed["score_positions"].numel():
            score_lp = masked_log_probs(
                self.heads.score(hidden[packed["score_positions"]]),
                packed["score_sizes"],
            )
            sei_probs = score_lp[:, : len(cfg.intensities)].exp().float()
        return ser_probs, sei_probs

    def _forward_decision(
        self,
        features_list: list[torch.Tensor],
        *,
        with_intensity: bool = False,
        attention: str = "auto",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fbank features → (ser_probs [N,7], sei_probs [N,3] | None), all clips in one packed sequence.

        ``attention`` (see :func:`resolve_attention`) selects how the tree mask is applied; both forms compute the
        same attention.
        """
        packed = self._pack_decision(features_list, with_intensity=with_intensity)
        speech_flat, _ = self._encode_speech(features_list)
        embeds = self._embed(
            packed["input_ids"], packed["audio_positions"], speech_flat,
        )
        attention = resolve_attention(attention, len(features_list), embeds.device)
        if attention == "flex":
            mask = tree_block_mask(packed["doc_ids"], packed["branch_ids"])
            self.llm.set_attn_implementation("flex_attention")
            try:
                out = self.llm.model(
                    inputs_embeds=embeds[None],
                    position_ids=packed["position_ids"][None],
                    attention_mask=mask,
                    use_cache=False,
                )
            finally:
                self.llm.set_attn_implementation("sdpa")
        else:
            mask = tree_dense_mask(packed["doc_ids"], packed["branch_ids"])
            out = self.llm.model(
                inputs_embeds=embeds[None],
                position_ids=packed["position_ids"][None],
                attention_mask=mask[None, None],
                use_cache=False,
            )
        hidden = out.last_hidden_state[0]
        return self._readout(hidden, packed, with_intensity=with_intensity)

    def _format_results(
        self,
        ser_probs: torch.Tensor,
        sei_probs: torch.Tensor | None,
        n: int,
    ) -> list[dict[str, Any]]:
        """Format probability tensors into result dicts."""
        # Output names are EMO7 / INT3, the same as scripts/predict/batch_predict.py;
        # cfg.*_labels are prompt wording only.
        ser_cpu = ser_probs.float().cpu()
        sei_cpu = sei_probs.float().cpu() if sei_probs is not None else None
        results: list[dict[str, Any]] = []
        for i in range(n):
            p = ser_cpu[i]
            best = int(p.argmax())
            rec: dict[str, Any] = {
                "label": EMO7[best],
                "confidence": round(float(p[best]), 4),
                "scores": {EMO7[j]: round(float(p[j]), 4) for j in range(len(EMO7))},
            }
            if sei_cpu is not None:
                ip = sei_cpu[i]
                ibest = int(ip.argmax())
                rec["intensity"] = INT3[ibest]
                rec["intensity_probs"] = {INT3[j]: round(float(ip[j]), 4) for j in range(len(INT3))}
                rec["intensity_confidence"] = round(float(jev_confidence(ip)), 4)
            results.append(rec)
        return results

    def sec_prompt_embeds(
        self, features_list: list[torch.Tensor], answer_prefixes: list[str] | None = None,
        questions: list[str] | None = None,
        language: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Left-padded (B, L, D) prompt embeddings + attention mask for SEC generation.

        Used by :class:`VLLMGenerator` and :meth:`describe_features`.

        ``answer_prefixes`` (one string per clip, may be empty) is appended after the assistant turn start,
        so generation continues from it; the caller prepends it to the generated text
        (:meth:`sec_answer_prefix_ids` gives the token ids to decode with).

        ``language`` ("zh" / "en") sets the answer prefix of every clip to :data:`SEC_ANSWER_PREFIXES`
        (unless ``answer_prefixes`` is given); ``questions`` (one string per clip) replaces the question (probing).
        """
        if answer_prefixes is not None:
            assert len(answer_prefixes) == len(features_list)
        elif language is not None:
            answer_prefixes = [sec_answer_prefix(language)] * len(features_list)
        if questions is not None:
            assert len(questions) == len(features_list)
        self._ensure_tokenizer()
        prefix_head = self._encode(PREFIX_HEAD)
        prefix_tail = self._encode(END_SPEECH_TOKEN)
        sec_default = self._encode(BRANCH_PROMPT.format(question=SEC_PROMPT))

        speech_flat, frame_lens = self._encode_speech(features_list)

        prompt_pieces: list[torch.Tensor] = []
        offset = 0
        for idx, feats in enumerate(features_list):
            n_frames = int(frame_lens[idx])
            prefix = prefix_head + [self._speech_id] * n_frames + prefix_tail
            sec_branch = self._encode(BRANCH_PROMPT.format(question=questions[idx])) if questions else sec_default
            tokens = prefix + sec_branch + (self._encode(answer_prefixes[idx]) if answer_prefixes and answer_prefixes[idx] else [])
            device = feats.device
            ids = torch.tensor(tokens, device=device)
            ap = torch.arange(
                len(prefix_head), len(prefix_head) + n_frames, device=device,
            )
            chunk = speech_flat[offset : offset + n_frames]
            offset += n_frames
            embeds = self._embed(ids, ap, chunk)
            prompt_pieces.append(embeds)

        length = max(p.shape[0] for p in prompt_pieces)
        device = prompt_pieces[0].device
        out = prompt_pieces[0].new_zeros(
            (len(prompt_pieces), length, prompt_pieces[0].shape[-1]),
        )
        mask = torch.zeros(
            (len(prompt_pieces), length), dtype=torch.long, device=device,
        )
        for i, p in enumerate(prompt_pieces):
            out[i, length - p.shape[0] :] = p
            mask[i, length - p.shape[0] :] = 1
        return out, mask

    def sec_answer_prefix_ids(self, language: str | None) -> list[int]:
        """Token ids of the answer prefix for ``language``, to decode together with the generated ids."""
        prefix = sec_answer_prefix(language)
        return self._encode(prefix) if prefix else []

    def forward(
        self,
        features: torch.Tensor | None = None,
        feature_lens: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError(
            "Use model.predict() or model.describe() for inference. "
            "Raw forward is not exposed in the HF interface."
        )

    # ── high-level API ──────────────────────────────────────────────

    def _features(self, audio: str | Path | torch.Tensor | list,
                  sample_rate: int | None = None) -> list[torch.Tensor]:
        inputs = audio if isinstance(audio, list) else [audio]
        if not inputs:
            raise ValueError("empty audio list")
        device = next(self.parameters()).device
        features = []
        for src in inputs:
            wave = load_audio(src, sample_rate)
            if len(wave) > 30 * SAMPLE_RATE:
                warnings.warn("EmoPrism processes the full clip. For recordings over 30 seconds, "
                              "split the audio into short utterances for separate predictions.", stacklevel=3)
            features.append(whisper_fbank(wave.to(device), self.config.encoder_num_mel_bins))
        return features

    @torch.no_grad()
    def predict(
        self,
        audio: str | Path | torch.Tensor | list,
        *,
        sample_rate: int | None = None,
        with_intensity: bool = False,
        attention: str = "auto",
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Predict emotion from audio file(s) or waveform(s).

        Args:
            audio: file path, waveform tensor, or a list of either.
            sample_rate: sample rate if ``audio`` is a waveform (default 16 kHz).
            with_intensity: also return intensity estimation.
            attention: ``"auto"`` (dense for one clip, FlexAttention for a batch on CUDA), ``"sdpa"`` or ``"flex"``.

        Returns:
            A dict (single input) or list of dicts with keys:
            ``label``, ``confidence``, ``scores`` (and ``intensity*`` if requested).
        """
        single = not isinstance(audio, list)
        features_list = self._features(audio, sample_rate)
        ser_probs, sei_probs = self._forward_decision(
            features_list, with_intensity=with_intensity, attention=attention,
        )
        results = self._format_results(ser_probs, sei_probs, len(features_list))
        return results[0] if single else results

    @torch.no_grad()
    def predict_features(
        self,
        features: torch.Tensor,
        feature_lens: torch.Tensor,
        *,
        with_intensity: bool = False,
        attention: str = "auto",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Predict from pre-computed fbank: (B, T, 128) → (ser_probs [B,7], sei_probs [B,3] | None)."""
        features_list = [
            features[i, : int(feature_lens[i])] for i in range(features.shape[0])
        ]
        return self._forward_decision(features_list, with_intensity=with_intensity, attention=attention)

    @torch.no_grad()
    def describe(
        self,
        audio: str | Path | torch.Tensor | list,
        *,
        sample_rate: int | None = None,
        max_new_tokens: int = 160,
        language: str | None = None,
    ) -> str | list[str]:
        """Generate a free-text emotion description.

        Args:
            audio: file path, waveform tensor, or a list of either.
            sample_rate: sample rate if ``audio`` is a waveform (default 16 kHz).
            max_new_tokens: maximum tokens to generate.
            language: ``"zh"`` or ``"en"`` for a description in that language, which then starts with "说话人" or
                "The speaker". With ``None`` (default) the model chooses the language and may describe Chinese
                speech in English.

        Returns:
            A description string (single input) or list of strings.
        """
        single = not isinstance(audio, list)
        features_list = self._features(audio, sample_rate)
        texts = self.describe_features(
            pad_sequence(features_list, batch_first=True),
            torch.tensor([f.shape[0] for f in features_list], device=features_list[0].device),
            max_new_tokens=max_new_tokens, language=language,
        )
        return texts[0] if single else texts

    @torch.no_grad()
    def describe_features(
        self,
        features: torch.Tensor,
        feature_lens: torch.Tensor,
        *,
        max_new_tokens: int = 160,
        language: str | None = None,
    ) -> list[str]:
        """Generate SEC descriptions from pre-computed fbank: (B, T, 128) → list[str]. ``language``: see :meth:`describe`."""
        self._ensure_tokenizer()
        features_list = [
            features[i, : int(feature_lens[i])] for i in range(features.shape[0])
        ]
        out_embeds, mask = self.sec_prompt_embeds(features_list, language=language)
        prefix_ids = self.sec_answer_prefix_ids(language)
        eos_id = self._tokenizer.eos_token_id
        generated = self.llm.generate(
            inputs_embeds=out_embeds, attention_mask=mask, do_sample=False,
            max_new_tokens=max_new_tokens, eos_token_id=eos_id, pad_token_id=eos_id,
            top_p=None, top_k=None, temperature=None,
        )
        texts = []
        for row in generated.tolist():
            if eos_id in row:
                row = row[: row.index(eos_id)]
            texts.append(
                self._tokenizer.decode(prefix_ids + row, skip_special_tokens=True).strip()
            )
        return texts
