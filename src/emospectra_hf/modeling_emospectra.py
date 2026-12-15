"""EmoSpectra: a 185M speech emotion encoder (Qwen3-ASR-0.6B audio tower + attentive pooling).

The encoder maps 16 kHz speech to a 7-D emotion spectrum (probabilities over neutral, happy, sad, angry, surprise,
fear, disgust) and a 512-D embedding; two utterances are compared by the cosine similarity of their spectra.

Usage::

    from transformers import AutoModel
    model = AutoModel.from_pretrained("WaterDropjack/EmoPrism-EmoSpectra", subfolder="EmoSpectra",
                                      trust_remote_code=True).eval()
    out = model.encode(["a.wav", "b.wav"])          # {"spectrum": (2, 7), "embedding": (2, 512)}
    model.similarity("a.wav", "b.wav")               # cosine of the two spectra

Self-contained: needs torch, torchaudio (file loading / resampling) and transformers (the Qwen3-Omni audio encoder
class, whose layout the Qwen3-ASR tower shares). Features are 128-bin Whisper log-mel spectra
with Slaney mel filters. Audio is cropped to its first ``max_seconds`` (30 s).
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
from transformers import PretrainedConfig, PreTrainedModel
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

SAMPLE_RATE = 16_000
N_FFT = 400
HOP_LENGTH = 160
CHUNK = 16  # utterances per encoder call
EMOTIONS = ("neutral", "happy", "sad", "angry", "surprise", "fear", "disgust")


class EmoSpectraConfig(PretrainedConfig):
    model_type = "emospectra"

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
        mix_layers: list[int] | None = None,
        attn_dim: int = 128,
        emb_dim: int = 512,
        num_logits: int = 10,
        emotions: list[str] | None = None,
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
        self.mix_layers = list(mix_layers) if mix_layers is not None else list(range(9, 18))
        self.attn_dim = attn_dim
        self.emb_dim = emb_dim
        self.num_logits = num_logits  # 7 emotion categories + 3 intensity levels; the spectrum is the first 7
        self.emotions = list(emotions) if emotions is not None else list(EMOTIONS)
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


# ── encoder ─────────────────────────────────────────────────────────────────────


def aut_output_lengths(feature_lens: torch.Tensor) -> torch.Tensor:
    leave = feature_lens % 100
    frames = (leave - 1) // 2 + 1
    return ((frames - 1) // 2 + 1 - 1) // 2 + 1 + (feature_lens // 100) * 13


def window_layer_states(encoder: nn.Module, features: torch.Tensor,
                        feature_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, T, 128) mel + lengths -> (S, B, T', D) outputs of layers 1..S-1 and ``ln_post`` of layer S, and frame
    lengths, with the official window attention (``n_window_infer`` mel frames)."""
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
    states: list[torch.Tensor] = []
    for layer in encoder.layers:
        hidden = layer(hidden, cu_seqlens, **layer_kwargs)[0]
        states.append(hidden)
    hidden = encoder.ln_post(hidden)
    flat = torch.stack(states[:-1] + [hidden])
    rows = int(aftercnn_lens.shape[0])
    row = torch.repeat_interleave(torch.arange(rows, device=flat.device), aftercnn_lens)
    col = torch.cat([torch.arange(int(n), device=flat.device) for n in aftercnn_lens])
    out = flat.new_zeros((flat.shape[0], rows, int(aftercnn_lens.max()), flat.shape[-1]))
    out[:, row, col] = flat
    return out, aftercnn_lens


def chunked_states(encoder: nn.Module, features: torch.Tensor,
                   lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    outs, out_lens = [], []
    for start in range(0, features.shape[0], CHUNK):
        f, n = features[start:start + CHUNK], lens[start:start + CHUNK]
        s, m = window_layer_states(encoder, f[:, : int(n.max())], n)
        outs.append(s)
        out_lens.append(m)
    width = max(int(o.shape[2]) for o in outs)
    return torch.cat([F.pad(o, (0, 0, 0, width - o.shape[2])) for o in outs], 1), torch.cat(out_lens)


class AttentiveStatsPool(nn.Module):
    """(B, T, D) frames + lengths -> (B, 2D) attention-weighted mean and std over valid frames."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        valid = torch.arange(x.shape[1], device=lens.device)[None, :] < lens[:, None]
        w = self.attention(x).squeeze(-1).masked_fill(~valid, float("-inf")).softmax(-1)[..., None]
        mean = (w * x).sum(1)
        var = (w * (x - mean[:, None]) ** 2).sum(1)
        return torch.cat([mean, var.clamp_min(1e-6).sqrt()], -1)


class EmbeddingHead(nn.Module):
    """Softmax mix of the ``mix_layers`` outputs -> attentive statistics pooling -> Linear -> z."""

    def __init__(self, dim: int, mix_layers: list[int], attn_dim: int, emb_dim: int) -> None:
        super().__init__()
        self.mix_layers = [int(x) for x in mix_layers]
        self.mix = nn.Parameter(torch.zeros(len(self.mix_layers)))
        self.pool = AttentiveStatsPool(dim, attn_dim)
        self.proj = nn.Linear(2 * dim, emb_dim)

    def forward(self, states: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        band = states[[l - 1 for l in self.mix_layers]].float()
        mixed = torch.einsum("s,sbtd->btd", self.mix.softmax(0), band)
        return self.proj(self.pool(mixed, lens))


# ── model ───────────────────────────────────────────────────────────────────────


class EmoSpectraModel(PreTrainedModel):
    """Qwen3-ASR-0.6B audio tower (window attention) + embedding head ``z`` + linear head whose first 7 outputs,
    softmaxed, are the emotion spectrum."""

    config_class = EmoSpectraConfig
    supports_gradient_checkpointing = False

    def __init__(self, config: EmoSpectraConfig) -> None:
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
        self.tower = Qwen3OmniMoeAudioEncoder(enc_cfg)
        self.tower.proj1 = nn.Identity()  # the ASR output projection is not part of EmoSpectra
        self.tower.act = nn.Identity()
        self.tower.proj2 = nn.Identity()
        self.head = EmbeddingHead(config.encoder_d_model, config.mix_layers, config.attn_dim, config.emb_dim)
        self.judge = nn.Linear(config.emb_dim, config.num_logits)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:  # weights always come from the checkpoint
        pass

    def forward(self, features: torch.Tensor, feature_lens: torch.Tensor) -> dict[str, torch.Tensor]:
        """(B, T, 128) log-mel + lengths -> ``embedding`` (B, 512) and ``spectrum`` (B, 7)."""
        states, out_lens = chunked_states(self.tower, features, feature_lens)
        z = self.head(states, out_lens)
        spectrum = (z.float() @ self.judge.weight.float().T + self.judge.bias.float())[:, :len(self.config.emotions)]
        return {"embedding": z, "spectrum": spectrum.softmax(-1)}

    def features(self, audio: str | Path | torch.Tensor | list, sample_rate: int | None = None) -> list[torch.Tensor]:
        inputs = audio if isinstance(audio, list) else [audio]
        if not inputs:
            raise ValueError("empty audio list")
        device = next(self.parameters()).device
        limit = int(self.config.max_seconds * SAMPLE_RATE)
        features = []
        for src in inputs:
            wave = load_audio(src, sample_rate)
            if len(wave) > limit:
                warnings.warn(f"Only the first {self.config.max_seconds:g} seconds of this clip are used. "
                              "Split longer recordings before inference.", stacklevel=3)
            features.append(whisper_fbank(wave[:limit].to(device), self.config.encoder_num_mel_bins))
        return features

    @torch.no_grad()
    def encode(self, audio: str | Path | torch.Tensor | list, *, sample_rate: int | None = None) -> dict[str, Any]:
        """File path(s) or waveform(s) -> {"spectrum": (B, 7), "embedding": (B, 512), "emotions": names}."""
        feats = self.features(audio, sample_rate)
        lens = torch.tensor([f.shape[0] for f in feats], device=feats[0].device)
        out = self.forward(pad_sequence(feats, batch_first=True), lens)
        return {"spectrum": out["spectrum"], "embedding": out["embedding"].float(), "emotions": list(self.config.emotions)}

    @torch.no_grad()
    def similarity(self, a: str | Path | torch.Tensor, b: str | Path | torch.Tensor, *,
                   sample_rate: int | None = None, readout: str = "spectrum") -> float:
        """Cosine similarity of two utterances' ``spectrum`` (default) or ``embedding``."""
        if readout not in ("spectrum", "embedding"):
            raise ValueError(f"readout must be spectrum or embedding, got {readout!r}")
        out = self.encode([a, b], sample_rate=sample_rate)[readout]
        return float(F.cosine_similarity(out[0:1], out[1:2]))


def cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Row-wise cosine similarity of two (B, D) spectra or embeddings."""
    return F.cosine_similarity(x.float(), y.float(), dim=-1)
