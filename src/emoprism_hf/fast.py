"""Fast inference: bucketed torch.compile for decisions, vLLM for SEC generation.

CompiledDecider: SDPA + length-bucketed torch.compile for AuT and LLM.
VLLMGenerator: prompt-embeds greedy decoding via vLLM.

Repository-side only: the HuggingFace model repo ships modeling_emoprism.py alone.
"""

from __future__ import annotations

import torch
import torch._dynamo
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .modeling_emoprism import (
    EmoPrismForEmotionRecognition,
    aut_output_lengths,
    tree_dense_mask,
)


def aut_front_end(
    encoder: torch.nn.Module,
    features: torch.Tensor,
    feature_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """encode_aut up to hidden = embed[valid] (before transformer layers)."""
    feature_lens = feature_lens.long()
    window = encoder.n_window * 2
    flat = torch.cat(
        [features[row, : int(n)] for row, n in enumerate(feature_lens)], 0
    ).T
    aftercnn_lens = aut_output_lengths(feature_lens)
    chunk_num = torch.ceil(feature_lens / window).long()
    chunk_lengths = torch.full(
        (int(chunk_num.sum()),), window,
        dtype=torch.long, device=feature_lens.device,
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
    embed = encoder.conv_out(
        embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
    )
    embed = (
        embed
        + encoder.positional_embedding.positional_embedding[: embed.shape[1]]
        .unsqueeze(0)
        .to(embed.dtype)
    )
    return embed[valid], aftercnn_lens


def padded_self_mask(length: int, padded: int, real: torch.Tensor) -> torch.Tensor:
    """(padded, padded) bool: real on the top-left block, padded rows see only themselves."""
    full = torch.zeros((padded, padded), dtype=torch.bool, device=real.device)
    full[:length, :length] = real
    idx = torch.arange(length, padded, device=real.device)
    full[idx, idx] = True
    return full


class CompiledDecider:
    """Bucketed torch.compile for batch-1 decisions.

    Wraps an ``EmoPrismForEmotionRecognition`` model. Pads AuT frames and LLM
    tokens to multiples of ``aut_bucket`` / ``llm_bucket`` so torch.compile
    sees fixed shapes.
    """

    def __init__(
        self,
        model: EmoPrismForEmotionRecognition,
        *,
        aut_bucket: int = 16,
        llm_bucket: int = 64,
    ) -> None:
        if model.training:
            raise ValueError("CompiledDecider requires model.eval()")
        self.model = model
        self.aut_bucket = aut_bucket
        self.llm_bucket = llm_bucket
        torch._dynamo.config.recompile_limit = 128
        torch._dynamo.config.cache_size_limit = 128
        encoder = model.encoder

        def aut_stack(
            hidden: torch.Tensor, mask: torch.Tensor, cu_seqlens: torch.Tensor
        ) -> torch.Tensor:
            for layer in encoder.layers:
                hidden = layer(hidden, cu_seqlens, attention_mask=mask)[0]
            return encoder.ln_post(hidden)

        self.aut_stack = torch.compile(
            aut_stack, mode="reduce-overhead", dynamic=False
        )
        model.llm.set_attn_implementation("sdpa")
        self.llm = torch.compile(
            model.llm.model, mode="reduce-overhead", dynamic=False
        )

    def _speech(self, features: torch.Tensor, feature_lens: torch.Tensor) -> torch.Tensor:
        """AuT + projector for one audio -> (frames, d_llm)."""
        encoder = self.model.encoder
        aut_feats = features.to(encoder.conv2d1.weight.dtype)
        hidden, lens = aut_front_end(encoder, aut_feats, feature_lens)
        n = int(hidden.shape[0])
        padded = -(-n // self.aut_bucket) * self.aut_bucket
        hidden = torch.cat([hidden, hidden.new_zeros((padded - n, hidden.shape[1]))])
        allowed = padded_self_mask(
            n, padded,
            torch.ones((n, n), dtype=torch.bool, device=hidden.device),
        )
        mask = torch.zeros(
            allowed.shape, dtype=hidden.dtype, device=hidden.device
        )
        mask = mask.masked_fill(~allowed, torch.finfo(hidden.dtype).min)[None, None]
        cu_seqlens = torch.tensor(
            [0, padded], dtype=torch.int32, device=hidden.device
        )
        frames = self.aut_stack(hidden, mask, cu_seqlens)[:n].clone()
        return self.model.encoder_projector(frames)

    def _hidden(self, packed: dict, speech: torch.Tensor) -> torch.Tensor:
        """Embed + compiled LLM forward → hidden states."""
        model = self.model
        embeds = model._embed(packed["input_ids"], packed["audio_positions"], speech)
        length = int(embeds.shape[0])
        padded = -(-length // self.llm_bucket) * self.llm_bucket
        mask = padded_self_mask(
            length, padded,
            tree_dense_mask(packed["doc_ids"], packed["branch_ids"]),
        )
        embeds = torch.cat(
            [embeds, embeds.new_zeros((padded - length, embeds.shape[1]))]
        )
        position_ids = torch.cat(
            [packed["position_ids"], packed["position_ids"].new_zeros(padded - length)]
        )
        out = self.llm(
            inputs_embeds=embeds[None],
            position_ids=position_ids[None],
            attention_mask=mask[None, None],
            use_cache=False,
        )
        return out.last_hidden_state[0, :length].clone()

    @torch.no_grad()
    def predict_features(
        self,
        features: torch.Tensor,
        feature_lens: torch.Tensor,
        *,
        with_intensity: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(B, T, 128) fbank → (ser_probs (B, 7), sei_probs (B, 3) | None).

        Use the compiled graph for one clip and the model's packed forward for a batch.
        """
        model = self.model
        if features.shape[0] != 1:
            return model.predict_features(features, feature_lens, with_intensity=with_intensity)

        clip = features[0, :int(feature_lens[0])]
        packed = model._pack_decision([clip], with_intensity=with_intensity)
        speech = self._speech(features, feature_lens)
        hidden = self._hidden(packed, speech)
        return model._readout(hidden, packed, with_intensity=with_intensity)

    def warmup(self, features: torch.Tensor, feature_lens: torch.Tensor) -> None:
        """Pre-compile by running one sample."""
        self.predict_features(features[:1], feature_lens[:1], with_intensity=True)
        torch.cuda.synchronize()


class VLLMGenerator:
    """SEC generation via vLLM prompt-embeds (quality-equivalent to HF generation, much faster).

    ``llm_hf_path`` must point to a Qwen3ForCausalLM-compatible directory
    (LLM weights only, not the full EmoPrism directory). vLLM cannot load the
    custom EmoPrism architecture directly.
    """

    def __init__(
        self,
        llm_hf_path: str,
        *,
        eos_token_id: int,
        max_new_tokens: int = 160,
        gpu_memory_utilization: float = 0.45,
        max_model_len: int = 1024,
        seed: int = 0,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> None:
        from vllm import LLM, SamplingParams

        # We supply embeddings and decode token IDs ourselves. Reuse the same
        # Qwen tokenizer that built the prompts, including their answer prefix.
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(
            llm_hf_path, fix_mistral_regex=False,
        )
        self.llm = LLM(
            model=llm_hf_path,
            enable_prompt_embeds=True,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_prefix_caching=False,
        )
        self.params = SamplingParams(
            temperature=0.0,
            detokenize=False,
            max_tokens=max_new_tokens,
            stop_token_ids=[eos_token_id],
        )

    def generate(
        self,
        prompt_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        answer_prefix_ids: list[int] | None = None,
    ) -> list[str]:
        """(B, L, D) embeddings + (B, L) mask → list of decoded strings. ``answer_prefix_ids`` (the prompts' answer
        prefix, ``EmoPrismForEmotionRecognition.sec_answer_prefix_ids``) is decoded together with each answer."""
        prompts = [
            {"prompt_embeds": prompt_embeds[i, attention_mask[i].bool()]}
            for i in range(prompt_embeds.shape[0])
        ]
        outputs = self.llm.generate(prompts, self.params, use_tqdm=False)
        prefix = [] if answer_prefix_ids is None else answer_prefix_ids
        return [self.tokenizer.decode(prefix + list(out.outputs[0].token_ids), skip_special_tokens=True).strip()
                for out in outputs]
