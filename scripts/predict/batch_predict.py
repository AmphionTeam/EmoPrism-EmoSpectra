#!/usr/bin/env python3
"""EmoPrism batch emotion prediction over a JSONL manifest.

Reads a JSONL manifest (``wav_path`` / ``source_tar``+``source_member`` /
``carrier_path``+sample-bounds rows), decodes each clip to 16 kHz mono, computes
Whisper fbank, runs EmoPrism, and writes one prediction row per clip::

    {"id": ..., "label": "happy", "confidence": 0.87,
     "scores": {"neutral": ..., "happy": ..., ...},
     "mode": "head1", "model_dir": "..."}

Three row forms are supported: ``wav_path``, a carrier sample slice
(``carrier_path`` + ``carrier_start_samples`` / ``carrier_end_samples``), and a tar
member (``source_tar`` + ``source_member``, with optional ``tar_offset`` / ``tar_size``
and a ``rel_start`` / ``rel_end`` sub-window in seconds).

Paths are relative to --audio-root (default: working directory), except for
tar archives, which use --tar-dir. A bad clip stops the run with a nonzero
exit code. Fix the input and use --resume to keep completed batches.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from itertools import islice
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

TARGET_SR = 16_000

# --------------------------------------------------------------------- decoding

class ManifestError(ValueError):
    pass


def _resample(wav: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return wav
    import torch
    import torchaudio.functional as AF
    return AF.resample(torch.from_numpy(wav), sr, target_sr).numpy()


def resolve_audio(name: str, root: Path | None) -> Path:
    if not isinstance(name, str) or not name:
        raise ManifestError("expected a non-empty audio path")
    path = Path(name).expanduser()
    return root / path if root is not None else path


def load_wav(path: str | os.PathLike, target_sr: int = TARGET_SR) -> np.ndarray:
    """Mono float32 at ``target_sr``."""
    wav, sr = _decode_audio(Path(path))
    return np.ascontiguousarray(_resample(wav, sr, target_sr), dtype=np.float32)


_CARRIER_CACHE: "OrderedDict[str, tuple[np.ndarray, int]]" = OrderedDict()
_CARRIER_LOCK = threading.Lock()
_CARRIER_LOADING: dict[str, threading.Lock] = {}
_MAX_CARRIERS = max(0, int(os.environ.get("EMOPRISM_CARRIER_CACHE", "2")))


def _decode_audio(path: Path) -> tuple[np.ndarray, int]:
    """Decode at the native rate. Use FFmpeg for containers libsndfile cannot read."""
    if not path.is_file():
        raise ManifestError(f"audio file not found: {path}")
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return np.ascontiguousarray(wav, dtype=np.float32), int(sr)
    except sf.LibsndfileError:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le",
             "-ac", "1", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            raise ManifestError(
                f"cannot decode {path}: {proc.stderr.decode('utf-8', 'replace').strip()[:200]}")
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate", "-of", "csv=p=0", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        try:
            sr = int(probe.stdout.decode().strip())
        except ValueError as exc:
            raise ManifestError(f"cannot read sample rate: {path}") from exc
        return np.frombuffer(proc.stdout, dtype=np.float32).copy(), sr


def _carrier_wav(path: Path, declared_sr: int | None) -> tuple[np.ndarray, int]:
    """Decode a carrier once per process; slice at native rate, resample after."""
    key = str(path)
    wav = None
    while wav is None:
        with _CARRIER_LOCK:
            entry = _CARRIER_CACHE.get(key)
            if entry is not None:
                _CARRIER_CACHE.move_to_end(key)
                wav, sr = entry
                break
            loader = _CARRIER_LOADING.get(key)
            mine = loader is None
            if mine:
                loader = _CARRIER_LOADING[key] = threading.Lock()
                loader.acquire()
        if not mine:
            with loader:
                pass
            continue
        try:
            wav, sr = _decode_audio(path)
            if _MAX_CARRIERS:
                with _CARRIER_LOCK:
                    _CARRIER_CACHE[key] = (wav, sr)
                    while len(_CARRIER_CACHE) > _MAX_CARRIERS:
                        _CARRIER_CACHE.popitem(last=False)
        finally:
            with _CARRIER_LOCK:
                _CARRIER_LOADING.pop(key, None)
            loader.release()
    if declared_sr is not None and declared_sr != sr:
        raise ManifestError(f"carrier sample rate mismatch for {path.name}: {declared_sr} != {sr}")
    return wav, sr


def load_carrier_slice(row: dict, target_sr: int = TARGET_SR, audio_root: Path | None = None) -> np.ndarray:
    start, end = row.get("carrier_start_samples"), row.get("carrier_end_samples")
    if type(start) is not int or type(end) is not int:
        raise ManifestError("carrier row needs integer sample bounds")
    # Older manifests used wav_path or a pre-resolved _path for the carrier.
    field = next((k for k in ("carrier_path", "_path", "wav_path") if k in row), None)
    if field is None:
        raise ManifestError("carrier row needs carrier_path")
    path = resolve_audio(row[field], audio_root)
    wav, sr = _carrier_wav(path, row.get("sample_rate"))
    if start < 0 or end <= start or end > len(wav):
        raise ManifestError(f"carrier bounds outside audio: {path.name} [{start}, {end})")
    clip = wav[start:end]
    clip = _resample(clip, sr, target_sr)
    return np.ascontiguousarray(clip, dtype=np.float32)


_TAR_HANDLES = threading.local()
_MAX_TAR_HANDLES = max(1, int(os.environ.get("EMOPRISM_TAR_HANDLES", "8")))
_TAR_INDEX: dict[str, dict[str, tuple[int, int]]] = {}
_TAR_INDEX_LOCK = threading.Lock()


def resolve_tar(name: str, root: Path | None) -> Path:
    p = Path(name).expanduser()
    if not p.is_absolute():
        if root is None:
            raise ManifestError(
                f"source_tar {name!r} is relative and no tar directory is set; "
                "pass --tar-dir")
        p = root / p
    if not p.is_file():
        raise ManifestError(f"tar not found: {p}")
    return p


def load_tar_index(tar: Path) -> dict[str, tuple[int, int]]:
    key = str(tar)
    with _TAR_INDEX_LOCK:
        cached = _TAR_INDEX.get(key)
    if cached is not None:
        return cached
    idx_path = Path(str(tar) + ".idx")
    if not idx_path.is_file():
        raise ManifestError(f"no index beside {tar}; expected {idx_path}")
    found: dict[str, tuple[int, int]] = {}
    with open(idx_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                found[parts[0]] = (int(parts[1]), int(parts[2]))
    with _TAR_INDEX_LOCK:
        _TAR_INDEX[key] = found
    return found


def _tar_handle(tar: Path):
    cache = getattr(_TAR_HANDLES, "files", None)
    if cache is None:
        cache = _TAR_HANDLES.files = OrderedDict()
    key = str(tar)
    f = cache.get(key)
    if f is None:
        f = cache[key] = open(tar, "rb")
        while len(cache) > _MAX_TAR_HANDLES:
            cache.popitem(last=False)[1].close()
    else:
        cache.move_to_end(key)
    return f


def read_member(tar: Path, offset: int, size: int) -> bytes:
    f = _tar_handle(tar)
    f.seek(offset)
    blob = f.read(size)
    if len(blob) != size:
        raise ManifestError(f"{tar}:{offset}+{size}: read {len(blob)} bytes")
    return blob


def decode_bytes(blob: bytes, target_sr: int = TARGET_SR, fmt: str = "mp4") -> np.ndarray:
    """Encoded audio bytes -> mono float32 at ``target_sr``."""
    try:
        import soundfile as sf
        wav, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = _resample(np.ascontiguousarray(wav, dtype=np.float32), sr, target_sr)
        return np.ascontiguousarray(wav, dtype=np.float32)
    except Exception:
        pass
    try:
        import torchaudio
        import torchaudio.functional as AF
        wav, sr = torchaudio.load(io.BytesIO(blob), format=fmt)
        wav = wav.mean(0) if wav.shape[0] > 1 else wav[0]
        if sr != target_sr:
            wav = AF.resample(wav, sr, target_sr)
        return np.ascontiguousarray(wav.numpy(), dtype=np.float32)
    except Exception:
        with tempfile.NamedTemporaryFile(suffix="." + fmt) as tmp:
            tmp.write(blob)
            tmp.flush()
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", tmp.name, "-f", "f32le",
                 "-ac", "1", "-ar", str(target_sr), "-"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            raise ManifestError(
                f"decode failed: {proc.stderr.decode('utf-8', 'replace').strip()[:200]}")
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def is_tar_row(row: dict) -> bool:
    if row.get("_path") or row.get("wav_path"):
        return False
    return bool(row.get("source_tar") and row.get("source_member"))


def load_row(row: dict, target_sr: int = TARGET_SR, tar_root: Path | None = None,
             audio_root: Path | None = None) -> np.ndarray:
    """A manifest row -> 16 kHz mono waveform, whichever audio form it names."""
    if any(k in row for k in ("carrier_path", "carrier_start_samples", "carrier_end_samples")):
        return load_carrier_slice(row, target_sr, audio_root)
    if not is_tar_row(row):
        if "wav_path" not in row:
            raise ManifestError("expected wav_path, carrier_path with sample bounds, or source_tar and source_member")
        return load_wav(resolve_audio(row["wav_path"], audio_root), target_sr)

    tar = resolve_tar(row["source_tar"], tar_root)
    member = row["source_member"]
    offset, size = row.get("tar_offset"), row.get("tar_size")
    if offset is None or size is None:
        entry = load_tar_index(tar).get(member)
        if entry is None:
            raise ManifestError(f"{member} not in {tar}.idx")
        offset, size = entry
    suffix = Path(member).suffix.lstrip(".").lower() or "mp4"
    wav = decode_bytes(read_member(tar, int(offset), int(size)), target_sr,
                       fmt="mp4" if suffix in ("m4a", "mp4") else suffix)
    start, end = row.get("rel_start"), row.get("rel_end")
    if start or (end is not None and end < len(wav) / target_sr - 1e-6):
        a = max(0, min(int(round((start or 0.0) * target_sr)), len(wav)))
        b = len(wav) if end is None else max(a, min(int(round(end * target_sr)), len(wav)))
        if b <= a:
            raise ManifestError(
                f"{row.get('id', member)}: window {start}-{end}s lies outside the "
                f"{len(wav) / target_sr:.2f}s decoded from {member}")
        return np.ascontiguousarray(wav[a:b])
    return wav


# --------------------------------------------------------------------- fbank


def extract_features(wav: np.ndarray) -> "torch.Tensor":
    """16 kHz mono waveform -> (T, 128) fbank tensor."""
    import torch
    from emoprism_hf import whisper_fbank
    return whisper_fbank(torch.from_numpy(wav))


# --------------------------------------------------------------------- predictions

def prediction_record(row: dict, probs: np.ndarray, labels: Sequence[str],
                      mode: str, model_dir: str) -> dict:
    scores = {label: round(float(p), 4) for label, p in zip(labels, probs)}
    best = int(np.argmax(probs))
    return {
        "id": row["id"],
        "label": labels[best],
        "confidence": round(float(probs[best]), 4),
        "scores": scores,
        "mode": mode,
        "model_dir": model_dir,
    }


def iter_manifest(path: Path, shard: tuple[int, int] | None,
                  skip_ids: set[str | int]) -> Iterator[tuple[int, dict]]:
    with open(path, encoding="utf-8") as f:
        for index, line in enumerate(f, 0):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"{path} line {index + 1}: invalid JSON at column {exc.colno}") from exc
            if not isinstance(row, dict) or type(row.get("id")) not in (str, int) or row["id"] == "":
                raise ManifestError(f"{path} line {index + 1}: expected a non-empty string or integer id")
            if shard is not None and index % shard[1] != shard[0]:
                continue
            if row["id"] in skip_ids:
                continue
            yield index, row


def done_ids(path: Path) -> set[str | int]:
    """Refuse to append to corrupt output or silently skip an incomplete record."""
    out: set[str | int] = set()
    if not path.is_file():
        return out
    for index, row in iter_manifest(path, None, set()):
        if not row.get("label"):
            raise ManifestError(f"{path} line {index + 1} (id={row['id']}): missing prediction label")
        if row["id"] in out:
            raise ManifestError(f"{path} line {index + 1}: duplicate prediction id {row['id']!r}")
        out.add(row["id"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path,
                    help="HuggingFace model directory (loadable with "
                         "AutoModel.from_pretrained(..., trust_remote_code=True))")
    ap.add_argument("--model-spec", type=Path,
                    help="JSON pointer to the deployed model: "
                         '{"model_dir": "...", "mode": "head1"}. '
                         "Lets the pipeline swap models by editing one file "
                         "instead of changing its launch command.")
    ap.add_argument("--mode", choices=("head1", "head2", "generate"), default=None,
                    help="accepted for backward compatibility; all modes use the "
                         "Choice head readout")
    ap.add_argument("--with-intensity", action="store_true",
                    help="also emit intensity: intensity (low/mid/high), "
                         "intensity_probs, intensity_confidence, intensity_score")
    ap.add_argument("--with-description", action="store_true",
                    help="also emit LLM SEC description in the 'description' field")
    ap.add_argument("--language", choices=("zh", "en"), default=None,
                    help="language of the --with-description text (the answer then starts with 说话人 / The speaker); "
                         "default: the model chooses the language and may describe Chinese speech in English")
    ap.add_argument("--prior", default="",
                    help="optional per-class log-prior added to logits before softmax: "
                         "7 comma-separated floats in EMO7 order, or a JSON file")
    ap.add_argument("--shard", default="", help="i/n slice of the manifest (0-based)")
    ap.add_argument("--resume", action="store_true",
                    help="append to --out, skipping ids already recorded there")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="maximum clips per batch (default 8). Reduce for longer audio or less GPU memory")
    ap.add_argument("--audio-root", type=Path, default=None,
                    help="resolve relative wav_path and carrier_path against this root")
    ap.add_argument("--tar-dir", type=Path, default=None,
                    help="base for relative source_tar values")
    ap.add_argument("--fast", action="store_true",
                    help="compile single-clip decisions at --batch-size 1, keep larger batches packed, "
                         "and use vLLM for descriptions (CUDA)")
    ap.add_argument("--llm-hf", type=Path, default=None,
                    help="HF-format LLM directory for vLLM SEC generation "
                         "(required with --fast --with-description)")
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.45,
                    help="vLLM gpu_memory_utilization (default 0.45)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=4, help="audio-decoding threads")
    ap.add_argument("--max-seconds", type=float, default=200.0,
                    help="clips longer than this are truncated before fbank")
    args = ap.parse_args(argv)

    if args.batch_size < 1 or args.workers < 1:
        ap.error("--batch-size and --workers must be positive")
    if not np.isfinite(args.max_seconds) or args.max_seconds <= 0:
        ap.error("--max-seconds must be finite and positive")

    spec: dict = {}
    if args.model_spec:
        spec = json.loads(args.model_spec.expanduser().resolve().read_text())
    model_dir = args.model_dir or (Path(spec["model_dir"]) if spec.get("model_dir") else None)
    if args.mode is None:
        args.mode = spec.get("mode", "head1")
    for flag in ("with_intensity", "with_description"):
        if spec.get(flag) and not getattr(args, flag):
            setattr(args, flag, True)
    if spec.get("fast") and not args.fast:
        args.fast = True
    if not args.llm_hf and spec.get("llm_hf"):
        args.llm_hf = Path(spec["llm_hf"])
    if model_dir is None:
        ap.error("provide --model-dir or --model-spec with model_dir")
    if args.fast and args.with_description and not args.llm_hf:
        ap.error("--fast --with-description requires --llm-hf (HF-format LLM directory for vLLM)")
    model_dir = model_dir.expanduser().resolve()

    manifest = args.manifest.expanduser().resolve()
    out_path = args.out.expanduser().resolve()
    if not manifest.is_file():
        ap.error(f"manifest does not exist: {manifest}")
    if manifest == out_path:
        ap.error("--manifest and --out must be different files")
    if out_path.exists() and not args.resume:
        ap.error(f"{out_path} exists; pass --resume to append or remove it")

    shard: tuple[int, int] | None = None
    if args.shard:
        index, count = (int(x) for x in args.shard.split("/", 1))
        if not (0 <= index < count):
            ap.error("--shard must be i/n with 0 <= i < n")
        shard = (index, count)

    audio_root = args.audio_root.expanduser().resolve() if args.audio_root else None
    tar_root = args.tar_dir.expanduser().resolve() if args.tar_dir else None

    skip = done_ids(out_path) if args.resume else set()
    rows = iter_manifest(manifest, shard, skip)
    chunk = list(islice(rows, args.batch_size))
    if not chunk:
        print("nothing to do", file=sys.stderr)
        return 0

    import torch
    device = torch.device(args.device)
    torch.set_num_threads(args.workers)

    from emoprism_hf import EMO7, INT3, expected_score, jev_confidence
    from emoprism_hf.modeling_emoprism import N_FFT
    from transformers import AutoModel

    prior = None
    if args.prior:
        raw = args.prior.strip()
        if raw.startswith("{") or Path(raw).is_file():
            mapping = json.loads(raw if raw.startswith("{") else Path(raw).read_text())
            prior = np.array([float(mapping.get(label, 0.0)) for label in EMO7],
                             dtype=np.float32)
        else:
            values = [float(x) for x in raw.split(",")]
            if len(values) != len(EMO7):
                ap.error(f"--prior needs {len(EMO7)} values in EMO7 order, got {len(values)}")
            prior = np.array(values, dtype=np.float32)

    model = (
        AutoModel.from_pretrained(
            str(model_dir), trust_remote_code=True, dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    decider = None
    vllm_gen = None
    if args.fast and args.batch_size == 1:
        from emoprism_hf.fast import CompiledDecider
        decider = CompiledDecider(model)

    tier = "fast" if args.fast else "standard"
    print(f"loaded {model_dir} ({args.mode}, {tier}) on {device}", file=sys.stderr)

    from concurrent.futures import ThreadPoolExecutor

    max_samples = int(args.max_seconds * TARGET_SR)

    def decode(item: tuple[int, dict]) -> np.ndarray:
        index, row = item
        try:
            wav = load_row(row, TARGET_SR, tar_root, audio_root)
            if len(wav) > max_samples:
                print(f"{manifest} line {index + 1} (id={row['id']}): using only the first "
                      f"{args.max_seconds:g} seconds (--max-seconds)", file=sys.stderr)
                wav = wav[:max_samples]
            if len(wav) <= N_FFT // 2:
                raise ManifestError(f"audio must contain at least {N_FFT // 2 + 1} samples at {TARGET_SR} Hz")
            return wav
        except (ManifestError, OSError) as exc:
            raise ManifestError(f"{manifest} line {index + 1} (id={row['id']}): {exc}") from exc

    written = 0
    with (open(out_path, "a+", encoding="utf-8") as sink, torch.inference_mode(),
          ThreadPoolExecutor(max_workers=args.workers) as pool):
        if sink.tell():
            # JSONL permits a complete last record without a trailing newline.
            sink.seek(sink.tell() - 1)
            if sink.read(1) != "\n":
                sink.write("\n")
        while chunk:
            feats = [extract_features(wav) for wav in pool.map(decode, chunk)]
            lens = [f.shape[0] for f in feats]
            width = max(lens)
            features = torch.zeros(len(feats), width, 128, device=device)
            for i, f in enumerate(feats):
                features[i, : f.shape[0]] = f.to(device)
            feature_lens = torch.tensor(lens, dtype=torch.long, device=device)

            if args.fast and written == 0:
                if decider is not None:
                    decider.warmup(features, feature_lens)
                if args.with_description:
                    from emoprism_hf.fast import VLLMGenerator

                    model._ensure_tokenizer()
                    eos_id = model._tokenizer.encode("<|im_end|>", add_special_tokens=False)
                    if len(eos_id) != 1:
                        ap.error("<|im_end|> is not a single token")
                    vllm_gen = VLLMGenerator(
                        str(args.llm_hf), eos_token_id=eos_id[0],
                        gpu_memory_utilization=args.vllm_gpu_mem,
                        tokenizer=model._tokenizer,
                    )

            predictor = decider if decider is not None else model
            ser_probs, sei_probs = predictor.predict_features(
                features, feature_lens, with_intensity=args.with_intensity,
            )

            int_probs = int_confs = int_scores = None
            if sei_probs is not None:
                int_probs = sei_probs.cpu().numpy()
                int_confs = jev_confidence(sei_probs).cpu().numpy()
                int_scores = expected_score(sei_probs).cpu().numpy()

            descriptions = None
            if args.with_description:
                if vllm_gen is not None:
                    features_list = [
                        features[i, : int(feature_lens[i])]
                        for i in range(features.shape[0])
                    ]
                    embeds, mask = model.sec_prompt_embeds(features_list, language=args.language)
                    descriptions = vllm_gen.generate(embeds, mask, model.sec_answer_prefix_ids(args.language))
                else:
                    descriptions = model.describe_features(
                        features, feature_lens, language=args.language,
                    )

            probs_np = ser_probs.cpu().numpy()
            if prior is not None:
                logits = np.log(probs_np + 1e-12) + prior[None, :]
                probs_np = np.exp(logits - logits.max(-1, keepdims=True))
                probs_np = probs_np / probs_np.sum(-1, keepdims=True)

            for i, ((_, row), p) in enumerate(zip(chunk, probs_np, strict=True)):
                rec = prediction_record(row, p, EMO7, args.mode, str(model_dir))
                if int_probs is not None:
                    p3 = int_probs[i]
                    rec["intensity"] = INT3[int(p3.argmax())]
                    rec["intensity_probs"] = {l: round(float(v), 4)
                                              for l, v in zip(INT3, p3)}
                    rec["intensity_confidence"] = round(float(int_confs[i]), 4)
                    rec["intensity_score"] = round(float(int_scores[i]), 3)
                if descriptions is not None:
                    rec["description"] = descriptions[i].strip()
                sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
            sink.flush()
            if written % 200 < args.batch_size:
                print(f"  {written} written", file=sys.stderr)
            chunk = list(islice(rows, args.batch_size))

    print(f"done: {written} predictions -> {out_path} ({len(skip)} pre-existing)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ManifestError as exc:
        sys.exit(str(exc))
