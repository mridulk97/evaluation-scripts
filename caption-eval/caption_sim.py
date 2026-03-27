#!/usr/bin/env python3
"""
Compute semantic alignment scores between ground-truth and generated captions.

Metrics included:
1. Sentence-embedding cosine similarity using the strongest open-weight bi-encoder
   (defaults to intfloat/e5-mistral-7b-instruct, overridable via CLI).
2. Vanilla BERTScore (default backbone: roberta-large).
3. Biology-oriented BERTScore (default backbone: dmis-lab/biobert-base-cased-v1.1).
4. CLIP text-embedding cosine similarity (default: openai/clip-vit-large-patch14).
5. ROUGE overlap scores (defaults: ROUGE-1, ROUGE-2, ROUGE-L with stemming).
6. Fréchet Inception Distance (FID) over text embeddings, computed per species (≈50 vs ≈10 captions)
   for each encoder above, plus optional extra FID runs.

Example:
python caption_sim.py \
    --reference /fs/scratch/.../train_mini_inat-subset-REAL-captions.json \
    --generated /fs/scratch/.../GENERATED_inat_subset_captions.json \
    --output /tmp/caption_sim_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
try:
    from transformers import (
        AutoModel,
        AutoTokenizer,
        CLIPModel,
        CLIPTokenizer,
    )
except ImportError as exc:  # pragma: no cover - helper for clearer error message
    raise SystemExit(
        "The `transformers` package is required. Install it with `pip install transformers torch sentencepiece`."
    ) from exc

try:  # Optional dependency for FID
    from scipy import linalg
except ImportError:  # pragma: no cover - handled at runtime if FID requested
    linalg = None


try:
    from bert_score import score as bert_score
except ImportError as exc:  # pragma: no cover - helper for clearer error message
    raise SystemExit(
        "The `bert-score` package is required. Install it with `pip install bert-score`."
    ) from exc

try:
    from rouge_score import rouge_scorer
except ImportError as exc:  # pragma: no cover - helper for clearer error message
    rouge_scorer = None
    _ROUGE_IMPORT_ERROR = exc
else:
    _ROUGE_IMPORT_ERROR = None


CACHE_DIR = "/projects/ml4science/HF_CACHE"
os.environ["HF_HOME"] = CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = CACHE_DIR
os.environ["HF_HUB_CACHE"] = CACHE_DIR
os.environ["HUGGINGFACE_HUB_CACHE"] = CACHE_DIR


Batch = Sequence[str]
DEFAULT_EMBED_PREFIX = "passage: "
_ENCODER_CACHE: Dict[Tuple[str, str, bool], Tuple[AutoTokenizer, AutoModel]] = {}
_CLIP_ENCODER_CACHE: Dict[Tuple[str, str], Tuple[CLIPTokenizer, CLIPModel]] = {}


@dataclass
class MetricResult:
    per_pair: Dict[str, float]

    def summary(self) -> Dict[str, float]:
        values = list(self.per_pair.values())
        if not values:
            return {"count": 0}
        base = {
            "count": len(values),
            "mean": float(statistics.fmean(values)),
            "median": float(statistics.median(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }
        if len(values) > 1:
            base["stdev"] = float(statistics.stdev(values))
        return base


def load_caption_dict(path: Path) -> Dict[str, str]:
    """Load captions from dict/list JSON structures and flatten nested mappings."""
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    captions: Dict[str, str] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            for flat_key, text in _normalize_entry(str(key), value):
                captions[flat_key] = text
    elif isinstance(raw, list):
        for idx, value in enumerate(raw):
            key = str(value.get("id", idx)) if isinstance(value, dict) else str(idx)
            for flat_key, text in _normalize_entry(key, value):
                captions[flat_key] = text
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported JSON structure: {type(raw)}")

    return captions


def load_caption_groups(path: Path) -> Dict[str, List[str]]:
    """Return mapping of top-level keys to all nested caption texts."""
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    groups: Dict[str, List[str]] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            texts = list(_iter_text_entries(value, key_hint=str(key)))
            if texts:
                groups[str(key)] = texts
    elif isinstance(raw, list):
        for idx, value in enumerate(raw):
            key = str(value.get("id", idx)) if isinstance(value, dict) else str(idx)
            texts = list(_iter_text_entries(value, key_hint=key))
            if texts:
                groups.setdefault(key, []).extend(texts)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported JSON structure: {type(raw)}")
    return groups


def _normalize_entry(base_key: str, value) -> List[tuple[str, str]]:
    """Return list of (flattened_key, text) pairs for a JSON entry."""
    if isinstance(value, str) or _has_caption_field(value):
        return [(base_key, _extract_text(value, key_hint=base_key))]
    if isinstance(value, dict):
        flattened: List[tuple[str, str]] = []
        for idx, (inner_key, inner_value) in enumerate(sorted(value.items(), key=lambda kv: kv[0])):
            flat_key = f"{base_key}::{idx:04d}"
            flattened.append((flat_key, _extract_text(inner_value, key_hint=f"{base_key}/{inner_key}")))
        return flattened
    raise ValueError(f"Unsupported value type under key '{base_key}': {type(value)}")


def _has_caption_field(value) -> bool:
    return isinstance(value, dict) and any(field in value for field in ("caption", "text", "description", "prompt"))


def _iter_text_entries(value, key_hint: str) -> Iterable[str]:
    if isinstance(value, str):
        yield value
        return
    if isinstance(value, dict):
        if _has_caption_field(value):
            yield _extract_text(value, key_hint=key_hint)
        else:
            for inner_key, inner_value in value.items():
                yield from _iter_text_entries(inner_value, key_hint=f"{key_hint}/{inner_key}")
        return
    if isinstance(value, list):
        for idx, inner_value in enumerate(value):
            yield from _iter_text_entries(inner_value, key_hint=f"{key_hint}[{idx}]")
        return
    raise ValueError(f"Unable to iterate caption texts for key '{key_hint}' (type: {type(value)})")


def _extract_text(value, key_hint: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for candidate in ("caption", "text", "description", "prompt"):
            if candidate in value:
                return str(value[candidate])
    raise ValueError(f"Unable to extract caption text for key '{key_hint}'")


def build_cross_pairs(
    reference_groups: Dict[str, List[str]],
    generated_groups: Dict[str, List[str]],
) -> tuple[List[str], List[str], List[str]]:
    keys: List[str] = []
    reference_texts: List[str] = []
    generated_texts: List[str] = []
    shared_species = sorted(set(reference_groups) & set(generated_groups))
    if not shared_species:
        raise ValueError("No overlapping species ids found between reference and generated groups for cross evaluation.")

    for species in shared_species:
        ref_list = reference_groups[species]
        gen_list = generated_groups[species]
        if not ref_list or not gen_list:
            print(f"[caption_sim] Skipping species '{species}' due to empty reference/generated captions.")
            continue
        for ref_idx, ref_caption in enumerate(ref_list):
            for gen_idx, gen_caption in enumerate(gen_list):
                keys.append(f"{species}::r{ref_idx:04d}_g{gen_idx:04d}")
                reference_texts.append(ref_caption)
                generated_texts.append(gen_caption)

    if not keys:
        raise ValueError("Cross evaluation produced no caption pairs. Check that each species has captions in both files.")
    return keys, reference_texts, generated_texts


def align_captions(reference: Dict[str, str], generated: Dict[str, str]) -> List[str]:
    common = sorted(set(reference) & set(generated))
    if not common:
        missing_preview = ", ".join(list(reference)[:3])
        raise ValueError(
            "No overlapping sample ids between reference and generated captions. "
            f"Reference keys start with: {missing_preview}"
        )
    missing_ref = set(reference) - set(generated)
    missing_gen = set(generated) - set(reference)
    if missing_ref:
        print(f"[caption_sim] Warning: {len(missing_ref)} reference ids missing from generated data.")
    if missing_gen:
        print(f"[caption_sim] Warning: {len(missing_gen)} generated ids missing from reference data.")
    return common


def batched(seq: Sequence[str], size: int) -> Iterable[Batch]:
    for idx in range(0, len(seq), size):
        yield seq[idx : idx + size]


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def get_text_encoder(model_name: str, device: str, fp16: bool) -> Tuple[AutoTokenizer, AutoModel]:
    key = (model_name, device, bool(fp16 and torch.cuda.is_available() and device.startswith("cuda")))
    cached = _ENCODER_CACHE.get(key)
    if cached:
        return cached

    torch_dtype = torch.float16 if key[2] else None
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch_dtype, trust_remote_code=True)
    model.to(device)
    model.eval()
    _ENCODER_CACHE[key] = (tokenizer, model)
    return tokenizer, model


def embed_texts(
    model_name: str,
    texts: Sequence[str],
    device: str,
    batch_size: int,
    prefix: str | None = None,
    fp16: bool = True,
    normalize: bool = True,
) -> torch.Tensor:
    tokenizer, model = get_text_encoder(model_name, device, fp16)

    embeddings: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in batched(texts, batch_size):
            formatted = [f"{prefix or ''}{text}".strip() for text in batch]
            inputs = tokenizer(
                formatted,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            sentence_embeddings = mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
            if normalize:
                sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
            embeddings.append(sentence_embeddings.cpu())

    return torch.cat(embeddings, dim=0)


def make_text_embedder(
    model_name: str,
    device: str,
    batch_size: int,
    prefix: str | None,
    fp16: bool,
    normalize: bool,
) -> Callable[[Sequence[str]], torch.Tensor]:
    def embedder(texts: Sequence[str]) -> torch.Tensor:
        return embed_texts(
            model_name=model_name,
            texts=texts,
            device=device,
            batch_size=batch_size,
            prefix=prefix,
            fp16=fp16,
            normalize=normalize,
        )

    return embedder


def cosine_similarities(a: torch.Tensor, b: torch.Tensor) -> List[float]:
    if a.size() != b.size():
        raise ValueError("Embedding tensors must share the same shape.")
    sims = (a * b).sum(dim=1)
    return sims.cpu().tolist()


def compute_sentence_embedding_similarity(
    reference_texts: Sequence[str],
    generated_texts: Sequence[str],
    device: str,
    batch_size: int,
    model_name: str,
    fp16: bool,
) -> List[float]:
    ref_embeddings = embed_texts(
        model_name, reference_texts, device, batch_size, prefix=DEFAULT_EMBED_PREFIX, fp16=fp16, normalize=True
    )
    gen_embeddings = embed_texts(
        model_name, generated_texts, device, batch_size, prefix=DEFAULT_EMBED_PREFIX, fp16=fp16, normalize=True
    )
    return cosine_similarities(ref_embeddings, gen_embeddings)


def compute_bert_score(
    reference_texts: Sequence[str],
    generated_texts: Sequence[str],
    device: str,
    model_name: str,
    num_layers: int | None = None,
    max_length: int = 512,
) -> List[float]:
    truncated_refs = [text[:max_length] for text in reference_texts]
    truncated_cands = [text[:max_length] for text in generated_texts]

    bert_kwargs = {
        "cands": truncated_cands,
        "refs": truncated_refs,
        "lang": "en",
        "model_type": model_name,
        "verbose": True,
        "device": device,
        "rescale_with_baseline": True,
    }
    if num_layers is not None:
        bert_kwargs["num_layers"] = int(num_layers)
    _, _, f1 = bert_score(**bert_kwargs)
    return f1.tolist()


def compute_clip_similarity(
    reference_texts: Sequence[str],
    generated_texts: Sequence[str],
    device: str,
    model_name: str,
    batch_size: int,
) -> List[float]:
    ref_emb = clip_text_embeddings(reference_texts, model_name, device, batch_size, normalize=True)
    gen_emb = clip_text_embeddings(generated_texts, model_name, device, batch_size, normalize=True)
    return cosine_similarities(ref_emb, gen_emb)


def compute_rouge_scores(
    reference_texts: Sequence[str],
    generated_texts: Sequence[str],
    rouge_types: Sequence[str],
    use_stemmer: bool,
) -> Dict[str, List[float]]:
    if rouge_scorer is None:  # pragma: no cover - optional dependency
        raise SystemExit(
            "The `rouge-score` package is required for ROUGE computation. Install it with `pip install rouge-score`."
        ) from _ROUGE_IMPORT_ERROR
    if len(reference_texts) != len(generated_texts):
        raise ValueError("Reference and generated caption collections must share the same length for ROUGE scoring.")
    if not rouge_types:
        raise ValueError("At least one ROUGE type must be specified.")

    scorer = rouge_scorer.RougeScorer(list(rouge_types), use_stemmer=use_stemmer)
    per_type_scores: Dict[str, List[float]] = {metric: [] for metric in rouge_types}
    for ref, gen in zip(reference_texts, generated_texts):
        rouge_result = scorer.score(ref, gen)
        for metric in rouge_types:
            per_type_scores[metric].append(float(rouge_result[metric].fmeasure))
    return per_type_scores


def get_clip_encoder(model_name: str, device: str) -> Tuple[CLIPTokenizer, CLIPModel]:
    key = (model_name, device)
    cached = _CLIP_ENCODER_CACHE.get(key)
    if cached:
        return cached
    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    _CLIP_ENCODER_CACHE[key] = (tokenizer, model)
    return tokenizer, model


def clip_text_embeddings(
    texts: Sequence[str],
    model_name: str,
    device: str,
    batch_size: int,
    normalize: bool = True,
) -> torch.Tensor:
    tokenizer, model = get_clip_encoder(model_name, device)
    embeddings: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in batched(texts, batch_size):
            tokens = tokenizer(
                list(batch),
                padding=True,
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            )
            tokens = {k: v.to(device) for k, v in tokens.items()}
            features = model.get_text_features(**tokens)
            if normalize:
                features = torch.nn.functional.normalize(features, p=2, dim=1)
            embeddings.append(features.cpu())
    return torch.cat(embeddings, dim=0)


def make_clip_embedder(
    model_name: str,
    device: str,
    batch_size: int,
    normalize: bool,
) -> Callable[[Sequence[str]], torch.Tensor]:
    def embedder(texts: Sequence[str]) -> torch.Tensor:
        return clip_text_embeddings(
            texts=texts,
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            normalize=normalize,
        )

    return embedder


def compute_fid_scores(
    reference_groups: Dict[str, List[str]],
    generated_groups: Dict[str, List[str]],
    embed_func: Callable[[Sequence[str]], torch.Tensor],
) -> Dict[str, float]:
    if linalg is None:  # pragma: no cover - depends on optional dependency
        raise SystemExit("The `scipy` package is required for FID computation. Install it with `pip install scipy`.")

    shared = sorted(set(reference_groups) & set(generated_groups))
    if not shared:
        raise ValueError("No overlapping top-level keys between reference and generated caption files for FID.")

    fid_scores: Dict[str, float] = {}
    for key in shared:
        ref_texts = reference_groups[key]
        gen_texts = generated_groups[key]
        if len(ref_texts) < 2 or len(gen_texts) < 2:
            print(f"[caption_sim] Skipping FID for '{key}' (requires >=2 samples per set).")
            continue
        ref_emb = embed_func(ref_texts)
        gen_emb = embed_func(gen_texts)
        fid_scores[key] = float(_frechet_distance(ref_emb, gen_emb))

    if not fid_scores:
        raise ValueError("Unable to compute FID: no species had enough samples in both sets.")
    return fid_scores


def _frechet_distance(real_emb: torch.Tensor, gen_emb: torch.Tensor) -> float:
    mu1, sigma1 = _mean_and_covariance(real_emb)
    mu2, sigma2 = _mean_and_covariance(gen_emb)

    diff = mu1 - mu2
    cov_prod = sigma1 @ sigma2
    cov_prod_np = cov_prod.cpu().numpy()
    covmean = linalg.sqrtm(cov_prod_np)
    if not np.isfinite(covmean).all():
        offset = np.eye(cov_prod_np.shape[0]) * 1e-6
        covmean = linalg.sqrtm(cov_prod_np + offset)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    covmean = torch.from_numpy(covmean).to(real_emb.device, dtype=real_emb.dtype)

    trace = torch.trace(sigma1 + sigma2 - 2 * covmean)
    fid = diff.dot(diff) + trace
    return float(fid.clamp(min=0).item())


def _mean_and_covariance(embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D tensor.")
    if embeddings.size(0) == 0:
        raise ValueError("Cannot compute statistics for empty embeddings.")

    embeddings = embeddings.to(dtype=torch.float64)
    mean = embeddings.mean(dim=0)
    if embeddings.size(0) == 1:
        cov = torch.eye(embeddings.size(1), dtype=embeddings.dtype, device=embeddings.device) * 1e-6
    else:
        diff = embeddings - mean
        cov = diff.T @ diff / (embeddings.size(0) - 1)
    return mean, cov


def filter_by_top_scores(
    keys: List[str],
    reference_texts: List[str],
    generated_texts: List[str],
    ranking_scores: List[float],
    top_n: int,
) -> Tuple[List[str], List[str], List[str]]:
    """Filter to top N caption pairs by score."""
    if top_n <= 0 or top_n >= len(keys):
        return keys, reference_texts, generated_texts
    
    # Create indices sorted by score (descending)
    sorted_indices = sorted(range(len(ranking_scores)), key=lambda i: ranking_scores[i], reverse=True)
    top_indices = sorted_indices[:top_n]
    
    filtered_keys = [keys[i] for i in top_indices]
    filtered_ref = [reference_texts[i] for i in top_indices]
    filtered_gen = [generated_texts[i] for i in top_indices]
    
    print(f"[caption_sim] Filtered to top {top_n} pairs by score")
    print(f"[caption_sim] Score range: {ranking_scores[top_indices[0]]:.4f} to {ranking_scores[top_indices[-1]]:.4f}")
    
    return filtered_keys, filtered_ref, filtered_gen


def run_metric(
    keys: Sequence[str],
    scores: Sequence[float],
    metric_name: str,
) -> MetricResult:
    result = MetricResult(per_pair=dict(zip(keys, map(float, scores))))
    summary = result.summary()
    pretty_summary = ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items())
    print(f"[caption_sim] {metric_name}: {pretty_summary}")
    return result


def attach_fid_summary(
    label: str,
    report_entry: Dict[str, Dict[str, float]],
    reference_groups: Dict[str, List[str]],
    generated_groups: Dict[str, List[str]],
    embed_func: Callable[[Sequence[str]], torch.Tensor],
) -> None:
    fid_scores = compute_fid_scores(reference_groups, generated_groups, embed_func)
    fid_result = run_metric(list(fid_scores.keys()), list(fid_scores.values()), label)
    report_entry["fid"] = fid_result.summary()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Caption similarity evaluation toolkit.")
    parser.add_argument("--reference", required=True, type=Path, help="Path to JSON file with ground-truth captions.")
    parser.add_argument("--generated", required=True, type=Path, help="Path to JSON file with generated captions.")
    parser.add_argument("--output", type=Path, help="Optional path to write a JSON report.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for encoder inference.")
    parser.add_argument(
        "--embedding-model",
        default="intfloat/e5-mistral-7b-instruct",
        help="Bi-encoder model used for sentence embedding similarity.",
    )
    parser.add_argument(
        "--embedding-fp16",
        action=argparse.BooleanOptionalAction,
        default=torch.cuda.is_available(),
        help="Run the embedding model in float16 when CUDA is available (disable via --no-embedding-fp16).",
    )
    parser.add_argument(
        "--bert-model",
        default="roberta-large",
        help="Backbone for vanilla BERTScore.",
    )
    parser.add_argument(
        "--bert-max-length",
        type=int,
        default=512,
        help="Maximum sequence length for vanilla BERTScore inputs (truncates longer captions).",
    )
    parser.add_argument(
        "--bert-num-layers",
        type=int,
        help="Override the number of layers to use for the vanilla BERTScore model (only needed for custom checkpoints).",
    )
    parser.add_argument(
        "--bio-bert-model",
        default="dmis-lab/biobert-base-cased-v1.1",
        help="Backbone for biology-tuned BERTScore.",
    )
    parser.add_argument(
        "--bio-bert-max-length",
        type=int,
        default=512,
        help="Maximum sequence length for biology BERTScore inputs.",
    )
    parser.add_argument(
        "--bio-bert-num-layers",
        type=int,
        default=12,
        help="Number of layers for the biology BERTScore model (BioBERT-base uses 12).",
    )
    parser.add_argument(
        "--clip-model",
        default="openai/clip-vit-large-patch14",
        help="CLIP checkpoint for text-text similarity.",
    )
    parser.add_argument(
        "--skip-embedding",
        action="store_true",
        help="Skip the sentence embedding (E5) similarity computation.",
    )
    parser.add_argument("--skip-bert", action="store_true", help="Skip vanilla BERTScore.")
    parser.add_argument("--skip-bio-bert", action="store_true", help="Skip biology BERTScore.")
    parser.add_argument("--skip-clip", action="store_true", help="Skip CLIP similarity.")
    parser.add_argument("--skip-rouge", action="store_true", help="Skip ROUGE overlap metrics.")
    parser.add_argument("--skip-fid", action="store_true", help="Skip FID computation.")
    parser.add_argument(
        "--fid-model",
        help="Optional additional embedding model for a standalone FID score (on top of per-metric FIDs).",
    )
    parser.add_argument(
        "--rouge-types",
        nargs="+",
        default=("rouge1", "rouge2", "rougeL"),
        help="Space-separated list of ROUGE variants to compute (e.g., rouge1 rougeLsum).",
    )
    parser.add_argument(
        "--rouge-use-stemmer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Porter stemming for ROUGE (disable via --no-rouge-use-stemmer).",
    )
    parser.add_argument(
        "--cross-evaluate",
        action="store_true",
        help="For each species, compute pairwise scores between every reference and generated caption (Cartesian product).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=0,
        help="If > 0, only process top N species (ranked by number of captions).",
    )
    parser.add_argument(
        "--top-n-by-score",
        type=int,
        default=0,
        help="If > 0, filter to top N caption pairs by similarity score after computing metrics.",
    )
    parser.add_argument(
        "--score-metric",
        default="sentence_embedding_similarity",
        choices=["sentence_embedding_similarity", "bert_score", "bio_bert_score", "clip_text_similarity"],
        help="Metric to use for ranking when using --top-n-by-score.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    needs_group_data = args.cross_evaluate or (not args.skip_fid) or bool(args.fid_model) or args.top_n > 0
    reference_groups = generated_groups = None
    if needs_group_data:
        reference_groups = load_caption_groups(args.reference)
        generated_groups = load_caption_groups(args.generated)
        
        # Filter to top N species if requested
        if args.top_n > 0:
            # Rank species by caption count (use reference groups)
            ranked_species = sorted(
                reference_groups.items(),
                key=lambda x: len(x[1]),
                reverse=True
            )
            print(f"[caption_sim] Filtering to top {args.top_n} species by caption count...")
            print(f"[caption_sim] Total species before filtering: {len(reference_groups)}")
            
            # Keep only top N
            top_species_set = set(species_id for species_id, _ in ranked_species[:args.top_n])
            reference_groups = {k: v for k, v in reference_groups.items() if k in top_species_set}
            generated_groups = {k: v for k, v in generated_groups.items() if k in top_species_set}
            
            print(f"[caption_sim] Processing {len(reference_groups)} species after filtering")
            if reference_groups:
                top_5 = list(reference_groups.items())[:5]
                print(f"[caption_sim] Top 5 species by caption count:")
                for i, (species_id, captions) in enumerate(top_5, 1):
                    print(f"  {i}. {species_id}: {len(captions)} captions")

    if args.cross_evaluate:
        if reference_groups is None or generated_groups is None:
            raise RuntimeError("Internal error: caption groups missing for cross evaluation.")
        keys, reference_texts, generated_texts = build_cross_pairs(reference_groups, generated_groups)
    else:
        reference = load_caption_dict(args.reference)
        generated = load_caption_dict(args.generated)
        keys = align_captions(reference, generated)
        reference_texts = [reference[k] for k in keys]
        generated_texts = [generated[k] for k in keys]

    report = {}

    # If filtering by score, compute the ranking metric first
    ranking_scores = None
    if args.top_n_by_score > 0:
        print(f"[caption_sim] Computing {args.score_metric} for ranking...")
        if args.score_metric == "sentence_embedding_similarity" and not args.skip_embedding:
            ranking_scores = compute_sentence_embedding_similarity(
                reference_texts,
                generated_texts,
                device=args.device,
                batch_size=args.batch_size,
                model_name=args.embedding_model,
                fp16=args.embedding_fp16,
            )
        elif args.score_metric == "bert_score" and not args.skip_bert:
            ranking_scores = compute_bert_score(
                reference_texts,
                generated_texts,
                device=args.device,
                model_name=args.bert_model,
                num_layers=args.bert_num_layers,
                max_length=args.bert_max_length,
            )
        elif args.score_metric == "bio_bert_score" and not args.skip_bio_bert:
            ranking_scores = compute_bert_score(
                reference_texts,
                generated_texts,
                device=args.device,
                model_name=args.bio_bert_model,
                num_layers=args.bio_bert_num_layers,
                max_length=args.bio_bert_max_length,
            )
        elif args.score_metric == "clip_text_similarity" and not args.skip_clip:
            ranking_scores = compute_clip_similarity(
                reference_texts,
                generated_texts,
                device=args.device,
                model_name=args.clip_model,
                batch_size=args.batch_size,
            )
        
        if ranking_scores:
            keys, reference_texts, generated_texts = filter_by_top_scores(
                keys, reference_texts, generated_texts, ranking_scores, args.top_n_by_score
            )

    if not args.skip_embedding:
        emb_scores = compute_sentence_embedding_similarity(
            reference_texts,
            generated_texts,
            device=args.device,
            batch_size=args.batch_size,
            model_name=args.embedding_model,
            fp16=args.embedding_fp16,
        )
        emb_result = run_metric(keys, emb_scores, "Sentence Embedding")
        summary = emb_result.summary()
        report["sentence_embedding_similarity"] = {
            "summary": summary,
            "model": args.embedding_model,
        }
        if not args.skip_fid and reference_groups is not None and generated_groups is not None:
            embedder = make_text_embedder(
                model_name=args.embedding_model,
                device=args.device,
                batch_size=args.batch_size,
                prefix=DEFAULT_EMBED_PREFIX,
                fp16=args.embedding_fp16,
                normalize=False,
            )
            attach_fid_summary(
                "Sentence Embedding FID",
                report["sentence_embedding_similarity"],
                reference_groups,
                generated_groups,
                embedder,
            )

    if not args.skip_bert:
        bert_scores = compute_bert_score(
            reference_texts,
            generated_texts,
            device=args.device,
            model_name=args.bert_model,
            num_layers=args.bert_num_layers,
            max_length=args.bert_max_length,
        )
        bert_result = run_metric(keys, bert_scores, "BERTScore")
        summary = bert_result.summary()
        report["bert_score"] = {
            "summary": summary,
            "model": args.bert_model,
        }
        if not args.skip_fid and reference_groups is not None and generated_groups is not None:
            embedder = make_text_embedder(
                model_name=args.bert_model,
                device=args.device,
                batch_size=args.batch_size,
                prefix=None,
                fp16=False,
                normalize=False,
            )
            attach_fid_summary(
                "BERTScore FID",
                report["bert_score"],
                reference_groups,
                generated_groups,
                embedder,
            )

    if not args.skip_rouge:
        rouge_scores = compute_rouge_scores(
            reference_texts,
            generated_texts,
            rouge_types=args.rouge_types,
            use_stemmer=args.rouge_use_stemmer,
        )
        rouge_summary: Dict[str, Dict[str, float]] = {}
        for rouge_type, scores in rouge_scores.items():
            result = run_metric(keys, scores, f"ROUGE {rouge_type.upper()}")
            rouge_summary[rouge_type] = result.summary()
        report["rouge"] = {
            "metrics": rouge_summary,
            "types": list(rouge_scores.keys()),
            "use_stemmer": args.rouge_use_stemmer,
        }

    if not args.skip_bio_bert:
        bio_scores = compute_bert_score(
            reference_texts,
            generated_texts,
            device=args.device,
            model_name=args.bio_bert_model,
            num_layers=args.bio_bert_num_layers,
            max_length=args.bio_bert_max_length,
        )
        bio_result = run_metric(keys, bio_scores, "Bio BERTScore")
        summary = bio_result.summary()
        report["bio_bert_score"] = {
            "summary": summary,
            "model": args.bio_bert_model,
        }
        if not args.skip_fid and reference_groups is not None and generated_groups is not None:
            embedder = make_text_embedder(
                model_name=args.bio_bert_model,
                device=args.device,
                batch_size=args.batch_size,
                prefix=None,
                fp16=False,
                normalize=False,
            )
            attach_fid_summary(
                "Bio BERTScore FID",
                report["bio_bert_score"],
                reference_groups,
                generated_groups,
                embedder,
            )

    if not args.skip_clip:
        clip_scores = compute_clip_similarity(
            reference_texts,
            generated_texts,
            device=args.device,
            model_name=args.clip_model,
            batch_size=args.batch_size,
        )
        clip_result = run_metric(keys, clip_scores, "CLIP Text")
        summary = clip_result.summary()
        report["clip_text_similarity"] = {
            "summary": summary,
            "model": args.clip_model,
        }
        if not args.skip_fid and reference_groups is not None and generated_groups is not None:
            embedder = make_clip_embedder(
                model_name=args.clip_model,
                device=args.device,
                batch_size=args.batch_size,
                normalize=False,
            )
            attach_fid_summary(
                "CLIP Text FID",
                report["clip_text_similarity"],
                reference_groups,
                generated_groups,
                embedder,
            )

    if not args.skip_fid and args.fid_model:
        embedder = make_text_embedder(
            model_name=args.fid_model,
            device=args.device,
            batch_size=args.batch_size,
            prefix=DEFAULT_EMBED_PREFIX,
            fp16=args.embedding_fp16,
            normalize=False,
        )
        fid_scores = compute_fid_scores(reference_groups, generated_groups, embedder)
        fid_result = run_metric(list(fid_scores.keys()), list(fid_scores.values()), f"FID ({args.fid_model})")
        summary = fid_result.summary()
        report[f"fid_{args.fid_model}"] = {
            "summary": summary,
            "model": args.fid_model,
        }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        summary = {"metrics": report}
        with args.output.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[caption_sim] Saved detailed report to {args.output}")


if __name__ == "__main__":  # pragma: no cover
    main()
