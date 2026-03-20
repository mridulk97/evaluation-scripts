#!/usr/bin/env python3
"""
Summarize multiple captions per species into a single consolidated description.

Given a JSON caption file (structured like the BioAdapter datasets), this script groups
captions by species and uses an open-weight instruction-tuned LLM to produce one caption
per species. Each summary focuses on visual morphology (colors, textures, shapes, etc.)
and ignores background context, following the prompt specification below.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set HuggingFace cache directory for all downloads
# CACHE_DIR = "/projects/ml4science/HF_CACHE"
CACHE_DIR = "/common/data/models"
os.environ["HF_HOME"] = CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = CACHE_DIR
os.environ["HF_HUB_CACHE"] = CACHE_DIR
os.environ["HUGGINGFACE_HUB_CACHE"] = CACHE_DIR

# DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DEFAULT_MODEL = "/common/data/models/meta-llama--Llama-3.1-8B-Instruct"

PROMPT_INSTRUCTIONS = (
    "You are a scientific image captioner. Output a single caption that summarizes all captions "
    "for this species, focusing ONLY on visible morphological traits such as colors, textures, "
    "patterns, markings, shapes, and distinctive anatomical features. Ignore backgrounds, lighting, "
    "and non-visual context. Provide just the summary caption without any additional commentary."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize per-species captions with an open-weight LLM.")
    parser.add_argument("--input", required=True, type=Path, help="Path to caption JSON file.")
    parser.add_argument("--output", required=True, type=Path, help="Where to save the summary JSON.")
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL,
        help="HF Hub model id or local path for the LLM (default: meta-llama/Meta-Llama-3-8B-Instruct).",
    )
    parser.add_argument(
        "--max-captions",
        type=int,
        default=40,
        help="Maximum number of captions per species to include in the prompt (0 = use all).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Generation length for summaries.")
    parser.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling cutoff.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--top-n",
        type=int,
        default=0,
        help="If > 0, only process top N species (ranked by number of captions) and save to separate file.",
    )
    parser.add_argument(
        "--top-n-output",
        type=Path,
        default=None,
        help="Output file for top-N species subset (default: adds '_top{N}' to output filename).",
    )
    return parser.parse_args()


def load_species_captions(path: Path) -> Dict[str, List[str]]:
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    groups: Dict[str, List[str]] = {}
    if isinstance(payload, dict):
        iterable = payload.items()
    elif isinstance(payload, list):
        iterable = enumerate(payload)
    else:
        raise ValueError(f"Unsupported caption file format: {type(payload)}")

    for key, value in iterable:
        species_id = str(key)
        captions = list(_collect_texts(value, key_hint=species_id))
        if captions:
            groups[species_id] = captions
    return groups


def _collect_texts(value, key_hint: str) -> Iterable[str]:
    if isinstance(value, str):
        yield value
        return
    if isinstance(value, dict):
        for candidate in ("caption", "text", "description", "prompt"):
            if candidate in value:
                yield str(value[candidate])
                return
        for subkey, subvalue in value.items():
            yield from _collect_texts(subvalue, key_hint=f"{key_hint}/{subkey}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            yield from _collect_texts(item, key_hint=f"{key_hint}[{idx}]")
        return
    raise ValueError(f"Unable to extract caption text for key '{key_hint}' (type: {type(value)})")


def load_model(model_name: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto" if device.startswith("cuda") else None,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model.config.pad_token_id = tokenizer.pad_token_id

    return tokenizer, model


def build_prompt(species_id: str, captions: List[str]) -> List[Dict[str, str]]:
    caption_lines = "\n".join(f"- {cap.strip()}" for cap in captions)
    user_message = (
        "Output a single caption that encapsulates all the core features from each caption that captures the visible morphological traits like colors, patterns, shapes, markings, textures, and distinctive parts and ignore the background."
        "Provide just the summary caption without any additional commentary.\n\n"
        f"Captions:\n{caption_lines}\n\n"
    )
    return [
        {"role": "system", "content": PROMPT_INSTRUCTIONS},
        {"role": "user", "content": user_message},
    ]


def clean_summary(text: str) -> str:
    """Remove assistant-style prefixes and leading commentary."""
    text = text.strip()
    if not text:
        return text

    # Strip common chat prefixes like "assistant" or role tags
    text = re.sub(r"^(assistant|Assistant)\s*:?(\s+|$)", "", text)

    # Remove leading commentary such as "Here is..."
    text = re.sub(
        r"^(here\s+is\s+(?:a|the)?\s*summary[^:]*:?)\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Collapse multiple blank lines and trim once more
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " ".join(lines).strip()


def summarize_species(
    species_id: str,
    captions: List[str],
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    messages = build_prompt(species_id, captions)
    prompt = tokenizer.apply_chat_template(messages, return_tensors="pt").to(device)
    generated = model.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=temperature > 0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    output = generated[0][prompt.shape[-1]:]
    text = tokenizer.decode(output, skip_special_tokens=True).strip()
    return clean_summary(text)


def main() -> None:
    args = parse_args()
    species_captions = load_species_captions(args.input)
    if not species_captions:
        raise ValueError(f"No captions found in {args.input}")

    # Rank species by number of captions (most to least)
    ranked_species = sorted(species_captions.items(), key=lambda x: len(x[1]), reverse=True)
    print(f"Loaded {len(ranked_species)} species")
    print(f"Caption counts: min={len(ranked_species[-1][1])}, max={len(ranked_species[0][1])}")
    
    # Filter to top N if specified
    if args.top_n > 0:
        print(f"\nFiltering to top {args.top_n} species by caption count...")
        ranked_species = ranked_species[: args.top_n]
        print(f"Processing {len(ranked_species)} species")
        
        # Show top species
        print("\nTop 10 species by caption count:")
        for i, (species_id, captions) in enumerate(ranked_species[:10], 1):
            print(f"  {i}. {species_id}: {len(captions)} captions")

    tokenizer, model = load_model(args.model_name, args.device)
    model.to(args.device)

    summaries = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for species_id, captions in tqdm(ranked_species, desc="Summarizing species"):
        if args.max_captions > 0 and len(captions) > args.max_captions:
            captions = captions[: args.max_captions]
        summary = summarize_species(
            species_id,
            captions,
            tokenizer,
            model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        summaries[species_id] = summary

        # Update the JSON file after each species
        with args.output.open("w", encoding="utf-8") as fh:
            json.dump({"summaries": summaries, "model": args.model_name}, fh, indent=2)

    print(f"[summarize_captions] Saved summaries for {len(summaries)} species to {args.output}")
    
    # Save top-N to separate file if requested
    if args.top_n > 0:
        if args.top_n_output:
            top_n_path = args.top_n_output
        else:
            # Auto-generate filename
            stem = args.output.stem
            suffix = args.output.suffix
            top_n_path = args.output.parent / f"{stem}_top{args.top_n}{suffix}"
        
        top_n_data = {
            "summaries": summaries,
            "model": args.model_name,
            "top_n": args.top_n,
            "total_species": len(species_captions),
        }
        
        with top_n_path.open("w", encoding="utf-8") as fh:
            json.dump(top_n_data, fh, indent=2)
        
        print(f"[summarize_captions] Saved top {args.top_n} to {top_n_path}")


if __name__ == "__main__":
    main()
