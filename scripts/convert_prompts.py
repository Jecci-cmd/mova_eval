#!/usr/bin/env python3
"""
Convert prompt metadata files to the flat prompts.json format expected by MOVA eval scripts.

Supports three input formats:
  1. Nested prompt_meta_json ({category: {item_id: {prompt: "..."}}})
     - Matches video files by prompt text embedded in filenames
  2. generation_state.json ({jobs: [{file_path: "...", prompt: "..."}]})
  3. Flat JSON that is already in the correct format

Usage:
    # From nested prompt_meta_json with video directory:
    python convert_prompts.py --prompt_meta_json benchmark.json --video_dir /path/to/videos --output prompts.json

    # From generation_state.json:
    python convert_prompts.py --generation_state generation_state.json --output prompts.json

    # From a flat JSON (just validate and copy):
    python convert_prompts.py --flat_prompts existing_prompts.json --output prompts.json
"""

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple


def convert_from_generation_state(gs_path: str) -> Dict[str, str]:
    """Convert generation_state.json to flat prompts.json."""
    with open(gs_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    jobs = data.get('jobs', [])
    prompts = {}
    for job in jobs:
        file_path = job.get('file_path', '')
        prompt = job.get('prompt', '')
        if not file_path:
            continue
        # Use basename without .mp4 extension as key
        basename = os.path.basename(file_path)
        stem = basename[:-4] if basename.endswith('.mp4') else basename
        prompts[stem] = prompt

    return prompts


def _normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, replace non-alphanumeric with underscores, collapse."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9]', '_', text)
    text = re.sub(r'_+', '_', text).strip('_')
    return text


def _extract_prompt_from_filename(stem: str) -> str:
    """Extract the prompt text portion from a video filename stem.

    Handles patterns:
    - 00000000_video_In_a_bright_classroom_a_woman__step105000_seed55
    - clip_HASH_video_In_a_bright_classroom_step105000_seed55
    - simple_video_name  (fallback)
    """
    # Remove step and seed suffix: _stepNNNN_seedNN
    text = re.sub(r'_step\d+_seed\d+.*$', '', stem)
    # Remove numeric prefix: 00000000_video_ or clip_HASH_video_
    text = re.sub(r'^\d+_video_', '', text)
    text = re.sub(r'^clip_\w+_video_', '', text)
    # Remove trailing underscores
    text = text.strip('_')
    return text


def _match_by_filename_text(
    video_files: List[str],
    all_items: List[Tuple[str, str, str]],
) -> Dict[str, str]:
    """Match video files to prompt items by comparing text in filenames to prompt text.

    Returns a dict mapping video stem to prompt text.
    """
    # Build a lookup: normalized_prompt_prefix -> (category, item_id, full_prompt)
    # Use first N characters for matching (filenames truncate at ~60 chars)
    MATCH_LEN = 40  # match on first 40 chars of normalized text

    prompt_lookup: Dict[str, Tuple[str, str, str]] = {}
    for category, item_id, prompt in all_items:
        norm = _normalize_text(prompt)[:MATCH_LEN]
        if norm and norm not in prompt_lookup:
            prompt_lookup[norm] = (category, item_id, prompt)

    # Also build full-text lookup for exact matching
    full_lookup: Dict[str, Tuple[str, str, str]] = {}
    for category, item_id, prompt in all_items:
        norm = _normalize_text(prompt)
        if norm:
            full_lookup[norm] = (category, item_id, prompt)

    prompts = {}
    for vf in video_files:
        stem = vf[:-4]  # remove .mp4
        filename_text = _extract_prompt_from_filename(stem)
        norm_filename = _normalize_text(filename_text)

        if not norm_filename:
            continue

        # Strategy 1: prefix match
        matched = False
        prefix = norm_filename[:MATCH_LEN]
        if prefix in prompt_lookup:
            _, _, prompt = prompt_lookup[prefix]
            prompts[stem] = prompt
            matched = True

        # Strategy 2: check if any prompt's normalized text starts with the filename text
        if not matched:
            for norm_prompt, (cat, item_id, prompt) in full_lookup.items():
                if norm_prompt.startswith(norm_filename[:30]) or norm_filename.startswith(norm_prompt[:30]):
                    prompts[stem] = prompt
                    matched = True
                    break

    return prompts


def _match_videos_to_items(video_dir: str, meta_dict: dict, prompt_field: str = 'video_prompt') -> Dict[str, str]:
    """Match video files in video_dir to items in the nested meta_dict.

    Strategy:
    1. Match by prompt text embedded in video filenames (primary method)
    2. Fall back to sequential index matching
    """
    video_files = sorted([f for f in os.listdir(video_dir) if f.endswith('.mp4')])
    if not video_files:
        return {}

    # Flatten all items with their category
    all_items = []  # (category, item_id, prompt)
    for category, items in meta_dict.items():
        if not isinstance(items, dict):
            continue
        for item_id, item_data in items.items():
            if not isinstance(item_data, dict):
                continue
            prompt = item_data.get(prompt_field, '') or item_data.get('video_prompt', '') or item_data.get('prompt', '')
            if prompt:
                all_items.append((category, item_id, prompt))

    if not all_items:
        return {}

    # Primary: match by filename text
    prompts = _match_by_filename_text(video_files, all_items)

    # Fallback: match by sequential index for unmatched videos
    for vf in video_files:
        stem = vf[:-4]
        if stem in prompts:
            continue
        idx_match = re.match(r'^(\d+)_', stem)
        if idx_match:
            idx = int(idx_match.group(1))
            if idx < len(all_items):
                _, _, prompt = all_items[idx]
                prompts[stem] = prompt

    return prompts


def convert_from_prompt_meta_json(meta_path: str, video_dir: Optional[str] = None, prompt_field: str = 'video_prompt') -> Dict[str, str]:
    """Convert nested prompt_meta_json to flat prompts.json.

    If video_dir is provided, matches video files to prompt items.
    If not, creates a flat dict using "category/item_id" as keys.

    prompt_field: which field to extract from each item (default: 'video_prompt',
    falls back to 'prompt' if the field is missing).
    """
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta_dict = json.load(f)

    if video_dir and os.path.isdir(video_dir):
        return _match_videos_to_items(video_dir, meta_dict, prompt_field)

    # No video directory: create flat dict with category/item_id keys
    prompts = {}
    for category, items in meta_dict.items():
        if not isinstance(items, dict):
            continue
        for item_id, item_data in items.items():
            if not isinstance(item_data, dict):
                continue
            prompt = item_data.get(prompt_field, '') or item_data.get('video_prompt', '') or item_data.get('prompt', '')
            if prompt:
                key = f"{category}/{item_id}"
                prompts[key] = prompt

    return prompts


def main():
    parser = argparse.ArgumentParser(
        description="Convert prompt metadata to flat prompts.json format."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        '--prompt_meta_json', type=str,
        help='Nested benchmark JSON ({category: {item_id: {prompt: "..."}}})'
    )
    group.add_argument(
        '--generation_state', type=str,
        help='generation_state.json ({jobs: [{file_path: "...", prompt: "..."}]})'
    )
    group.add_argument(
        '--flat_prompts', type=str,
        help='Already-flat prompts JSON (just validate and output)'
    )

    parser.add_argument(
        '--video_dir', type=str, default=None,
        help='Directory of .mp4 files (required with --prompt_meta_json for filename matching)'
    )
    parser.add_argument(
        '--output', '-o', type=str, default=None,
        help='Output path for prompts.json (default: <video_dir>/prompts.json or stdout)'
    )
    parser.add_argument(
        '--prompt_field', type=str, default='video_prompt',
        help='Field to extract from each item in prompt_meta_json (default: video_prompt). '
             'Falls back to "prompt" if the specified field is missing.'
    )

    args = parser.parse_args()

    if args.prompt_meta_json:
        prompts = convert_from_prompt_meta_json(args.prompt_meta_json, args.video_dir, args.prompt_field)
    elif args.generation_state:
        prompts = convert_from_generation_state(args.generation_state)
    elif args.flat_prompts:
        with open(args.flat_prompts, 'r', encoding='utf-8') as f:
            prompts = json.load(f)

    if not prompts:
        print("[WARN] No prompts extracted. Check your input files.", file=sys.stderr)
        sys.exit(1)

    # Determine output path
    output_path = args.output
    if output_path is None and args.video_dir:
        output_path = os.path.join(args.video_dir, 'prompts.json')

    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(prompts, f, ensure_ascii=False, indent=2)
        print(f"[OK] Wrote {len(prompts)} prompts to {output_path}")
    else:
        json.dump(prompts, sys.stdout, ensure_ascii=False, indent=2)
        print()


if __name__ == '__main__':
    main()
