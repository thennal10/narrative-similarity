import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tqdm import tqdm

from utils import APIClient


# ---------------------------
# Configuration
# ---------------------------
PROMPT_TEMPLATE_PATH = Path("data/extract_components_prompt.txt")
MODEL = "gpt-5"
USE_FLEX = False
MAX_TOKENS = 1200


client = APIClient(request_timeout=43_200 if USE_FLEX else 300)


def load_story_file(story_file):
    with story_file.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    if not lines:
        raise ValueError(f"Story file is empty: {story_file}")

    # Try to parse first line as metadata
    first_line_data = json.loads(lines[0])
    
    # Detect if first line is metadata or data
    # Metadata typically has keys like "story_dir", "comparison_type", "execution_mode", etc.
    # Data typically has "ref", "story_a", "story_b", "stories", etc.
    is_metadata = not any(
        key in first_line_data 
        for key in ["ref", "story_a", "story_b", "stories"]
    )
    
    if is_metadata:
        file_metadata = first_line_data
        start_idx = 1
    else:
        file_metadata = {}
        start_idx = 0

    records = []
    for line in lines[start_idx:]:
        data = json.loads(line)
        records.append(data)

    return file_metadata, records


def parse_components(content: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return {
            "error": "JSONDecodeError",
            "raw_response": content,
        }

    if not isinstance(parsed, dict):
        return {
            "error": "InvalidResponseType",
            "raw_response": content,
        }

    return {
        "theme": parsed.get("theme"),
        "events": parsed.get("events"),
        "outcome": parsed.get("outcome"),
    }


def extract_components_cached(story: str, model: str, cache: Dict) -> Tuple[Dict[str, Any], float]:
    """Extract components with in-memory caching. Returns (components, cost)."""
    # Use story and model as cache key
    cache_key = (story, model)
    
    if cache_key in cache:
        return cache[cache_key]
    
    prompt_template = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8")
    prompt = (
        f"{prompt_template.strip()}\n"
        "Here's the story:\n"
        f"{story}\n\n"
    )
    
    response, _, cost = client.generate(
        model=model,
        prompt=prompt,
        reasoning="minimal",
        flex=USE_FLEX,
        force_json=True,
        max_tokens=MAX_TOKENS,
        return_usage=True,
    )
    
    components = parse_components(response)
    result = (components, cost)
    cache[cache_key] = result
    return result


def detect_format(records: List[Dict]) -> str:
    """Detect if format is 'triplet' or 'standard'."""
    if not records:
        return "standard"
    
    first_record = records[0]
    if "ref" in first_record or "story_a" in first_record or "story_b" in first_record:
        return "triplet"
    elif "stories" in first_record:
        return "standard"
    else:
        return "unknown"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract theme/events/outcome components for stories in a JSONL file.")
    parser.add_argument("--story-file", type=Path, required=True, help="Input story JSONL file path.")
    parser.add_argument("--output-file", type=Path, required=True, help="Output JSONL file path.")
    parser.add_argument("--model", type=str, default=MODEL, help=f"Model to use (default: {MODEL}).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    source_metadata, records = load_story_file(args.story_file)
    print(f"Loaded {len(records)} records from {args.story_file}")

    # Create in-memory cache for this run
    cache = {}

    # Detect format
    file_format = detect_format(records)
    print(f"Detected format: {file_format}")

    if file_format == "triplet":
        records, costs = process_triplet_format(records, args, cache)
    elif file_format == "standard":
        records, costs = process_standard_format(records, args, cache)
    else:
        raise ValueError(f"Unknown file format detected")

    total_cost = sum(costs)

    source_metadata['components_extraction'] = {
        "model": args.model,
        "prompt_template": str(PROMPT_TEMPLATE_PATH),
    }

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with args.output_file.open("w", encoding="utf-8") as f:
        if source_metadata:
            f.write(json.dumps(source_metadata, ensure_ascii=False) + "\n")
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    
    print(f"Wrote output to {args.output_file}")
    print(f"Total API cost: ${total_cost:.2f}")


def process_standard_format(records, args, cache):
    """Process standard format with 'stories' field."""
    costs = []
    
    with tqdm(records, desc="Extracting components") as pbar:
        for i, rec in enumerate(pbar):
            if 'stories' not in rec:
                continue
            
            for j, story in enumerate(rec['stories']):
                if isinstance(story, dict) and "text" in story:
                    story_text = story["text"]
                else:
                    story_text = story
                
                components, cost = extract_components_cached(story_text, args.model, cache)
                costs.append(cost)
                
                avg = sum(costs) / len(costs) if costs else 0
                estimated_total = avg * len(records)
                pbar.set_description(
                    f"Extracting components | Cost/Story: ${avg:.4f}, Est. Total: ${estimated_total:.2f}"
                )

                component_str = f"Theme: {components['theme']}\nEvents: {components['events']}\nOutcome: {components['outcome']}"
                records[i]['stories'][j] = {
                    "text": story_text,
                    "components": components,
                    "component_str": component_str
                }
    
    return records, costs


def process_triplet_format(records, args, cache):
    """Process triplet format with ref, story_a, story_b fields."""
    costs = []
    story_keys = ["ref", "story_a", "story_b"]
    
    with tqdm(records, desc="Extracting components") as pbar:
        for rec in pbar:
            for key in story_keys:
                if key not in rec:
                    continue
                
                # Handle both cases: story is a string or a dict with "story" field
                if isinstance(rec[key], str):
                    story_text = rec[key]
                    rec[key] = {"story": story_text}
                elif isinstance(rec[key], dict) and "story" in rec[key]:
                    story_text = rec[key]["story"]
                else:
                    continue
                
                components, cost = extract_components_cached(story_text, args.model, cache)
                costs.append(cost)
                
                avg = sum(costs) / len(costs) if costs else 0
                estimated_total = avg * len(records)
                pbar.set_description(
                    f"Extracting components | Cost/Story: ${avg:.4f}, Est. Total: ${estimated_total:.2f}"
                )

                component_str = f"Theme: {components['theme']}\nEvents: {components['events']}\nOutcome: {components['outcome']}"
                rec[key]["components"] = components
                rec[key]["component_str"] = component_str
    
    return records, costs    
    

if __name__ == "__main__":
    main()
