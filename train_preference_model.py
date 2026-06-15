import argparse
import importlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from datasets import Dataset
from trl import RewardConfig, RewardTrainer


def parse_overall_preference(overall_similarity: Any) -> Optional[str]:
    """Return 'A' or 'B' from evaluation.overall_similarity, else None."""
    if overall_similarity is None:
        return None

    text = str(overall_similarity).strip().upper()
    if not text:
        return None

    # Handles values like: "A+", "B (strong)", "A - very strong", etc.
    m = re.match(r"^\s*([AB])\b", text)
    if m:
        return m.group(1)

    # Fallback if label appears later in text.
    m = re.search(r"\b([AB])\b", text)
    return m.group(1) if m else None


def get_story_text(obj: Any) -> Optional[str]:
    if isinstance(obj, dict):
        story = obj.get("story")
        return story if isinstance(story, str) and story.strip() else None
    if isinstance(obj, str) and obj.strip():
        return obj
    return None


def convert_row_to_preference(row: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """
    Convert a labeled row into TRL RewardTrainer format:
    {
      "prompt": <reference story>,
      "chosen": <better candidate>,
      "rejected": <worse candidate>
    }

    Supported formats:
      1) full-evals: {ref, story_a, story_b, evaluation.overall_similarity}
      2) SemEval: {anchor_text, text_a, text_b, text_a_is_closer}
      3) preference: {prompt, chosen, rejected} (pass-through)
    """
    # Try format 1: full-evals
    ref_story = get_story_text(row.get("ref"))
    story_a = get_story_text(row.get("story_a"))
    story_b = get_story_text(row.get("story_b"))

    if ref_story and story_a and story_b:
        eval_obj = row.get("evaluation") if isinstance(row.get("evaluation"), dict) else {}
        preference = parse_overall_preference(eval_obj.get("overall_similarity"))
        if preference in {"A", "B"}:
            chosen = story_a if preference == "A" else story_b
            rejected = story_b if preference == "A" else story_a
            return {
                "prompt": ref_story,
                "chosen": chosen,
                "rejected": rejected,
            }

    # Try format 2: SemEval
    ref_story = get_story_text(row.get("anchor_text"))
    story_a = get_story_text(row.get("text_a"))
    story_b = get_story_text(row.get("text_b"))

    if ref_story and story_a and story_b:
        text_a_is_closer = row.get("text_a_is_closer")
        if isinstance(text_a_is_closer, bool):
            preference = "A" if text_a_is_closer else "B"
            chosen = story_a if preference == "A" else story_b
            rejected = story_b if preference == "A" else story_a
            return {
                "prompt": ref_story,
                "chosen": chosen,
                "rejected": rejected,
            }

    # Try format 3: already-converted preference rows
    prompt = row.get("prompt")
    chosen = row.get("chosen")
    rejected = row.get("rejected")
    if isinstance(prompt, str) and isinstance(chosen, str) and isinstance(rejected, str):
        if prompt.strip() and chosen.strip() and rejected.strip():
            return {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }

    return None


def convert_full_eval_row_to_preference(row: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Deprecated: use convert_row_to_preference instead."""
    return convert_row_to_preference(row)


def row_mentions_any_model(obj: Any, model_names: Optional[Set[str]]) -> bool:
    """Recursively search for any model name in the object (case-insensitive).
    This is conservative: it scans all string values in the JSON-like row.
    """
    if not model_names:
        return False
    if isinstance(obj, dict):
        for v in obj.values():
            if row_mentions_any_model(v, model_names):
                return True
        return False
    if isinstance(obj, list):
        for v in obj:
            if row_mentions_any_model(v, model_names):
                return True
        return False
    if isinstance(obj, str):
        s = obj.lower()
        for m in model_names:
            if m.lower() in s:
                return True
    return False


def load_excluded_stories(path: Optional[Path]) -> Set[str]:
    """Load story texts from the annotation JSON file to exclude."""
    if not path:
        return set()
    path = Path(path)
    if not path.exists():
        print(f"Warning: exclusion file {path} not found; no stories excluded.")
        return set()

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    excluded: Set[str] = set()
    for row in data:
        if not isinstance(row, dict):
            continue
        for item in (row.get("ref"), row.get("story_a"), row.get("story_b")):
            story = get_story_text(item)
            if story:
                excluded.add(story.strip())

    print(f"Loaded {len(excluded)} excluded story texts from {path.name}.")
    return excluded


def load_preference_dataset(
    jsonl_paths: List[Path],
    excluded_models: Optional[Set[str]] = None,
    excluded_stories: Optional[Set[str]] = None,
) -> Dataset:
    """Load preference pairs from one or more JSONL files."""
    if isinstance(jsonl_paths, Path):
        jsonl_paths = [jsonl_paths]
    
    examples: List[Dict[str, str]] = []
    total_skipped = 0

    for jsonl_path in jsonl_paths:
        skipped = 0
        skipped_by_model = 0
        skipped_by_excluded_story = 0
        file_examples = 0

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)

                # Skip rows that mention any excluded model
                if excluded_models and row_mentions_any_model(row, excluded_models):
                    skipped += 1
                    skipped_by_model += 1
                    continue

                # Skip rows that contain any story in excluded_stories
                if excluded_stories:
                    ref_story = get_story_text(row.get("ref"))
                    story_a = get_story_text(row.get("story_a"))
                    story_b = get_story_text(row.get("story_b"))
                    if {ref_story, story_a, story_b} & excluded_stories:
                        skipped += 1
                        skipped_by_excluded_story += 1
                        continue

                converted = convert_row_to_preference(row)
                if converted is None:
                    skipped += 1
                    continue
                examples.append(converted)
                file_examples += 1

        print(f"  {jsonl_path.name}: {file_examples} pairs (skipped {skipped})")
        if skipped_by_model:
            print(f"    skipped {skipped_by_model} pairs mentioning excluded model(s)")
        if skipped_by_excluded_story:
            print(f"    skipped {skipped_by_excluded_story} pairs due to annotation overlap")
        total_skipped += skipped

    if not examples:
        raise ValueError(
            "No valid preference examples were found. "
            "Check the input file format. Supported formats: full-evals, SemEval, or prompt/chosen/rejected."
        )

    print(f"Total: {len(examples)} preference pairs (skipped {total_skipped}).")
    return Dataset.from_list(examples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a preference model from labeled preferences with TRL.")
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        nargs="+",
        default=[
            Path("evals/full_evals/similarity_promptwise_gpt-5_None_stories_olmo_models.jsonl"),
            Path("evals/full_evals/similarity_promptwise_gpt-5_None_stories_open_source_models.jsonl"),
            Path("evals/full_evals/similarity_promptwise_gpt-5_None_stories_closed_source.jsonl")
            ],
        help="Path(s) to one or more labeled JSONL files (full-evals, SemEval, or prompt/chosen/rejected format).",
    )
    parser.add_argument(
        "--exclude-base-models",
        type=str,
        default="allenai/Olmo-3-1025-7B",
        help="Comma-separated model names to exclude (case-insensitive).",
    )
    parser.add_argument(
        "--exclude-annotation-file",
        type=Path,
        default=Path("evals/annotation/similarity_promptwise_gpt-5-mini_None_stories_annotation_models.json"),
        help="Path to an annotation JSON/JSONL file whose stories should be excluded.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="google/gemma-3-4b-it",
        help="Base model/checkpoint to train as a preference model.",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/gemma3_4b_rm")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--eval-ratio", type=float, default=0.02)
    parser.add_argument("--max-length", type=int, default=8192)

    # Optional LoRA/PEFT settings
    parser.add_argument("--use-lora", action="store_true", help="Enable LoRA fine-tuning via PEFT.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha scaling.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names to target with LoRA.",
    )
    args = parser.parse_args()

    # Ensure input_jsonl is a list
    input_jsonl_list = args.input_jsonl if isinstance(args.input_jsonl, list) else [args.input_jsonl]
    
    print(f"Loading {len(input_jsonl_list)} JSONL file(s)...")
    # Build exclusion sets
    excluded_models = set([m.strip() for m in args.exclude_base_models.split(",") if m.strip()])
    excluded_stories = load_excluded_stories(args.exclude_annotation_file)

    dataset = load_preference_dataset(input_jsonl_list, excluded_models, excluded_stories)

    if len(dataset) > 10 and 0 < args.eval_ratio < 1:
        split = dataset.train_test_split(test_size=args.eval_ratio, seed=42)
        train_dataset = split["train"]
        eval_dataset = split["test"]
    else:
        train_dataset = dataset
        eval_dataset = None

    config = RewardConfig(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.logging_steps if eval_dataset is not None else None,
        save_strategy="epoch",
        max_length=args.max_length,
        remove_unused_columns=False,
    )

    peft_config = None
    if args.use_lora:
        try:
            peft_mod = importlib.import_module("peft")
        except ImportError as e:
            raise ImportError(
                "LoRA requested but 'peft' is not installed. Install it with: pip install peft"
            ) from e

        LoraConfig = getattr(peft_mod, "LoraConfig")
        TaskType = getattr(peft_mod, "TaskType")

        target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
        if not target_modules:
            raise ValueError("--lora-target-modules produced an empty list. Please provide valid module names.")

        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            modules_to_save=["score"],
            bias="none",
        )
        print(
            "LoRA enabled: "
            f"r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}, "
            f"targets={target_modules}"
        )

    trainer = RewardTrainer(
        model=args.model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()