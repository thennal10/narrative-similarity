import argparse
import copy
import json
import random
import re
import pickle
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils import APIClient, EmbeddingClient

@dataclass(eq=False)
class Story:
    text: str
    model_name: str
    wp: str
    story_text: Optional[str] = None
    component_str: Optional[str] = None
    components: Optional[Any] = None


@dataclass
class EvalTask:
    custom_id: str
    prompt: str
    record: Dict[str, Any]
    force_json: bool = True
    max_tokens: int = 8096
    parse_mode: str = "json"  # "json" or "quality_text"
    trivial: bool = False # when ref is identical to A or B

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run story evaluation tasks.")
    parser.add_argument("--judgement-type", choices=["quality", "similarity"], default="similarity")
    parser.add_argument("--comparison-type", choices=["random", "promptwise"], default="promptwise")

    components_group = parser.add_mutually_exclusive_group()
    components_group.add_argument("--components", dest="components", action="store_true", default=False)
    components_group.add_argument("--no-components", dest="components", action="store_false")

    parser.add_argument("-s", "--story-dir", type=Path, default=Path("stories/open_source_seq"))
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("evals/reward_evals"))
    parser.add_argument("--quality-prompt-template-path", type=Path, default=Path("data/quality_eval_prompt.txt"))
    parser.add_argument(
        "--quality-pairwise-prompt-template-path",
        type=Path,
        default=Path("data/quality_pairwise_eval_prompt.txt"),
    )
    parser.add_argument("--similarity-prompt-template-path", type=Path, default=Path("data/similarity_eval_prompt.txt"))
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--start-prompt-index", type=int, default=0)
    backend_group = parser.add_mutually_exclusive_group(required=True)
    backend_group.add_argument(
        "-api",
        "--api",
        dest="judge_backend",
        action="store_const",
        const="api",
        help="Use API-based judge backend.",
    )
    backend_group.add_argument(
        "-rw",
        "--reward",
        dest="judge_backend",
        action="store_const",
        const="reward_model",
        help="Use local reward-model judge backend.",
    )
    backend_group.add_argument(
        "-emb",
        "--embedding",
        dest="judge_backend",
        action="store_const",
        const="embedding",
        help="Use embedding-based similarity judge backend.",
    )
    parser.add_argument("-m", "--eval-model", default="gpt-5-mini", help="Judge model when using API.")
    parser.add_argument("--embedding-model", default="google/gemini-embedding-001", help="Embedding model to use.")
    parser.add_argument(
        "--embedding-base-url",
        default=None,
        help="OpenAI-compatible embeddings endpoint, e.g. http://localhost:8000/v1 for vLLM.",
    )

    flex_group = parser.add_mutually_exclusive_group()
    flex_group.add_argument("--use-flex", dest="use_flex", action="store_true", default=False)
    flex_group.add_argument("--no-use-flex", dest="use_flex", action="store_false")

    parser.add_argument("--execution-mode", choices=["sync", "batch"], default="batch")

    wait_group = parser.add_mutually_exclusive_group()
    wait_group.add_argument(
        "--batch-wait-for-completion",
        dest="batch_wait_for_completion",
        action="store_true",
        default=True,
    )
    wait_group.add_argument(
        "--no-batch-wait-for-completion",
        dest="batch_wait_for_completion",
        action="store_false",
    )

    parser.add_argument("--batch-poll-interval", type=int, default=600)
    parser.add_argument("--reward-model-path", type=Path, default=Path("outputs/gemma3_4b_reward_model"))
    parser.add_argument("--reward-model-batch-size", type=int, default=8)
    parser.add_argument("--reward-model-max-length", type=int, default=2048)
    parser.add_argument("--reward-model-separator", default="\n\n")
    compact_group = parser.add_mutually_exclusive_group()
    compact_group.add_argument(
        "--index",
        dest="index_comparison_texts",
        action="store_true",
        default=False,
        help="Move repeated story/prompt text to metadata and store only indices in each comparison record.",
    )
    compact_group.add_argument(
        "--no-index",
        dest="index_comparison_texts",
        action="store_false",
    )
    parser.add_argument("--output-type", choices=["json", "jsonl"], default="jsonl")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_eval_path(args: argparse.Namespace) -> Path:
    if args.story_dir.is_file():
        safe_story_dir = args.story_dir.stem
    else:
        safe_story_dir = args.story_dir.as_posix().replace("/", "_")
    
    if args.judge_backend == "reward_model":
        judge_model = args.reward_model_path.as_posix().replace("/", "_")
    elif args.judge_backend == "embedding":
        judge_model = args.embedding_model.replace("/", "_")
    else:
        judge_model = args.eval_model
    
    path_parts = [args.judgement_type, args.comparison_type, judge_model, args.index_comparison_texts, args.max_prompts, safe_story_dir]
    out = args.out_dir / f"{'_'.join([str(part) for part in path_parts])}.{args.output_type}"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def is_eval_source_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in {".json", ".jsonl"}


def _looks_like_eval_record(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    has_story_pair = "story_a" in item and "story_b" in item
    has_similarity_ref = "ref" in item
    has_quality_wp = "wp" in item
    return has_story_pair and (has_similarity_ref or has_quality_wp)


def _slice_items(items: List[Any], args: argparse.Namespace) -> List[Any]:
    start = args.start_prompt_index
    if args.max_prompts is None:
        end = None
    else:
        end = start + args.max_prompts
    return items[start:end]


def load_eval_source_records(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    source_path = args.story_dir
    if not is_eval_source_file(source_path):
        raise ValueError(f"Expected a .json or .jsonl source file, got: {source_path}")

    source_metadata: Dict[str, Any] = {}
    records: List[Dict[str, Any]] = []

    if source_path.suffix.lower() == ".json":
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            if "comparisons" in payload and isinstance(payload["comparisons"], list):
                records = payload["comparisons"]
                source_metadata = {k: v for k, v in payload.items() if k != "comparisons"}
            elif _looks_like_eval_record(payload):
                records = [payload]
            else:
                raise ValueError("Unsupported JSON source format. Expected a list of records or a dict with 'comparisons'.")
        else:
            raise ValueError("Unsupported JSON source format.")
    else:
        with source_path.open("r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            return [], {}

        first = json.loads(lines[0])
        if _looks_like_eval_record(first):
            records.append(first)
            records.extend(json.loads(line) for line in lines[1:])
        else:
            source_metadata = first if isinstance(first, dict) else {}
            records.extend(json.loads(line) for line in lines[1:])

    records = [r for r in records if isinstance(r, dict)]
    records = _slice_items(records, args)
    return records, source_metadata


def load_stories(args: argparse.Namespace) -> Tuple[List[Story], int]:
    if args.story_dir.is_file():
        raise ValueError(f"load_stories expects a directory of story jsonl files, got file: {args.story_dir}")

    stories: List[Story] = []
    num_story_files = 0

    for story_json_path in sorted(args.story_dir.glob("*.jsonl")):
        with story_json_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        if not lines:
            continue

        metadata = json.loads(lines[0])
        num_story_files += 1

        start = 1 + args.start_prompt_index
        if args.max_prompts is None:
            end = None
        else:
            end = start + args.max_prompts

        for line in lines[start:end]:
            data = json.loads(line)
            for s in data["stories"]:
                story_text: str
                full_story_text: Optional[str] = None
                component_str: Optional[str] = None
                components_payload: Optional[Any] = None

                if isinstance(s, dict):
                    full_story_text = s.get("text") if isinstance(s.get("text"), str) else None
                    component_str = s.get("component_str") if isinstance(s.get("component_str"), str) else None
                    components_payload = s.get("components")

                    if args.components:
                        if component_str is None:
                            raise ValueError(
                                "No component_str found in story dict, but --components is enabled."
                            )
                        story_text = component_str
                    else:
                        if full_story_text is not None:
                            story_text = full_story_text
                        elif isinstance(s.get("story"), str):
                            story_text = s["story"]
                            full_story_text = s["story"]
                        elif component_str is not None:
                            # Fall back to component string when only components were saved.
                            story_text = component_str
                        else:
                            raise ValueError("Story dict missing both text/story and component_str fields.")
                else:
                    if args.components:
                        raise ValueError("No components found in story data, but --components is enabled.")
                    if not isinstance(s, str):
                        raise ValueError("Unsupported story item type; expected string or dict.")
                    story_text = s
                    full_story_text = s
                
                stories.append(
                    Story(
                        text=story_text,
                        model_name=metadata.get("model_name", "human"),
                        wp=data["wp"],
                        story_text=full_story_text,
                        component_str=component_str,
                        components=components_payload,
                    )
                )

    return stories, num_story_files


def build_similarity_tasks(stories: List[Story], prompt_template: str, args: argparse.Namespace) -> List[EvalTask]:
    wp_mod_stories: Dict[str, Dict[str, List[Story]]] = defaultdict(lambda: defaultdict(list))
    for s in stories:
        wp_mod_stories[s.wp][s.model_name].append(s)

    tasks: List[EvalTask] = []
    task_idx = 0

    for wp, model_to_stories in tqdm(wp_mod_stories.items(), desc="Building similarity tasks"):
        all_wp_stories = [s for model_stories in model_to_stories.values() for s in model_stories]

        for story_ref in all_wp_stories:
            story_pairs: List[Tuple[Story, Story]] = []

            if args.comparison_type == "promptwise":
                model_names = list(model_to_stories.keys())
                for m1, m2 in combinations(model_names, 2):
                    m1_candidates = [s for s in model_to_stories[m1] if s != story_ref]
                    m2_candidates = [s for s in model_to_stories[m2] if s != story_ref]
                    assert m1_candidates and m2_candidates, "Expected candidates for both models"
                    story_pairs.append((random.choice(m1_candidates), random.choice(m2_candidates)))

            elif args.comparison_type == "random":
                other_wp_groups = [g for other_wp, g in wp_mod_stories.items() if other_wp != wp]
                assert len(other_wp_groups) >= 2, "Expected at least 2 other writing prompts for random comparison"
                wp1_stories, wp2_stories = random.sample(other_wp_groups, 2)
                assert set(wp1_stories.keys()) == set(wp2_stories.keys()), "Missing models in one of the comparison WPs"
                for m1, m2 in combinations(wp1_stories.keys(), 2):
                    story_pairs.append((random.choice(wp1_stories[m1]), random.choice(wp2_stories[m2])))

            for story_a, story_b in story_pairs:
                assert story_a.text != story_b.text, "A and B stories should not be identical"
                
                # handle trivial cases down the line
                trivial = story_ref.text in [story_a.text, story_b.text]

                story_a, story_b = random.sample([story_a, story_b], 2)
                judge_prompt = prompt_template.format(
                    story_ref=story_ref.text,
                    story_a=story_a.text,
                    story_b=story_b.text,
                )

                record = {
                    "ref": {
                        "story": story_ref.story_text if story_ref.story_text is not None else story_ref.text,
                        "wp": story_ref.wp,
                        "model": story_ref.model_name,
                    },
                    "story_a": {
                        "story": story_a.story_text if story_a.story_text is not None else story_a.text,
                        "wp": story_a.wp,
                        "model": story_a.model_name,
                    },
                    "story_b": {
                        "story": story_b.story_text if story_b.story_text is not None else story_b.text,
                        "wp": story_b.wp,
                        "model": story_b.model_name,
                    },
                    "evaluation": None,
                }

                if story_ref.component_str is not None:
                    record["ref"]["component_str"] = story_ref.component_str
                if story_ref.components is not None:
                    record["ref"]["components"] = story_ref.components

                if story_a.component_str is not None:
                    record["story_a"]["component_str"] = story_a.component_str
                if story_a.components is not None:
                    record["story_a"]["components"] = story_a.components

                if story_b.component_str is not None:
                    record["story_b"]["component_str"] = story_b.component_str
                if story_b.components is not None:
                    record["story_b"]["components"] = story_b.components

                tasks.append(
                    EvalTask(
                        custom_id=f"eval-{task_idx}",
                        prompt=judge_prompt,
                        record=record,
                        force_json=True,
                        parse_mode="json",
                        trivial=trivial
                    )
                )
                task_idx += 1

    return tasks


def build_similarity_tasks_from_records(
    records: List[Dict[str, Any]],
    prompt_template: str,
    args: argparse.Namespace,
) -> List[EvalTask]:
    tasks: List[EvalTask] = []

    for task_idx, row in enumerate(records):
        ref = row.get("ref", {})
        story_a = row.get("story_a", {})
        story_b = row.get("story_b", {})

        if args.components:
            ref_text = ref["component_str"]
            story_a_text = story_a["component_str"]
            story_b_text = story_b["component_str"]
        else:
            ref_text = ref["story"]
            story_a_text = story_a["story"]
            story_b_text = story_b["story"]

        judge_prompt = prompt_template.format(
            story_ref=ref_text,
            story_a=story_a_text,
            story_b=story_b_text,
        )

        task_record = dict(row)
        task_record["evaluation"] = row.get("evaluation")

        tasks.append(
            EvalTask(
                custom_id=f"eval-{task_idx}",
                prompt=judge_prompt,
                record=task_record,
                force_json=True,
                parse_mode="json",
                trivial=ref_text in [story_a_text, story_b_text],
            )
        )

    return tasks


def build_quality_promptwise_tasks(stories: List[Story], prompt_template: str) -> List[EvalTask]:
    wp_to_stories: Dict[str, List[Story]] = defaultdict(list)
    for s in stories:
        wp_to_stories[s.wp].append(s)

    tasks: List[EvalTask] = []
    task_idx = 0

    for wp, wp_stories in tqdm(wp_to_stories.items(), desc="Building quality pairwise tasks"):
        for story_a, story_b in combinations(wp_stories, 2):
            if story_a.model_name == story_b.model_name:
                continue

            judge_prompt = prompt_template.format(
                writing_prompt=wp,
                story_a=story_a.text,
                story_b=story_b.text,
            )
            record = {
                "wp": wp,
                "story_a": {"story": story_a.text, "model": story_a.model_name},
                "story_b": {"story": story_b.text, "model": story_b.model_name},
                "evaluation": None,
            }

            tasks.append(
                EvalTask(
                    custom_id=f"eval-{task_idx}",
                    prompt=judge_prompt,
                    record=record,
                    force_json=True,
                    parse_mode="json",
                )
            )
            task_idx += 1

    return tasks


def build_quality_single_tasks(args: argparse.Namespace) -> Tuple[List[EvalTask], int]:
    quality_prompt_template = args.quality_prompt_template_path.read_text(encoding="utf-8")

    tasks: List[EvalTask] = []
    task_idx = 0
    num_story_files = 0

    for story_json_path in sorted(args.story_dir.glob("*.jsonl")):
        with story_json_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        if not lines:
            continue

        metadata = json.loads(lines[0])
        num_story_files += 1

        start = 1 + args.start_prompt_index
        if args.max_prompts is None:
            end = None
        else:
            end = start + args.max_prompts

        for line in tqdm(lines[start:end], desc=f"Building quality tasks: {metadata.get('model_name', 'unknown')}"):
            data = json.loads(line)
            wp = data["wp"]
            stories = data["stories"]

            word_range = metadata["word_range"]
            writing_prompt = metadata["prompt_template"].format(
                min_words=word_range[0],
                max_words=word_range[1],
                wp=wp,
            )

            for story in stories:
                judge_prompt = quality_prompt_template.format(
                    writing_prompt=writing_prompt,
                    test_model_response=story,
                )
                record = {
                    "metadata": metadata,
                    "story": story,
                    "wp": wp,
                    "evaluation": None,
                    "overall_impression": None,
                }

                tasks.append(
                    EvalTask(
                        custom_id=f"eval-{task_idx}",
                        prompt=judge_prompt,
                        record=record,
                        force_json=False,
                        parse_mode="quality_text",
                    )
                )
                task_idx += 1

    return tasks, num_story_files


def parse_eval_content(content: str, parse_mode: str) -> Any:
    if parse_mode == "json":
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"error": "JSONDecodeError", "raw_response": content}

    if parse_mode == "quality_text":
        overall_impression = re.search(r"Overall Impression: (\d+)", content)
        return {
            "raw_text": content,
            "overall_impression": overall_impression.group(1) if overall_impression else None,
        }

    return content


def apply_parsed_eval(task: EvalTask, parsed_eval: Any) -> Dict[str, Any]:
    record = task.record

    if task.parse_mode == "quality_text" and isinstance(parsed_eval, dict):
        record["evaluation"] = parsed_eval.get("raw_text")
        record["overall_impression"] = parsed_eval.get("overall_impression")
    else:
        record["evaluation"] = parsed_eval

    return record


def build_trivial_similarity_eval(task: EvalTask) -> Dict[str, Any]:
    ref_story = task.record["ref"]["story"]
    story_a = task.record["story_a"]["story"]
    story_b = task.record["story_b"]["story"]

    if ref_story == story_a and ref_story != story_b:
        pred = "A"
    elif ref_story == story_b and ref_story != story_a:
        pred = "B"
    elif ref_story == story_a and ref_story == story_b:
        pred = "A"
    else:
        raise ValueError("Task marked trivial but no equivalent candidate found.")

    return {
        "overall_similarity": pred,
        "bypassed": True,
    }


def run_sync(tasks: List[EvalTask], args: argparse.Namespace, client: APIClient) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    costs: List[float] = []

    with tqdm(tasks, desc="Evaluating (sync)") as pbar:
        for task in pbar:
            if task.trivial:
                parsed = build_trivial_similarity_eval(task)
                results.append(apply_parsed_eval(task, parsed))
                continue

            response, _, cost = client.generate(
                model=args.eval_model,
                prompt=task.prompt,
                reasoning="minimal",
                flex=args.use_flex,
                force_json=task.force_json,
                max_tokens=task.max_tokens,
                return_usage=True,
            )
            costs.append(cost)
            avg = sum(costs) / len(costs)
            predicted = avg * len(tasks)
            pbar.set_description(
                f"Evaluating (sync) | Cost/Eval: ${avg:.4f}, Est. Total: ${predicted:.2f}"
            )
            parsed = parse_eval_content(response, task.parse_mode)
            results.append(apply_parsed_eval(task, parsed))

    total = sum(costs)
    avg_sync = (total / len(costs)) if costs else 0.0
    print(f"Sync eval complete. Total cost: ${total:.4f} ({len(costs)} evals, avg ${avg_sync:.4f})")
    return results


def _batched(seq: Sequence[Any], n: int):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]

def run_reward_model(tasks: List[EvalTask], args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.judgement_type != "similarity":
        raise ValueError("Reward-model judging is currently supported only for similarity tasks.")


    reward_model_path = str(args.reward_model_path)
    tokenizer = AutoTokenizer.from_pretrained(reward_model_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(reward_model_path)
    model.to('cuda')
    model.eval()

    non_trivial_tasks: List[EvalTask] = []
    texts_a: List[str] = []
    texts_b: List[str] = []

    for task in tasks:
        if task.trivial:
            continue
        if args.components:
            ref_story = task.record["ref"]["component_str"]
            story_a = task.record["story_a"]["component_str"]
            story_b = task.record["story_b"]["component_str"]
        else:
            ref_story = task.record["ref"]["story"]
            story_a = task.record["story_a"]["story"]
            story_b = task.record["story_b"]["story"]
        non_trivial_tasks.append(task)
        texts_a.append(f"{ref_story}{args.reward_model_separator}{story_a}")
        texts_b.append(f"{ref_story}{args.reward_model_separator}{story_b}")

    def score_texts(texts: List[str]) -> List[float]:
        scores: List[float] = []
        for batch in tqdm(list(_batched(texts, args.reward_model_batch_size)), desc="Scoring with reward model", leave=False):
            encoded = tokenizer(
                batch,
                truncation=True,
                max_length=args.reward_model_max_length,
                padding=True,
                return_tensors="pt",
            )
            encoded = {k: v.to('cuda') for k, v in encoded.items()}

            with torch.no_grad():
                out = model(**encoded)
                logits = out.logits
                if logits.ndim == 2 and logits.shape[-1] == 1:
                    batch_scores = logits.squeeze(-1)
                else:
                    batch_scores = logits[..., -1]
            scores.extend(batch_scores.detach().float().cpu().tolist())
        return scores

    if non_trivial_tasks:
        scores_a = score_texts(texts_a)
        scores_b = score_texts(texts_b)
    else:
        scores_a = []
        scores_b = []

    results: List[Dict[str, Any]] = []
    non_trivial_idx = 0
    for task in tasks:
        if task.trivial:
            parsed = build_trivial_similarity_eval(task)
            results.append(apply_parsed_eval(task, parsed))
            continue

        a_score = scores_a[non_trivial_idx]
        b_score = scores_b[non_trivial_idx]
        non_trivial_idx += 1
        pred = "A" if a_score >= b_score else "B"
        parsed = {
            "overall_similarity": pred,
            "score_a": a_score,
            "score_b": b_score,
        }
        results.append(apply_parsed_eval(task, parsed))

    return results


def run_batch(tasks: List[EvalTask], eval_path: Path, args: argparse.Namespace, client: APIClient) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
    batch_dir = Path(".cache") / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    non_trivial_tasks = [t for t in tasks if not t.trivial]

    requests_payload = [
        {
            "custom_id": t.custom_id,
            "model": args.eval_model,
            "prompt": t.prompt,
            "temperature": 0.0,
            "max_tokens": t.max_tokens,
            "force_json": t.force_json,
        }
        for t in non_trivial_tasks
    ]

    batch_input_path = batch_dir / f"{eval_path.stem}_requests.jsonl"
    if non_trivial_tasks:
        batch_id = client.submit_batch(
            requests_or_file_id=requests_payload,
            filepath=str(batch_input_path),
            description=f"{args.judgement_type}:{args.comparison_type}:{args.eval_model}",
        )
        print(f"Submitted batch: {batch_id}")
    else:
        batch_id = "trivial-only"
        print("All tasks are trivial; skipped batch submission.")

    if not non_trivial_tasks:
        merged = [apply_parsed_eval(task, build_trivial_similarity_eval(task)) for task in tasks]
        return batch_id, merged

    if not args.batch_wait_for_completion:
        return batch_id, None

    batch_output_path = batch_dir / f"{eval_path.stem}_results_{batch_id}.jsonl"
    batch_results = client.wait_for_batch(
        batch_id=batch_id,
        poll_interval=args.batch_poll_interval,
        output_file=str(batch_output_path),
    )

    by_id = {r["custom_id"]: r for r in batch_results}
    merged: List[Dict[str, Any]] = []
    for task in tasks:
        if task.trivial:
            merged.append(apply_parsed_eval(task, build_trivial_similarity_eval(task)))
            continue

        item = by_id.get(task.custom_id)
        if item is None:
            parsed = {"error": "MissingBatchResult", "custom_id": task.custom_id}
        elif item.get("error"):
            parsed = {"error": "BatchItemError", "details": item["error"]}
        else:
            parsed = parse_eval_content(item.get("content", ""), task.parse_mode)

        merged.append(apply_parsed_eval(task, parsed))

    # compute cost from usage data
    pricing = client.PRICING_TABLE.get(args.eval_model, (0, 0))
    total_cost = 0.0
    for item in batch_results:
        usage = item.get("usage") or {}
        in_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
        out_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))
        cost = (in_tokens / 1e6) * pricing[0] + (out_tokens / 1e6) * pricing[1]
        cost /= 2 # batch is always half-cost
        total_cost += cost
    n = len(batch_results)
    avg = total_cost / n if n else 0
    print(f"Batch eval complete. Total cost: ${total_cost:.4f} ({n} evals, avg ${avg:.4f})")

    return batch_id, merged


def _index_text(value: Any, index_by_text: Dict[str, int], pool: List[str]) -> Any:
    if not isinstance(value, str):
        return value
    idx = index_by_text.get(value)
    if idx is None:
        idx = len(pool)
        index_by_text[value] = idx
        pool.append(value)
    return idx


def _index_component_payload(value: Any, index_by_payload: Dict[str, int], pool: List[Any]) -> Any:
    """Index any JSON-serializable component payload as a single pooled item."""
    if value is None:
        return value
    if isinstance(value, (str, int, float, bool)):
        key = json.dumps(value, ensure_ascii=False)
        idx = index_by_payload.get(key)
        if idx is None:
            idx = len(pool)
            index_by_payload[key] = idx
            pool.append(value)
        return idx
    if isinstance(value, (list, dict)):
        key = json.dumps(value, ensure_ascii=False, sort_keys=True)
        idx = index_by_payload.get(key)
        if idx is None:
            idx = len(pool)
            index_by_payload[key] = idx
            pool.append(value)
        return idx
    return value


def _safe_cache_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def load_embedding_cache(cache_path: Path) -> Dict[str, List[float]]:
    if not cache_path.exists():
        return {}
    with cache_path.open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid embedding cache format in {cache_path}")
    return payload


def save_embedding_cache(cache_path: Path, embedding_cache: Dict[str, List[float]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(embedding_cache, f, protocol=pickle.HIGHEST_PROTOCOL)


def compact_records_with_metadata(
    metadata: Dict[str, Any],
    records: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    story_pool: List[str] = []
    prompt_pool: List[str] = []
    components_pool: List[Any] = []
    story_index: Dict[str, int] = {}
    prompt_index: Dict[str, int] = {}
    components_index: Dict[str, int] = {}

    compacted: List[Dict[str, Any]] = []
    for row in records:
        item = copy.deepcopy(row)

        # Top-level story/prompt fields (quality-style records).
        if "story" in item:
            item["story"] = _index_text(item.get("story"), story_index, story_pool)
        if "components" in item:
            item["components"] = _index_component_payload(item.get("components"), components_index, components_pool)
        if "wp" in item:
            item["wp"] = _index_text(item.get("wp"), prompt_index, prompt_pool)
        if "prompt" in item:
            item["prompt"] = _index_text(item.get("prompt"), prompt_index, prompt_pool)

        # Nested story/prompt fields (similarity + pairwise quality).
        for section in ["ref", "story_a", "story_b"]:
            part = item.get(section)
            if not isinstance(part, dict):
                continue
            if "story" in part:
                part["story"] = _index_text(part.get("story"), story_index, story_pool)
            if "component_str" in part:
                part["component_str"] = _index_text(part.get("component_str"), story_index, story_pool)
            if "components" in part:
                part["components"] = _index_component_payload(part.get("components"), components_index, components_pool)
            if "wp" in part:
                part["wp"] = _index_text(part.get("wp"), prompt_index, prompt_pool)

        compacted.append(item)

    compacted_metadata = dict(metadata)
    compacted_metadata["indexed_comparison_texts"] = True
    compacted_metadata["story_pool"] = story_pool
    compacted_metadata["prompt_pool"] = prompt_pool
    compacted_metadata["components_pool"] = components_pool
    return compacted_metadata, compacted


def write_output(eval_path: Path, metadata: Dict[str, Any], records: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    if args.index_comparison_texts:
        if args.start_prompt_index > 0:
            raise ValueError("--index-comparison-texts requires --start-prompt-index=0 so metadata pools stay consistent.")
        metadata, records = compact_records_with_metadata(metadata, records)

    eval_path_type = "a" if args.start_prompt_index > 0 else "w"

    with eval_path.open(eval_path_type, encoding="utf-8") as out_f:
        if args.output_type == "jsonl":
            if args.start_prompt_index == 0:
                out_f.write(json.dumps(metadata, ensure_ascii=False) + "\n")
            for row in records:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            json.dump(metadata | {"comparisons": records}, out_f, ensure_ascii=False, indent=4)


def run_embeddings(tasks: List[EvalTask], args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Run embedding-based similarity evaluation using cosine similarity."""
    if args.judgement_type != "similarity":
        raise ValueError("Embedding-based judging is currently supported only for similarity tasks.")
    
    embedding_client = EmbeddingClient(
        model_name=args.embedding_model,
        base_url=args.embedding_base_url
    )
    results: List[Dict[str, Any]] = []
    cache_key = f"{args.embedding_model}__{args.embedding_base_url or 'default'}"
    cache_path = Path(".cache") / "embeddings" / f"{_safe_cache_key(cache_key)}.pkl"
    embedding_cache: Dict[str, List[float]] = load_embedding_cache(cache_path)

    print("Generating embeddings...")
    texts_to_embed: List[str] = []
    for task in tasks:
        if task.trivial:
            continue
        if args.components:
            texts_to_embed.extend(
                [
                    task.record["ref"]["component_str"],
                    task.record["story_a"]["component_str"],
                    task.record["story_b"]["component_str"],
                ]
            )
        else:
            texts_to_embed.extend(
                [
                    task.record["ref"]["story"],
                    task.record["story_a"]["story"],
                    task.record["story_b"]["story"],
                ]
            )

    unique_texts = [text for text in dict.fromkeys(texts_to_embed) if text not in embedding_cache]
    if unique_texts:
        for batch_texts in tqdm(list(_batched(unique_texts, 100)), desc="Embedding batches", leave=False):
            batch_embeddings = embedding_client.embed(tuple(batch_texts))
            if len(batch_embeddings) != len(batch_texts):
                raise ValueError(
                    f"Embedding batch size mismatch: got {len(batch_embeddings)} embeddings for {len(batch_texts)} texts."
                )
            embedding_cache.update({text: emb for text, emb in zip(batch_texts, batch_embeddings)})
            save_embedding_cache(cache_path, embedding_cache)
    else:
        # Keep the on-disk cache fresh even when no new embeddings were needed.
        if embedding_cache:
            save_embedding_cache(cache_path, embedding_cache)

    for task in tqdm(tasks, desc="Evaluating triplets"):
        if task.trivial:
            parsed = build_trivial_similarity_eval(task)
            results.append(apply_parsed_eval(task, parsed))
            continue
        
        if args.components:
            ref_story = task.record["ref"]["component_str"]
            story_a = task.record["story_a"]["component_str"]
            story_b = task.record["story_b"]["component_str"]
        else:
            ref_story = task.record["ref"]["story"]
            story_a = task.record["story_a"]["story"]
            story_b = task.record["story_b"]["story"]
        
        # Get embeddings from in-memory cache.
        ref_embedding = embedding_cache[ref_story]
        a_embedding = embedding_cache[story_a]
        b_embedding = embedding_cache[story_b]
        
        # Compute similarities
        sim_a = embedding_client.cosine_similarity(ref_embedding, a_embedding)
        sim_b = embedding_client.cosine_similarity(ref_embedding, b_embedding)
        
        # Determine winner
        pred = "A" if sim_a >= sim_b else "B"
        parsed = {
            "overall_similarity": pred,
            "similarity_a": float(sim_a),
            "similarity_b": float(sim_b),
        }
        results.append(apply_parsed_eval(task, parsed))
    
    print(f"Embedding eval complete. Evaluated {len(tasks)} comparisons, with {len(embedding_cache)} unique stories.")
    return results


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    client = APIClient(request_timeout=43_200 if args.use_flex else 300)

    eval_path = build_eval_path(args)

    if args.judgement_type == "similarity":
        similarity_template = args.similarity_prompt_template_path.read_text(encoding="utf-8")
        if is_eval_source_file(args.story_dir):
            source_records, _ = load_eval_source_records(args)
            num_story_files = 1
            print(f"Loaded {len(source_records)} prebuilt similarity records from {args.story_dir}.")
            tasks = build_similarity_tasks_from_records(source_records, similarity_template, args)
        else:
            if args.components:
                raise ValueError("COMPONENTS flag is set. Expecting component_str fields in story records for prompt construction.")
            stories, num_story_files = load_stories(args)
            print(f"Loaded {len(stories)} stories from {num_story_files} files.")
            tasks = build_similarity_tasks(stories, similarity_template, args)

    elif args.judgement_type == "quality" and args.comparison_type == "promptwise":
        quality_pairwise_template = args.quality_pairwise_prompt_template_path.read_text(encoding="utf-8")
        if is_eval_source_file(args.story_dir):
            source_records, _ = load_eval_source_records(args)
            num_story_files = 1
            print(f"Loaded {len(source_records)} prebuilt quality pairwise records from {args.story_dir}.")
            tasks = []
            for task_idx, row in enumerate(source_records):
                wp = row.get("wp")
                story_a = row.get("story_a", {})
                story_b = row.get("story_b", {})
                story_a_text = story_a.get("story")
                story_b_text = story_b.get("story")
                if not all(isinstance(x, str) for x in [wp, story_a_text, story_b_text]):
                    raise ValueError("Quality promptwise source records must include wp, story_a.story, and story_b.story.")

                judge_prompt = quality_pairwise_template.format(
                    writing_prompt=wp,
                    story_a=story_a_text,
                    story_b=story_b_text,
                )
                task_record = dict(row)
                task_record["evaluation"] = row.get("evaluation")
                tasks.append(
                    EvalTask(
                        custom_id=f"eval-{task_idx}",
                        prompt=judge_prompt,
                        record=task_record,
                        force_json=True,
                        parse_mode="json",
                    )
                )
        else:
            stories, num_story_files = load_stories(args)
            print(f"Loaded {len(stories)} stories from {num_story_files} files.")
            tasks = build_quality_promptwise_tasks(stories, quality_pairwise_template)

    elif args.judgement_type == "quality":
        tasks, num_story_files = build_quality_single_tasks(args)
        print(f"Built {len(tasks)} quality tasks from {num_story_files} files.")

    else:
        raise ValueError(f"Unsupported JUDGEMENT_TYPE: {args.judgement_type}")

    metadata = {
        "story_dir": args.story_dir.as_posix(),
        "comparison_type": args.comparison_type,
        "num_story_files": num_story_files,
        "seed": args.seed,
        "execution_mode": args.execution_mode,
        "eval_model": args.eval_model,
        "components": args.components,
        "judge_backend": args.judge_backend,
    }

    if not args.eval_model:
        records = [t.record for t in tasks]
        write_output(eval_path, metadata, records, args)
        print(f"Wrote {len(records)} unevaluated comparisons to {eval_path}")
        return

    if args.judge_backend == "reward_model":
        metadata["reward_model_path"] = str(args.reward_model_path)
        records = run_reward_model(tasks, args)
        write_output(eval_path, metadata, records, args)
        print(f"Wrote {len(records)} reward-model evaluated comparisons to {eval_path}")
        return

    if args.judge_backend == "embedding":
        metadata["embedding_model"] = args.embedding_model
        if args.embedding_base_url:
            metadata["embedding_base_url"] = args.embedding_base_url
        records = run_embeddings(tasks, args)
        write_output(eval_path, metadata, records, args)
        print(f"Wrote {len(records)} embedding-evaluated comparisons to {eval_path}")
        return

    if args.execution_mode == "sync":
        records = run_sync(tasks, args, client)
        write_output(eval_path, metadata, records, args)
        print(f"Wrote {len(records)} evaluated comparisons to {eval_path}")
        return

    if args.execution_mode == "batch":
        batch_id, records = run_batch(tasks, eval_path, args, client)
        metadata["batch_id"] = batch_id

        if records is None:
            pending_path = eval_path.with_suffix(".pending_batch.json")
            pending_path.write_text(json.dumps(metadata | {"tasks": len(tasks)}, indent=2), encoding="utf-8")
            print(f"Batch submitted ({batch_id}). Pending metadata written to {pending_path}")
            return

        write_output(eval_path, metadata, records, args)
        print(f"Batch complete. Wrote {len(records)} evaluated comparisons to {eval_path}")
        return

    raise ValueError(f"Unsupported EXECUTION_MODE: {args.execution_mode}")


if __name__ == "__main__":
    main()
