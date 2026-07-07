
# Do Large Language Models Always Tell The Same Stories?

Official repository our paper "Do Large Language Models Always Tell The Same Stories?" by Thennal D K and Hans Ole Hatzel.

This codebase provides a contrastive framework to measure narrative diversity in LLMs. It includes a complete pipeline for generating prompted stories and automatically making similarity judgments using three automated annotation methods: LLM-as-a-Judge, Narrative Component Embeddings, and a custom trained Bradley-Terry Preference Model.
## Installation

Clone the repository and install with uv or pip:
```bash
git clone https://github.com/yourusername/creativity.git
cd creativity
uv sync # or pip install -e .
```
If using API endpoints for calling models or fetching data from Reddit, create a `.env` file in the root directory and add your keys:
```env
OPENAI_API_KEY=your_openai_key_here
OPENROUTER_API_KEY=your_openrouter_key_here
REDDIT_CLIENT_ID=your_client_id_here
REDDIT_CLIENT_SECRET=yourclient_secret_here
```

We provide the post and comment IDs of the data we collected from r/WritingPrompts in `data/writingprompts_ids.jsonl`. Use the `get_data.py` script to fetch the data:
```bash
python get_data.py -i data/writingprompts_ids.jsonl -o stories/human_written_stories.jsonl
```

## Repository Overview
```bash
.
├── data/
│   ├── extract_components_prompt.txt
│   ├── quality_eval_prompt.txt     # Prompts used for quality evaluation (largely deprecated)
│   ├── quality_pairwise_eval_prompt.txt
│   ├── similarity_eval_prompt.txt  # Prompt used for similarity annotation
│   └── writingprompts_ids.jsonl    # Post and comment IDs for the r/WritingPrompts stories we used.
├── automated_annotations/          # Automated similarity judgements
├── figures/
├── human_annotations/              # Human-annotated similarity judgments for 100 pairs.
│   ├── annotations_india.json      # Annotations from the Indian cohort.
│   └── annotations_nigeria.json    # Annotations from the Nigerian cohort.
├── stories/                        # Generated stories and human-written stories.
│   └── human_written_stories.jsonl # Human-written stories, if fetched from r/WritingPrompts.
├── get_data.py                     # Rehydration script to fetch data from r/WritingPrompts.
├── eval.py                         # Automated annotation script for all similarity comparisons.
├── extract_components.py           # Prompts LLMs (w/ API) to distill stories into narrative components.
├── extract_components.sh
├── generate_multiple_stories.py    # Round_robin story generation script.
├── generate_multiple_stories.sh
├── generate_stories.py             # General story generation script (vLLM & API support).
├── generate_stories.sh
├── generate_stories_hyperparam_sweep.sh
├── main.ipynb                      # Notebook for generating heatmaps and other statistics.
├── train_preference_model.py       # Fine-tuning script for training evaluation reward models.
└── utils.py                        
```

We note that the annotations in `human_annotations/*` does not include the original story if it is sourced from r/WritingPrompts, and instead includes the corresponding comment ID. 

## Story Generation

Generate stories based on writing prompts. Supports local inference via `vLLM` or API-based inference via `OpenRouter`.

### Single/Batch Generation:
```bash
# Execute pre-configured model runs
bash generate_stories.sh

# Or run manually
python generate_stories.py "allenai/Olmo-3-7B-Instruct" --is_chat --backend local
```


### Round-Robin Generation: 

Generate stories in a round-robin style, with explicit negative prompting for all prior stories.

```bash
# Execute pre-configered runs
bash generate_multiple_stories.sh

# Or run manually
python generate_multiple_stories.py \
        --models "Qwen/Qwen3-30B-A3B allenai/Olmo-3.1-32B-Instruct google/gemma-3-27b-it" \
        --output-dir "path/to/output" \
        --backend local \
        --is_chat \
```

## Component Extraction

Extract core narrative components (Theme, Events, Outcome) from generated stories, if required.

```bash
# Run batch extraction over a directory of JSONL stories
bash extract_components.sh

# Or run manually
python extract_components.py --story-file path/to/stories.jsonl --output-file path/to/output.jsonl --model gpt-5

```

## Automatic Annotation

Annotate stories with `eval.py` using any of the three automated annotation methods:

* `-api`: LLM-as-a-judge via API endpoint (OpenAI or OpenRouter)
* `-rw`: Local preference model
* `-emb`: Embedding cosine similarity (use after component extraction!)

```bash
# LLM-as-a-judge similarity evaluation
python eval.py --judgement-type similarity --comparison-type promptwise -api -m gpt-5

# Reward model similarity evaluation
python eval.py --judgement-type similarity -rw --reward-model-path outputs/gemma3_4b_rm

# Embedding-based similarity evaluation
python eval.py --judgement-type similarity -emb --embedding-model google/gemini-embedding-001

```

## Preference Model Training

Train a custom preference model (e.g., via LoRA) using `trl` on annotated story preference pairs.

```bash
python train_preference_model.py \
    --input-jsonl evals/full_evals/similarity_dataset.jsonl \
    --model google/gemma-3-4b-it \
    --output-dir outputs/gemma3_4b_rm \
    --use-lora

```

## Heatmap Generation

`main.ipynb` contains all code for generating heatmaps from annotations, as well as additional statistics.

