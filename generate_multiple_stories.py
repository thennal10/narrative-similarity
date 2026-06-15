import json
import random
import shutil
import subprocess
import sys
import tempfile
import pandas as pd
from argparse import ArgumentParser, BooleanOptionalAction
from pathlib import Path


parser = ArgumentParser(description='Generate stories round-robin across multiple models')
parser.add_argument('--models', nargs='+', required=True, help='List of model names to run in round-robin order')
parser.add_argument('--backend', choices=['local', 'openrouter'], default='local')
parser.add_argument('--is_chat', action='store_true')
parser.add_argument('--output-dir', default='stories')
parser.add_argument('--max-score', type=int, default=100)
parser.add_argument('--max-n', type=int, default=2)
parser.add_argument('--window', type=int, default=900)
parser.add_argument('--word-min', type=int, default=200)
parser.add_argument('--word-max', type=int, default=300)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--human-wp-path', default="stories/human_written_stories.jsonl")
parser.add_argument('--make-subdir', action='store_true', default=False)
parser.add_argument('--max-new-tokens', type=int, default=None)
parser.add_argument('--do-sample', action=BooleanOptionalAction, default=True)
parser.add_argument('--top-k', type=int, default=-1)
parser.add_argument('--top-p', type=float, default=1.0)
parser.add_argument('--temperature', type=float, default=1.0)
parser.add_argument('--request-timeout', type=int, default=300)
parser.add_argument('--resume-state', default=None, help='Path to a previous resume_state.json to resume from')
args = parser.parse_args()

models = args.models
backend = args.backend
is_chat = args.is_chat
output_dir = Path(args.output_dir)
max_n = args.max_n
wordrange = (args.word_min, args.word_max)
seed = args.seed
human_wp_path = args.human_wp_path
make_subdir = args.make_subdir
random.seed(seed)

def model_filename(model_name):
    if model_name == 'None':
        return 'human.jsonl'
    return f"{model_name.split('/')[-1]}.jsonl"

start_round = 0
start_model_idx = 0

# Resume support: load previous resume state if provided
if args.resume_state:
    resume_state_file = Path(args.resume_state)
    if not resume_state_file.exists():
        raise FileNotFoundError(f"Resume state file not found: {resume_state_file}")
    print(f"Resuming from {resume_state_file}")
    with open(resume_state_file, 'r', encoding='utf-8') as sf:
        state = json.load(sf)
    models = state.get('models', models)
    backend = state.get('backend', backend)
    wordrange = tuple(state.get('word_range', wordrange))
    max_n = state.get('max_n', max_n)
    seed = state.get('seed', seed)
    random.seed(seed)
    prompt_histories = state.get('prompt_histories', {})
    model_histories = state.get('model_histories', {})
    wp_list = list(prompt_histories.keys())
    temp_output_dir = resume_state_file.parent
    resume_state_path = resume_state_file
    # compute where to resume in round-robin
    start_round = state.get('round_idx', 0)
    last_model = state.get('model_name')
    if last_model and last_model in models:
        last_idx = models.index(last_model)
        start_model_idx = last_idx + 1
        if start_model_idx >= len(models):
            start_model_idx = 0
            start_round += 1
    else:
        start_model_idx = 0
    print(f"Will resume at round {start_round}, model index {start_model_idx}")
else:
    # Load prompts same way as generate_stories.py
    print(f"Loading prompts and stories from {human_wp_path}")
    with open(human_wp_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        config_line = json.loads(lines[0])
        wp_data = [json.loads(line) for line in lines[1:]]
    wp_groups = []
    for item in wp_data:
        wp = item['wp']
        stories = item['stories']
        upvotes = item.get('upvotes', [])
        data_dict = {
            'title': [wp] * len(stories),
            'body': stories,
            'score': upvotes if upvotes else [0] * len(stories),
            'parent_id': [f"human_{hash(wp)}"] * len(stories)
        }
        df_group = pd.DataFrame(data_dict)
        wp_groups.append((f"human_{hash(wp)}", df_group))
    print(f"Loaded {len(wp_groups)} writing prompts with human stories")

    wp_list = [grp['title'].iloc[0] for pid, grp in wp_groups]

    # histories: mapping prompt -> list of previous stories across all models, in order
    prompt_histories = {wp: [] for wp in wp_list}
    # per-model histories so we can write separate output files like generate_stories.py
    model_histories = {
        model: {wp: [] for wp in wp_list}
        for model in models
    }
    temp_output_dir = Path(tempfile.mkdtemp(prefix='generate_multiple_stories_'))
    resume_state_path = temp_output_dir / 'resume_state.json'

# Helper to call generate_stories.py for one model in single-shot mode using a per-prompt prev map
def call_generate_stories_single(model_name, prev_map, temp_output_dir):
    # write prev_map to temp file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json', encoding='utf-8') as tf:
        json.dump(prev_map, tf)
        tf.flush()
        tfname = tf.name
    cmd = [
        sys.executable,
        'generate_stories.py',
        model_name,
        '--single',
        '--prev-stories-file',
        tfname,
        '--backend',
        backend,
        '--output-dir',
        str(temp_output_dir),
        '--word-min',
        str(wordrange[0]),
        '--word-max',
        str(wordrange[1]),
        '--top-k',
        str(args.top_k),
        '--top-p',
        str(args.top_p),
        '--temperature',
        str(args.temperature),
        '--request-timeout',
        str(args.request_timeout),
    ]
    if args.max_new_tokens is not None:
        cmd.extend(['--max-new-tokens', str(args.max_new_tokens)])
    if is_chat:
        cmd.append('--is_chat')
    if args.do_sample:
        cmd.append('--do-sample')
    # remove empty args
    cmd = [c for c in cmd if c != '']
    print('Running:', ' '.join(cmd))
    subprocess.run(cmd, check=True)
    # read output file
    out_file = Path(temp_output_dir) / model_filename(model_name)
    if not out_file.exists():
        raise FileNotFoundError(f"Expected output file {out_file} not found")
    with open(out_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    # skip config line
    results = {}
    for line in lines[1:]:
        entry = json.loads(line)
        wp = entry['wp']
        stories = entry.get('stories')
        # If 'stories' key missing, skip; if present but empty, record empty string
        if stories is None:
            continue
        if isinstance(stories, list) and len(stories) == 0:
            results[wp] = ""
        else:
            results[wp] = stories[0]
    return results

# temp_output_dir and resume_state_path are set above (either from resume or newly created)

def write_resume_state(round_idx=None, model_name=None):
    state = {
        'round_idx': round_idx,
        'model_name': model_name,
        'models': models,
        'backend': backend,
        'word_range': wordrange,
        'max_score': args.max_score,
        'max_n': max_n,
        'window': args.window,
        'seed': seed,
        'prompt_histories': prompt_histories,
        'model_histories': model_histories,
    }
    with open(resume_state_path, 'w', encoding='utf-8') as state_file:
        json.dump(state, state_file, ensure_ascii=False, indent=2)

try:
    # Round-robin orchestration: A1, B1, C1, A2, B2, C2, ...
    for round_idx in range(start_round, max_n):
        print(f"Round {round_idx + 1}/{max_n}")
        # determine model iteration start for this round
        model_start = start_model_idx if round_idx == start_round else 0
        for mi in range(model_start, len(models)):
            model = models[mi]
            prev_map = {wp: prompt_histories.get(wp, []) for wp in wp_list}
            results = call_generate_stories_single(model, prev_map, temp_output_dir)
            for wp, story in results.items():
                prompt_histories.setdefault(wp, []).append(story)
                # ensure model_histories has structure in case resuming from older state
                model_histories.setdefault(model, {w: [] for w in wp_list})
                model_histories[model].setdefault(wp, []).append(story)
            write_resume_state(round_idx=round_idx, model_name=model)

    output_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        out_path = output_dir / model_filename(model)
        with open(out_path, 'w', encoding='utf-8') as f:
            config = {
                'model_name': None if model == 'None' else model,
                'config': {
                    'max_new_tokens': args.max_new_tokens,
                    'do_sample': args.do_sample,
                    'top_k': args.top_k,
                    'top_p': args.top_p,
                    'temperature': args.temperature,
                },
                'prompt_template': 'round-robin single-story generation with previous stories appended',
                'backend': backend,
                'word_range': wordrange,
                'max_score': args.max_score,
                'max_n': max_n,
                'window': args.window,
                'thinking': False,
                'seed': seed,
                'round_robin_models': models,
            }
            f.write(json.dumps(config, ensure_ascii=False) + "\n")
            for wp in wp_list:
                f.write(json.dumps({'wp': wp, 'stories': model_histories[model][wp]}, ensure_ascii=False) + "\n")

    shutil.rmtree(temp_output_dir, ignore_errors=True)
    print('Round-robin generation complete. Wrote one JSONL per model under:', output_dir)
except Exception:
    print(f"Preserving partial outputs and resume state in: {temp_output_dir}")
    print(f"Resume state: {resume_state_path}")
    raise
