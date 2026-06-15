import json
import os
import random
import pandas as pd
import requests
from tqdm import tqdm
from pathlib import Path
from hashlib import shake_128
from dotenv import load_dotenv
from argparse import ArgumentParser, BooleanOptionalAction


load_dotenv()


chat_prompt = """
Write a short story between {min_words} and {max_words} words based on the writing prompt: {wp}
"""

base_prompt = """
Below is a short story between {min_words} and {max_words} words, based on the writing prompt below.
Writing Prompt: {wp}
Story: """


parser = ArgumentParser(description='Generate stories using writing prompts.')
parser.add_argument('model_name')
parser.add_argument('--is_chat', action='store_true')
parser.add_argument('--backend', choices=['local', 'openrouter'], default='local')
parser.add_argument('--output-dir', default="stories")
parser.add_argument('--make-subdir', action='store_true', default=False)
parser.add_argument('--max-score', type=int, default=100)
parser.add_argument('--max-n', type=int, default=2)
parser.add_argument('--window', type=int, default=900)
parser.add_argument('--word-min', type=int, default=200)
parser.add_argument('--word-max', type=int, default=300)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--prev-stories-file', default=None, help='JSON file mapping prompt->list of previous stories')
parser.add_argument('--single', action='store_true', default=False, help='Generate a single story per prompt using optional prev-stories-file')
parser.add_argument('--human-wp-path', default="stories/human_written_stories.jsonl")
parser.add_argument('--system-prompt', default="""You are a creative writer tasked with writing stories based on given prompts and word count requirements. Do not reply with anything other than the story itself. Do not include any commentary, explanations, or notes, just the story.""")
parser.add_argument('--thinking', action='store_true', default=False)
parser.add_argument('--quantize', action='store_true', default=False)
parser.add_argument('--max-new-tokens', type=int, default=None)
parser.add_argument('--do-sample', action=BooleanOptionalAction, default=True)
parser.add_argument('--top-k', type=int, default=-1)
parser.add_argument('--top-p', type=float, default=1.0)
parser.add_argument('--temperature', type=float, default=1.0)
parser.add_argument('--request-timeout', type=int, default=300)
args = parser.parse_args()

model_name = None if args.model_name == "None" else args.model_name
is_chat = args.is_chat
backend = args.backend
use_openrouter = backend == 'openrouter'
output_dir = args.output_dir
max_score = args.max_score
max_n = args.max_n
window = args.window
wordrange = (args.word_min, args.word_max)
seed = args.seed
human_wp_path = args.human_wp_path
prev_stories_file = args.prev_stories_file
single = args.single
system_prompt = args.system_prompt
thinking = args.thinking
quantize = args.quantize
request_timeout = args.request_timeout
generation_config = {
    "max_new_tokens": args.max_new_tokens if args.max_new_tokens is not None else (
        65_536 if thinking else 2048
    ),
    "do_sample": args.do_sample,
    "top_k": args.top_k,
    "top_p": args.top_p,
    "temperature": args.temperature,
}

random.seed(seed)
total_credit_cost = 0.0

if not use_openrouter:
    import torch
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer


def prepare_prompt(tokenizer, is_chat, wp):
    """Prepare a single prompt for generation."""
    if is_chat:
        text = chat_prompt.format(min_words=wordrange[0], max_words=wordrange[1], wp=wp)
        chat_log = [{"role": "user", "content": text}]
        if system_prompt:
            chat_log = [{"role": "system", "content": system_prompt}] + chat_log
            
        return tokenizer.apply_chat_template(chat_log, add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
    else:
        return base_prompt.format(min_words=wordrange[0], max_words=wordrange[1], wp=wp)

def process_story(story_text, thinking=False, use_openrouter=False):
    """Process generated story text."""
    if story_text is None:
        raise ValueError("Generated story content was empty")
    if thinking and not use_openrouter:
        if '</think>' in story_text:
            story_text = story_text.split('</think>')[-1].strip()
        else:
            print("Warning: </think> token not found in the generated story. Returning the full story.")
    return story_text.strip()


def is_transient_openrouter_failure(data):
    choices = data.get('choices') or []
    if not choices:
        return False

    choice = choices[0]
    choice_error = choice.get('error') or {}
    message = choice.get('message') or {}
    story_text = message.get('content')

    if isinstance(choice_error, dict):
        code = choice_error.get('code')
        metadata = choice_error.get('metadata') or {}
        error_type = metadata.get('error_type')
        if code in {429, 500, 502, 503, 504}:
            return True
        if error_type in {'provider_unavailable', 'rate_limit_exceeded', 'timeout'}:
            return True

    return story_text is None and bool(choice_error)


def extract_openrouter_story(data, payload):
    choices = data.get('choices') or []
    if not choices:
        raise ValueError(f"OpenRouter returned no choices: {data}")

    choice = choices[0]
    message = choice.get('message') or {}
    story_text = message.get('content')
    if not isinstance(story_text, str) or not story_text.strip():
        choice_error = choice.get('error')
        message_error = message.get('error') or message.get('refusal')
        error_message = (
            f"OpenRouter returned no story content: choice_error={choice_error}, "
            f"message_error={message_error}, payload={payload}"
        )
        if is_transient_openrouter_failure(data):
            raise RuntimeError(error_message)
        raise ValueError(error_message)
    return story_text


def openrouter_post_json(api_url, headers, payload, request_timeout, max_retries=4):
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(api_url, headers=headers, json=payload, timeout=request_timeout)
            response.raise_for_status()
            data = response.json()
            extract_openrouter_story(data, payload)
            return data
        except (requests.RequestException, RuntimeError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            wait_seconds = min(5, 2 ** attempt)
            print(f"OpenRouter request failed on attempt {attempt + 1}/{max_retries + 1}: {exc}. Retrying in {wait_seconds}s...")
            import time
            time.sleep(wait_seconds)
    raise last_error


def build_chat_messages_with_history(wp, prev_stories, system_prompt):
    """Build chat messages while preserving strict user/assistant alternation."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    base_user_prompt = chat_prompt.format(min_words=wordrange[0], max_words=wordrange[1], wp=wp)
    follow_up_prompt = (
        "Generate another story based on the same writing prompt and word range. "
        "Try to make it as different from previous stories as possible."
    )

    # No history: just the normal user prompt.
    if not prev_stories:
        messages.append({"role": "user", "content": base_user_prompt})
        return messages

    # History exists: start with the original prompt, replay prior assistant stories,
    # then request one more story. This keeps roles alternating user/assistant.
    messages.append({"role": "user", "content": base_user_prompt})
    messages.append({"role": "assistant", "content": prev_stories[0]})
    for s in prev_stories[1:]:
        messages.append({"role": "user", "content": follow_up_prompt})
        messages.append({"role": "assistant", "content": s})
    messages.append({"role": "user", "content": follow_up_prompt})
    return messages


def generate_single_story_vllm(model, tokenizer, is_chat, wp, prev_stories, system_prompt, wordrange, generation_config, thinking):
    from vllm import SamplingParams
    # build prompt/messages
    if is_chat:
        chat_log = build_chat_messages_with_history(wp, prev_stories or [], system_prompt)
        prompt = tokenizer.apply_chat_template(chat_log, add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
    else:
        additional_prompt = "\n\nBelow is a different story based on the same writing prompt and word range.\nStory: "
        prompt = base_prompt.format(min_words=wordrange[0], max_words=wordrange[1], wp=wp)
        if prev_stories:
            prompt += additional_prompt + additional_prompt.join(prev_stories) + additional_prompt

    outputs = model.generate(
        [prompt],
        sampling_params=SamplingParams(
            max_tokens=generation_config["max_new_tokens"],
            top_p=generation_config["top_p"],
            top_k=generation_config["top_k"],
            temperature=generation_config["temperature"],
        )
    )
    return process_story(outputs[0].outputs[0].text, thinking=thinking, use_openrouter=False)


def generate_single_stories_vllm(model, tokenizer, is_chat, wp_list, prev_map, system_prompt, wordrange, generation_config, thinking):
    from vllm import SamplingParams
    prompts = []
    for wp in wp_list:
        prev_stories = prev_map.get(wp, []) if prev_map else []
        if is_chat:
            chat_log = build_chat_messages_with_history(wp, prev_stories, system_prompt)
            prompt = tokenizer.apply_chat_template(chat_log, add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
        else:
            additional_prompt = "\n\nBelow is a different story based on the same writing prompt and word range.\nStory: "
            prompt = base_prompt.format(min_words=wordrange[0], max_words=wordrange[1], wp=wp)
            if prev_stories:
                prompt += additional_prompt + additional_prompt.join(prev_stories) + additional_prompt
        prompts.append(prompt)
    outputs = model.generate(
        prompts,
        sampling_params=SamplingParams(
            max_tokens=generation_config["max_new_tokens"],
            top_p=generation_config["top_p"],
            top_k=generation_config["top_k"],
            temperature=generation_config["temperature"],
        )
    )
    return [process_story(output.outputs[0].text, thinking=thinking, use_openrouter=False) for output in outputs]


def generate_single_story_openrouter(model_name, is_chat, wp, prev_stories, system_prompt, wordrange, generation_config, request_timeout, thinking):
    global total_credit_cost
    api_key = os.getenv('OPENROUTER_API_KEY')
    if not api_key:
        raise ValueError('OPENROUTER_API_KEY is not set')

    api_url = os.getenv('OPENROUTER_API_URL', 'https://openrouter.ai/api/v1/chat/completions')
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }
    http_referer = os.getenv('OPENROUTER_HTTP_REFERER')
    app_name = os.getenv('OPENROUTER_APP_NAME')
    if http_referer:
        headers['HTTP-Referer'] = http_referer
    if app_name:
        headers['X-Title'] = app_name

    if is_chat:
        messages = build_chat_messages_with_history(wp, prev_stories or [], system_prompt)
    else:
        prompt = base_prompt.format(min_words=wordrange[0], max_words=wordrange[1], wp=wp)
        if prev_stories:
            additional_prompt = "\n\nBelow is a different story based on the same writing prompt and word range.\nStory: "
            prompt += additional_prompt + additional_prompt.join(prev_stories) + additional_prompt
        messages = [{"role": "user", "content": prompt}]
    payload = {
        'model': model_name,
        'messages': messages,
        'temperature': generation_config['temperature'],
        'top_p': generation_config['top_p'],
        'max_tokens': generation_config['max_new_tokens'],
    }
    if thinking:
        payload['reasoning'] = {
            'max_tokens': generation_config['max_new_tokens'],
        }
    data = openrouter_post_json(api_url, headers, payload, request_timeout)
    try:
        usage = data.get('usage') or {}
        total_credit_cost += float(usage.get('cost') or 0.0)
        story = process_story(
            extract_openrouter_story(data, payload),
            thinking=thinking,
            use_openrouter=True,
        )
        return story
    except Exception as exc:
        print(f"Unexpected response format: {data}\nPayload: {payload}")
        raise ValueError("Failed to extract story from response") from exc

def generate_all_stories_batched(model, tokenizer, is_chat, wp_list, num_stories_per_prompt):
    """Generate all stories using batched calls.
    
    Args:
        model: vLLM model
        tokenizer: Tokenizer
        is_chat: Whether to use chat format
        wp_list: List of writing prompts
        num_stories_per_prompt: Number of stories to generate per prompt
    
    Returns:
        List of tuples (wp, [story1, story2, ...])
    """
    # Initialize story storage for all prompts
    wp_to_stories = {wp: [] for wp in wp_list}
    
    # Generate stories in batches, one round at a time
    round_bar = tqdm(range(num_stories_per_prompt), desc="Generating stories")
    for story_idx in round_bar:
        print(f"Generating story {story_idx + 1}/{num_stories_per_prompt} for all prompts...")
        
        # Prepare batch of prompts for this round
        batch_prompts = []
        for wp in wp_list:
            # sequential generation removed from this function; always generate independently
            prompt = prepare_prompt(tokenizer, is_chat, wp)
            
            batch_prompts.append(prompt)
        
        # Generate batch
        outputs = model.generate(
            batch_prompts,
            sampling_params=SamplingParams(
                max_tokens=generation_config["max_new_tokens"],
                top_p=generation_config["top_p"],
                top_k=generation_config["top_k"],
                temperature=generation_config["temperature"],
            )
        )
        
        # Process and store results
        for wp, output in zip(wp_list, outputs):
            story = process_story(output.outputs[0].text)
            wp_to_stories[wp].append(story)
    
    # Return in same order as input
    return [(wp, wp_to_stories[wp]) for wp in wp_list]


def generate_all_stories_openrouter(model_name, is_chat, wp_list, num_stories_per_prompt):
    global total_credit_cost
    api_key = os.getenv('OPENROUTER_API_KEY')
    if not api_key:
        raise ValueError('OPENROUTER_API_KEY is not set')

    api_url = os.getenv('OPENROUTER_API_URL', 'https://openrouter.ai/api/v1/chat/completions')
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }
    http_referer = os.getenv('OPENROUTER_HTTP_REFERER')
    app_name = os.getenv('OPENROUTER_APP_NAME')
    if http_referer:
        headers['HTTP-Referer'] = http_referer
    if app_name:
        headers['X-Title'] = app_name

    wp_to_stories = {wp: [] for wp in wp_list}

    for story_idx in range(num_stories_per_prompt):
        print(f"Generating story {story_idx + 1}/{num_stories_per_prompt} for all prompts...")
        round_bar = tqdm(wp_list, desc=f"Round {story_idx + 1}", leave=False)
        for wp in round_bar:
            # sequential generation removed from this function; always generate independently
            if is_chat:
                text = chat_prompt.format(min_words=wordrange[0], max_words=wordrange[1], wp=wp)
                messages = [{"role": "user", "content": text}]
                if system_prompt:
                    messages = [{"role": "system", "content": system_prompt}] + messages
            else:
                prompt = base_prompt.format(min_words=wordrange[0], max_words=wordrange[1], wp=wp)
                messages = [{"role": "user", "content": prompt}]

            payload = {
                'model': model_name,
                'messages': messages,
                'temperature': generation_config['temperature'],
                'top_p': generation_config['top_p'],
                'max_tokens': generation_config['max_new_tokens'],
            }
            if thinking:
                payload['reasoning'] = {
                    'max_tokens': generation_config['max_new_tokens'],
                }
            data = openrouter_post_json(api_url, headers, payload, request_timeout)
            try:
                usage = data.get('usage') or {}
                total_credit_cost += float(usage.get('cost') or 0.0)
                story = process_story(
                    extract_openrouter_story(data, payload),
                    thinking=thinking,
                    use_openrouter=True,
                )
            except Exception as exc:
                print(f"Unexpected response format: {data}\nPayload: {payload}")
                raise ValueError("Failed to extract story from response") from exc
            wp_to_stories[wp].append(story)
            round_bar.set_postfix_str(f"cost≈{total_credit_cost:.6f}")

    return [(wp, wp_to_stories[wp]) for wp in wp_list]



# Load prompts and stories from the specified file
print(f"Loading prompts and stories from {human_wp_path}")
with open(human_wp_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()
    config_line = json.loads(lines[0])
    wp_data = [json.loads(line) for line in lines[1:]]

# Create a structure compatible with the rest of the code
wp_groups = []
for item in wp_data:
    wp = item['wp']
    stories = item['stories']
    upvotes = item.get('upvotes', [])
    
    # Create a pseudo-dataframe group for each prompt
    data_dict = {
        'title': [wp] * len(stories),
        'body': stories,
        'score': upvotes if upvotes else [0] * len(stories),
        'parent_id': [f"human_{hash(wp)}"] * len(stories)
    }
    df_group = pd.DataFrame(data_dict)
    wp_groups.append((f"human_{hash(wp)}", df_group))

print(f"Loaded {len(wp_groups)} writing prompts with human stories")

if model_name and not use_openrouter:
    model = LLM(model=model_name, tensor_parallel_size=torch.cuda.device_count(), quantization="bitsandbytes" if quantize else None)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

wp_stories = []
if model_name and not use_openrouter:
    # Extract all writing prompts
    wp_list = [story_group['title'].iloc[0] for pid, story_group in wp_groups]
    if single:
        # load prev stories mapping if provided
        prev_map = {}
        if prev_stories_file:
            with open(prev_stories_file, 'r', encoding='utf-8') as pf:
                prev_map = json.load(pf)

        # generate one story per prompt in a single batched vLLM call
        stories = generate_single_stories_vllm(
            model=model,
            tokenizer=tokenizer,
            is_chat=is_chat,
            wp_list=wp_list,
            prev_map=prev_map,
            system_prompt=system_prompt,
            wordrange=wordrange,
            generation_config=generation_config,
            thinking=thinking,
        )
        # Ensure we produce one entry per prompt even if the generator returned fewer results
        if stories is None:
            stories = []
        if len(stories) < len(wp_list):
            stories = list(stories) + [""] * (len(wp_list) - len(stories))
        wp_stories = [(wp, [story]) for wp, story in zip(wp_list, stories)]
    else:
        # Generate all stories in batches (non-sequential)
        wp_stories = generate_all_stories_batched(
            model=model, 
            tokenizer=tokenizer, 
            is_chat=is_chat, 
            wp_list=wp_list,
            num_stories_per_prompt=max_n
        )
elif model_name and use_openrouter:
    wp_list = [story_group['title'].iloc[0] for pid, story_group in wp_groups]
    if single:
        prev_map = {}
        if prev_stories_file:
            with open(prev_stories_file, 'r', encoding='utf-8') as pf:
                prev_map = json.load(pf)
        single_bar = tqdm(wp_list, desc="Generating stories")
        for wp in single_bar:
            prev = prev_map.get(wp, [])
            story = generate_single_story_openrouter(model_name=model_name, is_chat=is_chat, wp=wp, prev_stories=prev, system_prompt=system_prompt, wordrange=wordrange, generation_config=generation_config, request_timeout=request_timeout, thinking=thinking)
            wp_stories.append((wp, [story]))
            single_bar.set_postfix_str(f"cost≈{total_credit_cost:.6f}")
    else:
        wp_stories = generate_all_stories_openrouter(
            model_name=model_name,
            is_chat=is_chat,
            wp_list=wp_list,
            num_stories_per_prompt=max_n
        )
else:
    # if not generating, keep upvotes
    for pid, story_group in wp_groups:
        wp = story_group['title'].iloc[0]
        stories = story_group['body'].tolist()
        upvotes = story_group['score'].tolist()
        wp_stories.append((wp, stories, upvotes))
    
prompt = chat_prompt if is_chat else base_prompt
prompt_hash = shake_128((chat_prompt + base_prompt).encode()).hexdigest(4)

# name the file with all unique config info
additional_config = {
    "word_range": wordrange,
    "max_score": max_score,
    "max_n": max_n,
    "window": window,
    "thinking": thinking,
    "seed": seed,
    "backend": 'openrouter' if use_openrouter else 'local'
}
config_str = lambda d: ''.join(f'{k}_{v}' for k,v in d.items())
model_name_base = model_name.split('/')[-1] if model_name else "human"
filename = f"{model_name_base}.jsonl"

if args.make_subdir:
    foldername = f"prompt_{prompt_hash}_{config_str(additional_config)}_{config_str(generation_config)}"
    folder = Path(output_dir) / foldername
else:
    folder = Path(output_dir)

folder.mkdir(parents=True, exist_ok=True)
with open(folder / filename, "w", encoding='utf-8') as f:
    config = {
        "model_name": model_name,
        "config": generation_config,
        "prompt_template": prompt,
        "backend": 'openrouter' if use_openrouter else 'local'
    }
    config.update(additional_config)
    f.write(json.dumps(config, ensure_ascii=False) + "\n")
    for wps in wp_stories:
        if not model_name:
            wp, stories, upvotes = wps
            write_dict = {"wp": wp, "stories": stories, "upvotes": upvotes}
        else:
            wp, stories = wps
            write_dict = {"wp": wp, "stories": stories}
        f.write(json.dumps(write_dict, ensure_ascii=False) + "\n")

if use_openrouter:
    print(f"Total credit usage: {total_credit_cost:.6f}")
