import os
import time
import json
import logging
import requests
import numpy as np
import pandas as pd
from functools import cache
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

class APIClient:
    """
    Client for interacting with LLM API endpoints (OpenAI or other).
    Mimics eqbench usage: we have 'test' vs 'judge' model_type references.
    """

    PRICING_TABLE = { # cost per 1M tokens for (input, output)
        "gpt-5-nano": (0.05, 0.4),
        "gpt-5-mini": (0.0125, 1),
        "gpt-5": (1.25, 10),
        "gpt-5.1": (1.25, 10),
        "gpt-5.4": (2.5, 15)
    }

    def __init__(self, request_timeout=240, max_retries=3, retry_delay=5):
        self.api_key = os.getenv("JUDGE_API_KEY", os.getenv("OPENAI_API_KEY"))
        self.base_url = os.getenv("JUDGE_API_URL", os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/responses"))

        self.request_timeout = int(os.getenv("REQUEST_TIMEOUT", request_timeout))
        self.max_retries = int(os.getenv("MAX_RETRIES", max_retries))
        self.retry_delay = int(os.getenv("RETRY_DELAY", retry_delay))

        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        logging.debug(f"Initialized API client with URL: {self.base_url}")

    def generate(self, model, prompt, temperature = 0.0, max_tokens = 8096, min_p = 0.1, flex=False, force_json=False, system=None, reasoning=None, return_usage=False):
        """
        Generic chat-completion style call.  We allow an optional random seed block.
        """
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages = [{"role": "system", "content": system}] + messages
        
        for attempt in range(self.max_retries):
            response = {}
            try:
                payload = {
                    "model": model,
                    "input": messages,
                    "temperature": temperature,
                    "max_output_tokens": max_tokens                    
                }
                if min_p != None and model != 'o3' and self.base_url != 'https://api.openai.com/v1/responses':
                    # Only use min_p for the test model (not judge).
                    # If your test model doesn't support min_p, you may need to
                    # disable this here. Alternatively you could use openrouter
                    # which will automatically omit unsupported params.
                    payload['min_p'] = min_p
                if self.base_url == 'https://api.openai.com/v1/responses':
                    try:
                        del payload['min_p']
                    except:
                        pass
                
                if model == 'o3':
                    # o3 has special reqs via the openai api
                    del payload['max_tokens']
                    payload['max_completion_tokens'] = max_tokens
                    payload['temperature'] = 1
                if model in ['gpt-5-2025-08-07', 'gpt-5-mini-2025-08-07', 'gpt-5-nano-2025-08-07']:
                    payload['reasoning_effort']="minimal"
                    del payload['max_tokens']
                    payload['max_completion_tokens'] = max_tokens
                    payload['temperature'] = 1

                if model in ['gpt-5-chat-latest']:
                    del payload['max_tokens']
                    payload['max_completion_tokens'] = max_tokens
                    payload['temperature'] = 1
                if model in ['gpt-5-nano', 'gpt-5-mini', 'gpt-5', 'gpt-5.1', 'gpt-5.4']: # NEW
                    del payload['temperature']
                    if flex:
                        payload['service_tier'] = 'flex'
                
                if reasoning:
                    if model in ['gpt-5', 'gpt-5.1'] and reasoning == 'minimal':
                        payload['reasoning'] = {"effort": "none"}
                    payload['reasoning'] = {"effort": reasoning}
                
                if force_json:
                    payload['text']= {"format": {"type": "json_object"}}
                    
                response = requests.post(
                    self.base_url,
                    headers=self.headers,
                    json=payload,
                    timeout=self.request_timeout
                )
                response.raise_for_status()
                data = response.json()
                content = data["output"][-1]["content"][0]["text"]
                # strip out any <think> blocks if the model yields that
                if '<think>' in content and "</think>" in content:
                    post_think = content.find('</think>') + len("</think>")
                    content = content[post_think:]
                if '<reasoning>' in content and "</reasoning>" in content:
                    post_think = content.find('</reasoning>') + len("</reasoning>")
                    content = content[post_think:]
                if return_usage: 
                    usage = data.get("usage", {})                    
                    cost_input = (usage.get('input_tokens', 0) / 10**6) * self.PRICING_TABLE[model][0]
                    cost_output = (usage.get('output_tokens', 0) / 10**6) * self.PRICING_TABLE[model][1]
                    total_cost = cost_input + cost_output
                    if flex:
                        total_cost /= 2  # flex tier is 1/2 price
                    return content, usage, total_cost
                else:
                    return content
            except requests.exceptions.Timeout:
                logging.warning(f"Request timed out on attempt {attempt+1}/{self.max_retries}")
            except requests.exceptions.HTTPError as e:
                logging.error(e)
                if response:
                    print(response)
                if e.response.status_code == 429:
                    logging.warning("Rate limit. Backing off.")
                    time.sleep(self.retry_delay * (attempt + 1))
                    continue
            except Exception as e:
                logging.error(e)
                logging.warning(f"Error on attempt {attempt+1}/{self.max_retries}: {str(e)}")

            time.sleep(self.retry_delay)

        raise RuntimeError(f"Failed to generate text after {self.max_retries} attempts")

    # ------------------------------------------------------------------ #
    #  Batch processing                                                    #
    # ------------------------------------------------------------------ #

    def _get_batch_base_url(self):
        """Derive the base API URL for batch endpoints (strips trailing path)."""
        url = self.base_url.rstrip('/')
        for suffix in ['/responses', '/chat/completions']:
            if url.endswith(suffix):
                return url[:-len(suffix)]
        return url

    def _get_batch_endpoint(self):
        """Select the batch endpoint to match configured inference API style."""
        if self.base_url.rstrip('/').endswith('/responses'):
            return '/v1/responses'
        return '/v1/chat/completions'

    def create_batch_file(self, requests_list, filepath):
        """
        Write a JSONL file suitable for OpenAI batch processing.

        Each item in `requests_list` must be a dict with:
          - custom_id  (str)   : unique identifier for the request
          - model      (str)   : model name
          - prompt     (str)   : user message
          - system     (str, optional)   : system message
          - temperature (float, optional): default 0.0
          - max_tokens  (int,   optional): default 8096
          - force_json  (bool,  optional): request JSON output format

        Returns the filepath.
        """
        endpoint = self._get_batch_endpoint()
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with Path(filepath).open('w') as f:
            for req in requests_list:
                messages = []
                if req.get('system'):
                    messages.append({"role": "system", "content": req['system']})
                messages.append({"role": "user", "content": req['prompt']})

                if endpoint == '/v1/responses':
                    body = {
                        "model": req['model'],
                        "input": messages,
                        "max_output_tokens": req.get('max_tokens', 8096),
                    }
                    # keep temperature only for non-gpt-5 family
                    if req['model'] not in ['gpt-5-nano', 'gpt-5-mini', 'gpt-5', 'gpt-5.1', 'gpt-5.4']:
                        body["temperature"] = req.get('temperature', 0.0)
                    if req.get('force_json'):
                        body["text"] = {"format": {"type": "json_object"}}
                else:
                    body = {
                        "model": req['model'],
                        "messages": messages,
                        "temperature": req.get('temperature', 0.0),
                        "max_tokens": req.get('max_tokens', 8096),
                    }
                    if req.get('force_json'):
                        body["response_format"] = {"type": "json_object"}

                f.write(json.dumps({
                    "custom_id": req['custom_id'],
                    "method": "POST",
                    "url": endpoint,
                    "body": body,
                }) + '\n')

        logging.info(f"Created batch file with {len(requests_list)} requests: {filepath}")
        return filepath

    def upload_batch_file(self, filepath):
        """
        Upload a JSONL batch file to OpenAI.

        Returns the file_id string assigned by the API.
        """
        upload_url = f"{self._get_batch_base_url()}/files"
        filepath = Path(filepath)
        with filepath.open('rb') as f:
            response = requests.post(
                upload_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                files={"file": (filepath.name, f, "application/jsonl")},
                data={"purpose": "batch"},
                timeout=self.request_timeout,
            )
        response.raise_for_status()
        file_id = response.json()["id"]
        logging.info(f"Uploaded batch file '{filepath}' -> file_id: {file_id}")
        return file_id

    def submit_batch(self, requests_or_file_id, filepath=None, description=None, completion_window="24h"):
        """
        Submit a batch job to OpenAI.

        Args:
            requests_or_file_id: A list of request dicts (same format as
                `create_batch_file`) *or* an already-uploaded file_id string.
            filepath: Where to save the generated JSONL when passing a list.
                Defaults to `.cache/batch_<timestamp>.jsonl`.
            description: Optional metadata description stored with the batch.

        Returns:
            batch_id (str)
        """
        if isinstance(requests_or_file_id, list):
            if filepath is None:
                Path('.cache').mkdir(exist_ok=True)
                filepath = Path('.cache') / f"batch_{int(time.time())}.jsonl"
            self.create_batch_file(requests_or_file_id, filepath)
            file_id = self.upload_batch_file(filepath)
        else:
            file_id = requests_or_file_id

        payload = {
            "input_file_id": file_id,
            "endpoint": self._get_batch_endpoint(),
            "completion_window": completion_window,
        }
        if description:
            payload["metadata"] = {"description": description}

        batch_url = f"{self._get_batch_base_url()}/batches"
        response = requests.post(batch_url, headers=self.headers, json=payload,
                                 timeout=self.request_timeout)
        response.raise_for_status()
        batch = response.json()
        logging.info(f"Submitted batch: {batch['id']} (status: {batch['status']})")
        return batch['id']

    def check_batch(self, batch_id):
        """
        Check the status of a batch job.

        Returns the raw batch object dict from the API, which includes:
          - status          : "validating" | "in_progress" | "finalizing" |
                              "completed" | "failed" | "expired" |
                              "cancelling" | "cancelled"
          - request_counts  : {"total": N, "completed": N, "failed": N}
          - output_file_id  : str  (present when completed)
          - error_file_id   : str  (present if any requests errored)
        """
        batch_url = f"{self._get_batch_base_url()}/batches/{batch_id}"
        response = requests.get(batch_url, headers=self.headers,
                                timeout=self.request_timeout)
        response.raise_for_status()
        return response.json()

    def retrieve_batch_results(self, batch_id, output_file=None):
        """
        Retrieve results of a completed batch job.

        Args:
            batch_id: The batch ID to fetch results for.
            output_file: Optional path to save the raw JSONL response.

        Returns:
            List of dicts, each containing:
              - custom_id (str)
              - content   (str | None)  — None on error
              - error     (dict | None)
              - usage     (dict | None)
        """
        batch = self.check_batch(batch_id)
        status = batch["status"]
        if status != "completed":
            raise RuntimeError(f"Batch {batch_id} is not completed (status: {status})")

        output_file_id = batch.get("output_file_id")
        error_file_id = batch.get("error_file_id")
        if not output_file_id and not error_file_id:
            counts = batch.get("request_counts", {})
            raise RuntimeError(
                f"Batch {batch_id} completed but has neither output_file_id nor error_file_id. "
                f"request_counts={counts}"
            )

        def _download_file_text(file_id):
            content_url = f"{self._get_batch_base_url()}/files/{file_id}/content"
            response = requests.get(content_url, headers=self.headers,
                                    timeout=self.request_timeout)
            response.raise_for_status()
            return response.text

        output_text = _download_file_text(output_file_id) if output_file_id else ""
        error_text = _download_file_text(error_file_id) if error_file_id else ""

        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if output_text:
                output_path.write_text(output_text, encoding="utf-8")
                logging.info(f"Saved batch results to {output_path}")
            if error_text:
                error_path = output_path.with_suffix(output_path.suffix + ".errors")
                error_path.write_text(error_text, encoding="utf-8")
                logging.info(f"Saved batch errors to {error_path}")

        results = []
        for line in output_text.strip().split('\n') if output_text else []:
            if not line:
                continue
            item = json.loads(line)
            custom_id = item.get("custom_id")
            if item.get("error"):
                results.append({"custom_id": custom_id, "content": None,
                                "error": item["error"], "usage": None})
                continue
            try:
                resp_body = item["response"]["body"]
                if "choices" in resp_body:
                    # /v1/chat/completions schema
                    content = resp_body["choices"][0]["message"]["content"]
                else:
                    # /v1/responses schema
                    content = resp_body["output"][-1]["content"][0]["text"]
                usage = resp_body.get("usage")
            except (KeyError, IndexError, TypeError):
                content = None
                usage = None
            results.append({"custom_id": custom_id, "content": content,
                            "error": None, "usage": usage})

        for line in error_text.strip().split('\n') if error_text else []:
            if not line:
                continue
            item = json.loads(line)
            custom_id = item.get("custom_id")
            err = item.get("error")
            if err is None:
                err = item.get("response", {}).get("body", {}).get("error")
            if err is None:
                err = {
                    "message": "Unknown batch item error",
                    "status_code": item.get("response", {}).get("status_code")
                }
            results.append({"custom_id": custom_id, "content": None,
                            "error": err, "usage": None})
        return results

    def wait_for_batch(self, batch_id, poll_interval=60, output_file=None):
        """
        Poll a batch job until it reaches a terminal state, then return results.

        Args:
            batch_id: The batch ID to wait for.
            poll_interval: Seconds between status checks (default: 60).
            output_file: Optional path to save the raw JSONL output.

        Returns:
            List of result dicts (same schema as `retrieve_batch_results`).

        Raises:
            RuntimeError if the batch ends in a non-completed terminal state.
        """
        terminal_states = {"completed", "failed", "expired", "cancelled"}
        while True:
            batch = self.check_batch(batch_id)
            status = batch["status"]
            counts = batch.get("request_counts", {})
            msg = f"Batch {batch_id}: {status} | {counts}"
            logging.info(msg)
            print(msg)
            if status in terminal_states:
                break
            time.sleep(poll_interval)

        if status != "completed":
            raise RuntimeError(f"Batch {batch_id} ended with status: {status}")

        return self.retrieve_batch_results(batch_id, output_file=output_file)


class EmbeddingClient:
    """Client for embedding stories via an OpenAI-compatible embeddings endpoint."""

    def __init__(self, model_name, base_url=None, request_timeout=60):
        self.model_name = model_name
        self.base_url = (base_url or os.getenv("JUDGE_API_URL") or os.getenv("OPENAI_API_URL") or "https://openrouter.ai/api/v1").rstrip("/")
        self.api_key = os.getenv("OPENROUTER_KEY") or os.getenv("JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.request_timeout = request_timeout
    
    @cache
    def embed(self, texts: tuple):
        """Get embedding for text."""
        headers = {
            "Content-Type": "application/json",
        }

        if not self.base_url.startswith("http://localhost"):
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        payload = {
            "model": self.model_name,
            "input": list(texts),
        }
        
        response = requests.post(
            f"{self.base_url}/embeddings",
            headers=headers,
            data=json.dumps(payload),
            timeout=self.request_timeout
        )
        response.raise_for_status()
        data = response.json()
        
        if "error" in data:
            raise ValueError(f"OpenRouter API error: {data['error']}")
        
        embedding = [item["embedding"] for item in data["data"]]
        return embedding
    
    def cosine_similarity(self, vec1, vec2):
        """Compute cosine similarity between two vectors."""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))
