"""Resumable OpenAI-compatible transport for offline pair judgments."""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .prompts import PROMPT_VERSION


def read_jsonl(path):
    rows = []
    path = Path(path)
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def default_cycle_paths(args, cycle_index):
    root = Path(args.output_dir)
    req = root / f"cycle_{cycle_index:02d}" / "pairs" / f"{args.dataset}_llm_pair_requests_{PROMPT_VERSION}.jsonl"
    resp = root / f"cycle_{cycle_index:02d}" / "responses" / f"{args.dataset}_{args.model}_responses_{PROMPT_VERSION}.jsonl"
    return req, resp


def parse_llm_json(content):
    content = str(content).strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?", "", content).strip()
        content = re.sub(r"```$", "", content).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise


def chat_completions_url(api_base):
    api_base = api_base.rstrip("/")
    if api_base.endswith("/chat/completions"):
        return api_base
    return api_base + "/chat/completions"


def call_llm(args, cycle_index):
    requests_file = Path(args.requests_file) if args.requests_file else default_cycle_paths(args, cycle_index)[0]
    responses_file = Path(args.responses_file) if args.responses_file else default_cycle_paths(args, cycle_index)[1]
    responses_file.parent.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {args.api_key_env}")
    requests = read_jsonl(requests_file)
    done = set()
    if responses_file.exists() and not args.overwrite:
        done = {row["pair_id"] for row in read_jsonl(responses_file) if "error" not in row}
    mode = "w" if args.overwrite else "a"
    called = 0
    pending = [item for item in requests if item["pair_id"] not in done]
    print(f"[call] requests={len(requests)}, already_done={len(done)}, pending={len(pending)}")
    def call_one(item):
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": item["system_prompt"]},
                {"role": "user", "content": item["user_prompt"]},
            ],
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        }
        payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            chat_completions_url(args.api_base),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        raw = ""
        max_retries = 5
        out = None
        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    raw = resp.read().decode("utf-8")
                response_payload = json.loads(raw)
                content = response_payload["choices"][0]["message"]["content"]
                parsed = parse_llm_json(content)
                out = {
                    "pair_id": item["pair_id"],
                    "node_a": item["node_a"],
                    "node_b": item["node_b"],
                    "pair_type": item["pair_type"],
                    "prompt_version": item["prompt_version"],
                    "model": args.model,
                    "winner": parsed.get("winner"),
                    "confidence": parsed.get("confidence"),
                    "node_a_contextual_evidence": parsed.get("node_a_contextual_evidence"),
                    "node_a_structural_evidence": parsed.get("node_a_structural_evidence"),
                    "node_a_anomaly_score": parsed.get("node_a_anomaly_score"),
                    "node_b_contextual_evidence": parsed.get("node_b_contextual_evidence"),
                    "node_b_structural_evidence": parsed.get("node_b_structural_evidence"),
                    "node_b_anomaly_score": parsed.get("node_b_anomaly_score"),
                    "reason": parsed.get("reason"),
                    "uncertainty_type": parsed.get("uncertainty_type"),
                    "raw_response": content,
                    "api_response_id": response_payload.get("id"),
                    "usage": response_payload.get("usage", {}),
                }
                break
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")
                if (exc.code == 429 or exc.code >= 500) and attempt < max_retries - 1:
                    wait = min(60, 5 * (2 ** attempt))
                    time.sleep(wait)
                    continue
                out = {
                    "pair_id": item["pair_id"],
                    "node_a": item["node_a"],
                    "node_b": item["node_b"],
                    "pair_type": item["pair_type"],
                    "prompt_version": item["prompt_version"],
                    "model": args.model,
                    "error": str(exc),
                    "http_status": exc.code,
                    "error_body": error_body,
                }
                break
            except (
                socket.timeout,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
                urllib.error.URLError,
            ) as exc:
                if attempt < max_retries - 1:
                    wait = 5 * (attempt + 1)
                    time.sleep(wait)
                    continue
                out = {
                    "pair_id": item["pair_id"],
                    "node_a": item["node_a"],
                    "node_b": item["node_b"],
                    "pair_type": item["pair_type"],
                    "prompt_version": item["prompt_version"],
                    "model": args.model,
                    "error": f"{type(exc).__name__}: {exc}",
                    "raw_api_response": raw,
                }
                break
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                out = {
                    "pair_id": item["pair_id"],
                    "node_a": item["node_a"],
                    "node_b": item["node_b"],
                    "pair_type": item["pair_type"],
                    "prompt_version": item["prompt_version"],
                    "model": args.model,
                    "error": str(exc),
                    "raw_api_response": raw,
                }
                break
        return out

    workers = max(1, int(args.call_workers))
    with responses_file.open(mode, encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(call_one, item): item for item in pending}
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="LLM calls"
            ):
                item = futures[future]
                try:
                    out = future.result()
                except Exception as exc:  # retain resumability on worker failures
                    out = {
                        "pair_id": item["pair_id"],
                        "node_a": item["node_a"],
                        "node_b": item["node_b"],
                        "pair_type": item["pair_type"],
                        "prompt_version": item["prompt_version"],
                        "model": args.model,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                f.flush()
                called += 1
                tqdm.write(
                    f"[call {called}] {item['pair_id']} -> "
                    f"{out.get('winner', 'ERROR')}"
                )
    print(f"[call] saved -> {responses_file}")
    if args.require_complete_responses:
        validate_complete_responses(requests_file, responses_file)
    return responses_file


def validate_complete_responses(requests_file, responses_file):
    """Require one successful cached response for every requested pair.

    The same check is used by both ``run`` (after live API calls) and
    ``train`` (when replaying a fixed cache), so a truncated cache can never
    silently become a smaller and incomparable alignment budget.
    """
    requests_file = Path(requests_file)
    responses_file = Path(responses_file)
    if not requests_file.is_file():
        raise FileNotFoundError(f"Missing request cache: {requests_file}")
    if not responses_file.is_file():
        raise FileNotFoundError(f"Missing response cache: {responses_file}")
    requested_ids = {row["pair_id"] for row in read_jsonl(requests_file)}
    successful_ids = {
        row["pair_id"]
        for row in read_jsonl(responses_file)
        if "error" not in row
    }
    missing = sorted(requested_ids - successful_ids)
    if missing:
        raise RuntimeError(
            f"Incomplete LLM cache: {len(missing)}/{len(requested_ids)} "
            f"requests have no successful response in {responses_file}. "
            f"First missing IDs: {missing[:5]}"
        )
    print(
        f"[cache-check] complete responses={len(requested_ids)} "
        f"requests={requests_file}"
    )
