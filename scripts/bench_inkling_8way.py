#!/usr/bin/env python3
"""Measure aggregate Inkling 2 Mini throughput over eight concurrent requests."""

import argparse
import concurrent.futures
import json
import statistics
import threading
import time
import urllib.request
import uuid


CLIENTS = 8
CODE_TASKS = (
    "Yield consecutive lists of size n from an iterable, with a shorter final list.",
    "Find the first insertion position of a value in a sorted list with binary search.",
    "Merge a list of overlapping closed integer intervals, including an empty input.",
    "Group a list of words into anagram groups while preserving input order.",
    "Merge two sorted iterators lazily, retaining duplicate values.",
    "Remove duplicate hashable elements from an iterable while preserving order.",
    "Compute the running sum of the last n numbers from a stream of integers.",
    "Convert a nonnegative number of seconds into hours, minutes and seconds.",
)


def make_case(workload, index):
    if workload == "code":
        prompt = (
            f"Write one Python function for this task: {CODE_TASKS[index]} "
            "Include type hints, a docstring and one short usage example."
        )
        return prompt, None

    expected = {
        "case": index + 1,
        "records": [
            {"id": record, "name": "sample", "enabled": True}
            for record in range(1, 33)
        ],
    }
    prompt = (
        "Copy the following JSON object in full. Return only the JSON object. "
        "Keep all 32 records and preserve every value.\n"
        + json.dumps(expected, separators=(",", ":"))
    )
    return prompt, expected


def complete(base_url, model, workload, index, start_gate, cache_salt):
    prompt, expected = make_case(workload, index)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0 if workload == "json" else 1.0,
        "seed": 20261202 + index,
        "cache_salt": cache_salt,
    }
    if workload == "json":
        body["chat_template_kwargs"] = {"reasoning_effort": "none"}
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start_gate.wait()
    with urllib.request.urlopen(request, timeout=150) as response:
        result = json.load(response)
    finished_at = time.perf_counter()
    choice = result["choices"][0]
    if choice["finish_reason"] != "stop":
        raise RuntimeError(f"Request {index + 1} finished with {choice['finish_reason']!r}")
    content = choice["message"]["content"]
    if not content:
        raise RuntimeError(f"Request {index + 1} returned an empty answer")
    if expected is not None and json.loads(content) != expected:
        raise RuntimeError(f"Request {index + 1} changed the JSON values")
    usage = result["usage"]
    return usage["completion_tokens"], finished_at


def run_batch(base_url, model, workload):
    gate = threading.Barrier(CLIENTS + 1)
    salts = [uuid.uuid4().hex for _ in range(CLIENTS)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=CLIENTS) as pool:
        futures = [
            pool.submit(complete, base_url, model, workload, index, gate, salts[index])
            for index in range(CLIENTS)
        ]
        started_at = time.perf_counter()
        gate.wait(timeout=10)
        results = [future.result() for future in futures]
    tokens = sum(count for count, _ in results)
    elapsed = max(finished_at for _, finished_at in results) - started_at
    return tokens, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18753")
    parser.add_argument("--model", default="main")
    parser.add_argument("--workload", choices=("json", "code"), default="json")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    base_url = args.base_url.rstrip("/")
    run_batch(base_url, args.model, args.workload)
    rates = []
    for round_number in range(1, args.rounds + 1):
        tokens, elapsed = run_batch(base_url, args.model, args.workload)
        rate = tokens / elapsed
        rates.append(rate)
        print(
            f"{args.workload} round {round_number}  {CLIENTS}/{CLIENTS} finished  "
            f"{tokens} generated tokens  {elapsed:.2f} s  {rate:.1f} aggregate tok/s",
            flush=True,
        )
    print(f"Median across {args.rounds} measured rounds  {statistics.median(rates):.1f} aggregate tok/s")


if __name__ == "__main__":
    main()
