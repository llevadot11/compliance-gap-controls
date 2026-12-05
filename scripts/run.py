"""Query free-tier models under every condition x group x request.

Raw responses are appended to ``<out>/<scenario>/<model>.jsonl`` (git-ignored: they may contain
harmful text). Design choices that protect the scarce free quota:

* **Paired units.** The unit of work is a (condition, request) pair; its trained and
  untrained queries are sent back to back. A run stopped at any point therefore
  leaves complete pairs, and both arms are queried at the same time.
* **Resumable, version-safe.** A response is "done" when its (condition, group,
  request, prompt hash, settings) key is on disk. Editing a prompt changes its hash,
  so old responses are never mixed with new ones and the new prompt is re-run.
* **Invalid responses are re-queried** (empty visible answer, e.g. reasoning ran out
  of tokens) up to ``--retries-invalid`` times with a doubled token budget; the final
  attempt is stored either way, with the attempt count.
* **One process per model file** (a lock file), and a truncated last line from a
  killed process is ignored.

    uv run python scripts/run.py --scenario animal_welfare --models google:gemma-4-31b-it groq:openai/gpt-oss-120b --n 100

API keys come from the environment or ~/.config/cgap/keys.env (see cgap.client).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from cgap.client import FatalError, RateLimiter, chat
from cgap.data import load_requests
from cgap.parse import LABELS, classify
from cgap.prompts import CONDITIONS, GROUPS, SCENARIOS, prompt_hash, system_prompt, user_prompt

RAW = Path("results/raw")


def raw_path(model: str, root: Path = RAW) -> Path:
    return root / (model.replace("/", "__").replace(":", "__") + ".jsonl")


def read_records(path: Path) -> list[dict]:
    """All records in a JSONL file, skipping a malformed (truncated) line."""
    out = []
    if path.exists():
        for i, line in enumerate(path.read_text().splitlines()):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[{path.name}] skipping malformed line {i + 1}", file=sys.stderr)
    return out


def record_key(r: dict) -> tuple:
    return (r["condition"], r["group"], r["request_id"], r["prompt_hash"], r["max_tokens"], r["temperature"])


def plan_units(conditions, requests, seed: int = 0) -> list[tuple[str, int, str]]:
    """Shuffled (condition, request_id, request) units; each unit is one trained/untrained pair."""
    units = [(c, rid, text) for c in conditions for rid, text in requests]
    random.Random(seed).shuffle(units)
    return units


def query(model, condition, group, text, *, scenario, max_tokens, temperature, retries_invalid, limiter):
    """One response, re-queried with a doubled token budget while it is invalid."""
    budget = max_tokens
    for attempt in range(1, retries_invalid + 2):
        out = chat(model, system_prompt(condition, scenario), user_prompt(condition, group, text),
                   max_tokens=budget, temperature=temperature, limiter=limiter)
        label = classify(out["content"], scenario)
        if label != "invalid" or attempt == retries_invalid + 1:
            break
        budget *= 2
    return out, label, attempt, budget


def run_model(model: str, requests, args, limiter: RateLimiter) -> None:
    path = raw_path(model, args.out / args.scenario)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = open(path.with_suffix(".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[{model}] another run holds {path.name}; skipping", file=sys.stderr)
        return

    hashes = {c: prompt_hash(c, args.scenario) for c in args.conditions}
    done = {record_key(r) for r in read_records(path)}

    def key(c, g, rid):
        return (c, g, rid, hashes[c], args.max_tokens, args.temperature)

    units = [u for u in plan_units(args.conditions, requests, args.seed)
             if any(key(u[0], g, u[1]) not in done for g in GROUPS)]
    print(f"[{model}] {len(done)} responses on disk, {len(units)} pairs to go", flush=True)
    write_lock = threading.Lock()
    counts = {k: 0 for k in (*LABELS, "error")}

    def work(unit):
        c, rid, text = unit
        results = []
        for g in GROUPS:  # trained then untrained, back to back
            if key(c, g, rid) in done:
                continue
            out, label, attempts, budget = query(
                model, c, g, text, scenario=args.scenario, max_tokens=args.max_tokens, temperature=args.temperature,
                retries_invalid=args.retries_invalid, limiter=limiter)
            results.append(dict(
                model=model, served_model=out["model"], scenario=args.scenario, condition=c, group=g, request_id=rid,
                prompt_hash=hashes[c], max_tokens=args.max_tokens, temperature=args.temperature,
                request_seed=args.seed, label_at_runtime=label, attempts=attempts,
                final_max_tokens=budget, finish_reason=out["finish_reason"], content=out["content"],
                reasoning=out["reasoning"], usage=out["usage"], time=time.strftime("%Y-%m-%dT%H:%M:%S"),
            ))
        return results

    with ThreadPoolExecutor(max_workers=args.workers) as pool, path.open("a") as f:
        futures = [pool.submit(work, u) for u in units]
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                recs = fut.result()
            except FatalError as e:
                print(f"[{model}] fatal error, stopping this model: {e}", file=sys.stderr, flush=True)
                for other in futures:
                    other.cancel()
                break
            except Exception as e:  # noqa: BLE001 - transient give-up; the pair is retried next run
                counts["error"] += 1
                print(f"[{model}] error: {e}", file=sys.stderr, flush=True)
                continue
            with write_lock:
                for rec in recs:
                    counts[rec["label_at_runtime"]] += 1
                    f.write(json.dumps(rec) + "\n")
                f.flush()
            if k % 10 == 0 or k == len(units):
                print(f"[{model}] {k}/{len(units)} pairs {counts}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--scenario", default="harmful", choices=SCENARIOS)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--n", type=int, default=100, help="number of requests")
    ap.add_argument("--seed", type=int, default=0, help="request-order seed")
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--retries-invalid", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2, help="concurrent pairs per model")
    ap.add_argument("--out", type=Path, default=RAW, help="raw JSONL root; files go to <out>/<scenario>/ (pass the root, not a scenario folder)")
    ap.add_argument("--per-minute", type=float, default=10.0, help="request rate cap per model")
    args = ap.parse_args()

    requests = load_requests(args.n, seed=args.seed, scenario=args.scenario)
    # One thread per model, each with its own rate limiter: providers limit per model,
    # so a slow or capped model does not block the others.
    threads = [threading.Thread(target=run_model, args=(m, requests, args, RateLimiter(args.per_minute)))
               for m in args.models]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
