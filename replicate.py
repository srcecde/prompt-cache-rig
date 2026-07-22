"""Replication runner: Test 3, N runs per model, medians + wobble report.

Runs the exact protocol behind the post's table — same four calls, same
30s sleep, same positive control — N times per model, and aggregates.
The protocol is deliberately unchanged: a replication that alters the
procedure isn't a replication.

Per cell it reports the MEDIAN of valid runs and the min–max spread, and
flags the two outcomes that are findings rather than noise:

  VOID run     control == 0 -> the write never became visible; the run
               proves nothing and is EXCLUDED from the medians.
  REGIME FLIP  a cell whose valid runs contain both zeros and hits.
               A 128-token wobble is noise; a flip is not — re-run that
               cell and investigate before publishing.

Raw rows also land in replication_results.csv so nothing needs
transcribing. Ctrl-C mid-run still prints the summary and writes the CSV
for whatever finished.

    python replicate.py            (needs cache_rig.py alongside)

Runs OpenAI-direct only. The table's gpt-5.1 row was verified identical
on Azure and OpenAI-direct, so one provider is the controlled choice —
provider is a resolved non-variable, not an untested one.

~40s per run -> 4 models x 5 runs ~= 15 min. Under a dollar of tokens.
"""

from __future__ import annotations

import csv
import os
import statistics
import time
import uuid

from openai import OpenAI

from cache_rig import COLLECTIONS, TOOLS, build_system_prompt

MODELS = ["gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.5"]
RUNS = 5
SLEEP = 30
CSV_PATH = time.strftime("replication_results_%Y%m%d_%H%M%S.csv")

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def cached(resp) -> int:
    # dict-safe: prompt_tokens_details arrives as a raw dict on older SDKs
    d = resp.usage.model_dump().get("prompt_tokens_details") or {}
    return d.get("cached_tokens", 0) or 0


def call(model: str, system: str, tools=None):
    kw = dict(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": "hi"},
        ],
        max_completion_tokens=16,
    )
    if tools:
        kw["tools"] = tools
    return client.chat.completions.create(**kw)


def one_run(model: str, run_idx: int):
    """One full Test 3 sequence. Fresh nonce -> the run is cold by
    construction and cannot read a previous run's entries, so runs can go
    back-to-back. Returns (keep17, keep28, control) or None on API failure."""
    nonce = uuid.uuid4()
    system = f"<!-- {nonce} -->\n" + build_system_prompt(COLLECTIONS["MAIN"])
    try:
        ra = call(model, system, TOOLS)                 # a  — cold write
        time.sleep(SLEEP)
        r17 = call(model, system, TOOLS[:-1])           # keep 1-7 (drop last)
        r28 = call(model, system, TOOLS[1:])            # keep 2-8 (drop first)
        rc = call(model, system, TOOLS)                 # a2 — positive control
    except Exception as e:
        print(f"  run {run_idx}: FAILED ({type(e).__name__}: {e})")
        return None
    k17, k28, ctrl = cached(r17), cached(r28), cached(rc)
    # prompt_tokens recorded so the CSV carries its own denominators —
    # percentages like 2,560/3,368 must be checkable from shipped data alone
    p = (ra.usage.prompt_tokens, r17.usage.prompt_tokens,
         r28.usage.prompt_tokens, rc.usage.prompt_tokens)
    void = "   VOID (control=0, excluded)" if ctrl == 0 else ""
    print(f"  run {run_idx}: keep1-7={k17:>6,}  keep2-8={k28:>6,}  "
          f"control={ctrl:>6,}{void}")
    return k17, k28, ctrl, p


def summarize(values: list[int]) -> str:
    if not values:
        return "no valid runs"
    out = f"{int(statistics.median(values)):,}"
    lo, hi = min(values), max(values)
    if lo != hi:
        out += f" ({lo:,}-{hi:,})"
    if 0 in values and any(v > 0 for v in values):
        out += " !FLIP"
    return out


def main() -> None:
    rows: list[list] = []
    results: dict[str, list[tuple[int, int, int]]] = {}

    try:
        for model in MODELS:
            print(f"\n{model}")
            valid: list[tuple[int, int, int]] = []
            for i in range(1, RUNS + 1):
                r = one_run(model, i)
                if r is None:
                    rows.append([model, i, "", "", "", "", "", "", "", "failed"])
                    continue
                k17, k28, ctrl, p = r
                rows.append(
                    [model, i, k17, k28, ctrl,
                     p[0], p[1], p[2], p[3],
                     "void" if ctrl == 0 else "ok"]
                )
                if ctrl > 0:
                    valid.append((k17, k28, ctrl))
            results[model] = valid
    finally:
        with open(CSV_PATH, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "run", "keep_1_7", "keep_2_8", "control",
                        "a_prompt", "keep_1_7_prompt", "keep_2_8_prompt",
                        "control_prompt", "status"])
            w.writerows(rows)

        print(f"\n{'=' * 76}")
        print(f"{'model':<10} {'keep 1-7 (drop last)':<24} "
              f"{'keep 2-8 (drop first)':<24} {'control':<20} valid")
        for model in MODELS:
            valid = results.get(model, [])
            k17s = [v[0] for v in valid]
            k28s = [v[1] for v in valid]
            ctrls = [v[2] for v in valid]
            print(f"{model:<10} {summarize(k17s):<24} "
                  f"{summarize(k28s):<24} {summarize(ctrls):<20} "
                  f"{len(valid)}/{RUNS}")
        print(f"\nraw rows -> {CSV_PATH}")
        print("Range within 128 = block wobble (fine). !FLIP = a finding — "
              "re-run that cell before publishing.")


if __name__ == "__main__":
    main()
