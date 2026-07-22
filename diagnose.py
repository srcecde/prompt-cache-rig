"""Delivery-reliability diagnostic: is gpt-5.1's cache flaky at the
simplest possible protocol, or only in multi-entry sequences?

The 5-run replication showed 5.1 flipping regimes while 5.2 sat at zero
variance. But that protocol wrote THREE cache entries per run (the cold
call plus the two tool-variant misses, since misses still write). This
strips it to the minimum: one write, one wait, one identical resend.

    a    full TOOLS, fresh nonce    cold write (expect cached=0)
    ...  sleep 30
    a2   identical resend           the measurement
    a3   identical resend, ~1s later  the disambiguator

Signatures per round:
    a2 full            clean delivery
    a2=0, a3 hits      entry ARRIVED LATE (visibility latency > 30s)
    a2=0, a3=0         entry GONE (evicted or unroutable)
    a2 partial (e.g. 1,664)  TRUNCATED retention — with no sibling
                       entries in the round, a shorter match can only
                       be a partial piece of a's own entry

Models run INTERLEAVED (5.1, 5.2, 5.1, 5.2, ...) so both see the same
minutes and the same fleet load. If 5.1 flakes while 5.2 stays clean
under identical conditions, version is the only variable left.

~12 min for 10 rounds x 2 models. Raw rows -> diagnose_results.csv.

    python diagnose.py             (needs cache_rig.py alongside)
"""

from __future__ import annotations

import csv
import os
import time
import uuid
from collections import Counter

from openai import OpenAI

from cache_rig import COLLECTIONS, TOOLS, build_system_prompt

MODELS = ["gpt-5.1", "gpt-5.2"]
ROUNDS = 10
SLEEP = 30
CSV_PATH = time.strftime("diagnose_results_%Y%m%d_%H%M%S.csv")

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def cached(resp) -> int:
    d = resp.usage.model_dump().get("prompt_tokens_details") or {}
    return d.get("cached_tokens", 0) or 0


def call(model: str, system: str):
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": "hi"},
        ],
        tools=TOOLS,
        max_completion_tokens=16,
    )


def one_round(model: str, rnd: int):
    nonce = uuid.uuid4()
    system = f"<!-- {nonce} -->\n" + build_system_prompt(COLLECTIONS["MAIN"])
    try:
        ra = call(model, system)                  # a  — cold write
        time.sleep(SLEEP)
        r2 = call(model, system)                  # a2 — the measurement
        r3 = call(model, system)                  # a3 — the disambiguator
    except Exception as e:
        print(f"  {model}  round {rnd}: FAILED ({type(e).__name__}: {e})")
        return None
    ca, c2, c3 = cached(ra), cached(r2), cached(r3)
    p = (ra.usage.prompt_tokens, r2.usage.prompt_tokens, r3.usage.prompt_tokens)
    warn = "   ANOMALY: cold call hit — nonce failed?" if ca else ""
    print(f"  {model}  round {rnd}: a={ca:>5,}  a2={c2:>6,}  a3={c3:>6,}{warn}")
    return ca, c2, c3, p


def main() -> None:
    rows: list[list] = []
    results: dict[str, list[tuple[int, int, int]]] = {m: [] for m in MODELS}

    try:
        for rnd in range(1, ROUNDS + 1):
            print(f"\nround {rnd}/{ROUNDS}")
            for model in MODELS:
                r = one_round(model, rnd)
                if r is None:
                    rows.append([model, rnd, "", "", "", "", "", "", "failed"])
                    continue
                ca, c2, c3, p = r
                rows.append([model, rnd, ca, c2, c3, p[0], p[1], p[2], "ok"])
                results[model].append((ca, c2, c3))
    finally:
        with open(CSV_PATH, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "round", "a_cold", "a2", "a3",
                        "a_prompt", "a2_prompt", "a3_prompt", "status"])
            w.writerows(rows)

        print(f"\n{'=' * 64}")
        for model in MODELS:
            rounds = results[model]
            if not rounds:
                print(f"{model}: no completed rounds")
                continue
            dist = Counter(c2 for _, c2, _ in rounds)
            dist_str = ", ".join(
                f"{v:,} x{n}" for v, n in sorted(dist.items(), reverse=True)
            )
            late = sum(1 for _, c2, c3 in rounds if c2 == 0 and c3 > 0)
            gone = sum(1 for _, c2, c3 in rounds if c2 == 0 and c3 == 0)
            print(f"{model}  ({len(rounds)} rounds)")
            print(f"  a2 distribution : {dist_str}")
            print(f"  arrived late    : {late}  (a2=0, a3 hit)")
            print(f"  gone            : {gone}  (a2=0, a3=0)")
        print(f"\nraw rows -> {CSV_PATH}")


if __name__ == "__main__":
    main()
