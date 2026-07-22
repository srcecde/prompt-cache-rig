"""Prompt-cache probes. Runs the two tools tests, each with a positive control.

Depends on cache_rig.py sitting next to it.

    python probe.py

Env (Azure):  AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY,
              AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION
Env (direct): OPENAI_API_KEY, OPENAI_MODEL   -- set USE_AZURE = False

WHY EACH PIECE IS HERE
----------------------
nonce   One per run, prepended to every system prompt. Without it a run
        reads the PREVIOUS run's cache entries and a miss looks like a hit.
        It goes at the HEAD of the shared text, so the pair still shares it.

sleep   Writes are not visible instantly. 30s is ~3x the shortest gap where
        a hit was observed in the wild (11s). Skip it and a real hit reads
        as a miss.

a2      The positive control, and the whole point. A zero on `b` means
        nothing unless you can show the detector registers a HIT under the
        same conditions. a2 re-sends `a` and must come back non-zero. If it
        doesn't, the run is inconclusive -- not a finding.
"""

from __future__ import annotations

import os
import time
import uuid

from cache_rig import COLLECTIONS, TOOLS, build_system_prompt

USE_AZURE = True
SLEEP = 30

if USE_AZURE:
    from openai import AzureOpenAI

    client = AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
    )
    MODEL = os.environ["AZURE_OPENAI_DEPLOYMENT"]
else:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.1")


def cached(resp) -> int:
    """Dict-safe. prompt_tokens_details arrives as a pydantic EXTRA on older
    SDKs -- a raw dict, not a typed object -- so getattr() silently returns
    the default and every reading looks like a miss."""
    d = resp.usage.model_dump().get("prompt_tokens_details") or {}
    return d.get("cached_tokens", 0) or 0


def call(system: str, tools=None):
    kw = dict(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": "hi"},
        ],
        max_completion_tokens=16,
    )
    if tools:
        kw["tools"] = tools
    return client.chat.completions.create(**kw)


def report(label: str, resp) -> int:
    c = cached(resp)
    n = resp.usage.prompt_tokens
    print(f"  {label:<4} cached={c:>6,} of {n:>6,}"
          f"{'   <- ' + str(c // 128) + ' x 128' if c else ''}")
    return c


def test_tools_presence(nonce: str) -> None:
    """Does passing tools= alter the EARLY stream?

    Same messages both calls. Only tools= differs.
      b = 0        -> yes: something about tools sits in the first 1,024
      b ~= 1,792   -> no:  tools append below the system prompt, nothing early
    """
    print("\nTEST 1  tools on/off, messages byte-identical")
    system = f"<!-- {nonce} -->\n" + build_system_prompt(COLLECTIONS["MAIN"])

    a = call(system, TOOLS)
    report("a", a)
    time.sleep(SLEEP)
    b = call(system)
    cb = report("b", b)
    a2 = call(system, TOOLS)
    c2 = report("a2", a2)

    if not c2:
        print("  INCONCLUSIVE: control did not hit; write not visible")
    elif cb == 0:
        print("  -> tools ALTER the first 1,024 tokens")
    else:
        print("  -> tools do NOT touch the early stream")


def test_tools_position(nonce: str) -> None:
    """Is the tools BLOCK itself inside the first 1,024?

    Tools byte-identical both calls. System prompts diverge at line 2
    (~token 40) because the collection block differs.
      b ~= 1,536   -> yes: the 1,572-token block leads
      b = 0        -> no:  the block sits below the system prompt
    """
    print("\nTEST 2  tools byte-identical, system prompts differ at line 2")
    sys_a = f"<!-- {nonce} -->\n" + build_system_prompt(COLLECTIONS["MAIN"])
    sys_b = f"<!-- {nonce} -->\n" + build_system_prompt(COLLECTIONS["REGIONAL"])

    a = call(sys_a, TOOLS)
    report("a", a)
    time.sleep(SLEEP)
    b = call(sys_b, TOOLS)
    cb = report("b", b)
    a2 = call(sys_a, TOOLS)
    c2 = report("a2", a2)

    if not c2:
        print("  INCONCLUSIVE: control did not hit; write not visible")
    elif cb == 0:
        print("  -> tools block is NOT in the prefix")
    else:
        print(f"  -> tools block IS in the prefix ({cb:,} cached)")


if __name__ == "__main__":
    run = uuid.uuid4()
    print(f"model={MODEL}  run={run}")
    test_tools_presence(str(run))
    test_tools_position(str(run))
    print(
        "\nBoth zeros (with both controls hitting) force one shape:\n"
        "  a small marker early, the definitions late.\n"
        "Neither result alone says anything."
    )
