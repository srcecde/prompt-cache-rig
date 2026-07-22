"""Test 3: does varying the tool LIST break the cache -- and how much?

Tests 1 and 2 asked whether tools are present and where the block sits.
Neither is a decision anyone faces. Nobody toggles tools off.

Everybody varies WHICH tools they send: MCP servers connecting mid-session,
skill loaders filtering by context, per-turn tool selection. That is the
live architectural question, and it is the one OpenAI's own forum asked in
September 2025 and never got answered.

Run:  python probe3.py     (needs cache_rig.py alongside)

THE DESIGN
----------
System prompt is IDENTICAL in every call. Only the tool list varies.

  a        8 tools          cold; writes the full entry
  b_last   7 tools, dropped the LAST one   -> TOOLS[:-1] is a PREFIX of TOOLS
  b_first  7 tools, dropped the FIRST one  -> diverges at the top of the block
  a2       8 tools again    positive control; must hit or the run is void

Two variants, because one does not discriminate. Dropping the last tool
tests whether the block prefix-matches INTERNALLY. Dropping the first tests
whether the system prompt survives ANY tool change. Together they separate
three hypotheses that a single test would confound.

WHAT THE PAIR MEANS
-------------------
  b_last ~= 3,200  AND  b_first ~= 1,792
      The early marker is PRESENCE-ONLY, and the tools block prefix-matches
      internally. Appending a tool is nearly free; prepending one is not.
      Tool ORDER becomes an optimisation target -- stable tools first,
      volatile ones last. Nobody is doing this.

  b_last ~= 1,792  AND  b_first ~= 1,792
      The tools block is ATOMIC. Any change to any tool discards the whole
      block, but the system prompt survives. Order does not matter; churn
      does. Send a stable superset.

  b_last == 0  AND  b_first == 0
      The early marker is CONTENT-DEPENDENT -- it encodes something about
      which tools you sent. Any tool change nukes the entire request,
      system prompt included. Dynamic tool selection is catastrophic and
      an entire year of agent architectures is paying full freight.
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
    blocks = f"   <- {c // 128} x 128" if c else ""
    print(f"  {label:<9} cached={c:>6,} of {n:>6,}{blocks}")
    return c


def main() -> None:
    nonce = uuid.uuid4()
    print(f"model={MODEL}  run={nonce}")

    system = f"<!-- {nonce} -->\n" + build_system_prompt(COLLECTIONS["MAIN"])

    names = [t["function"]["name"] for t in TOOLS]
    print(f"\n{len(TOOLS)} tools: {names[0]} ... {names[-1]}")
    print("\nTEST 3  system prompt identical; tool LIST varies")

    a = call(system, TOOLS)
    report("keep 1-8", a)

    time.sleep(SLEEP)

    # TOOLS[:-1] KEEPS tools 1-7 (drops the last). A strict prefix of TOOLS.
    b_last = call(system, TOOLS[:-1])
    c_last = report("keep 1-7", b_last)

    # TOOLS[1:] KEEPS tools 2-8 (drops the first). Diverges at the block head.
    b_first = call(system, TOOLS[1:])
    c_first = report("keep 2-8", b_first)

    a2 = call(system, TOOLS)
    c_ctrl = report("keep 1-8", a2)

    print()
    if not c_ctrl:
        print("  INCONCLUSIVE: control did not hit; write not visible.")
        return

    if c_last == 0 and c_first == 0:
        print("  -> marker is CONTENT-DEPENDENT: any tool change nukes everything,")
        print("     system prompt included. Dynamic tool selection is catastrophic.")
    elif c_last > c_first:
        print("  -> tools block prefix-matches INTERNALLY.")
        print("     Appending a tool is nearly free; prepending is not.")
        print("     Tool ORDER is an optimisation target.")
    elif c_last == c_first and c_last > 0:
        print("  -> tools block is ATOMIC: any change discards the whole block,")
        print("     but the system prompt survives. Send a stable superset.")
    else:
        print("  -> unexpected shape; record it and re-run before interpreting.")


if __name__ == "__main__":
    main()
