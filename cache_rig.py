"""Synthetic rig for measuring Azure OpenAI prompt-cache behaviour.

Mirrors the SHAPE of a real tool-using agent, with nothing proprietary in it:

  - a long, static system prompt (target ~3.3k tokens)
  - a SMALL varying block whose POSITION is switchable (head vs tail)
  - 8 tool schemas passed via ``tools=`` (target ~2.2k tokens)

The domain (a public library catalogue) is arbitrary. Only three things
matter and they are all structural:

  1. the varying block is near-CONSTANT WIDTH — it carries counts, not
     lists, so it is the same size for every collection and differs only
     in its digits.
  2. it sits at LINE 2 by default, above everything static.
  3. the tool schemas are large enough to clear a 1,024-token floor on
     their own (so "are tools in the prefix?" is answerable).

Usage:
    python cache_rig.py            # report measured sizes
    python cache_rig.py --dump     # print the rendered prompt, no API calls

Env: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY,
     AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION
"""

from __future__ import annotations

import argparse
import os

# --------------------------------------------------------------------------
# The varying block: two "collections". Counts only — constant width.
# This is the analogue of a per-dataset summary block.
# --------------------------------------------------------------------------

COLLECTIONS = {
    "MAIN": {
        "collection_id": "MAIN",
        "snapshot": "20260604193627572491",
        "total_items": 4761,
        "branch_count": 12,
        "circulating_count": 3980,
        "format_counts": {"print": 3102, "audio": 641, "video": 512, "digital": 506},
    },
    "REGIONAL": {
        "collection_id": "REGIONAL",
        "snapshot": "20260604193627572491",
        "total_items": 713547,
        "branch_count": 88,
        "circulating_count": 601233,
        "format_counts": {"print": 402118, "audio": 98442, "video": 121003, "digital": 91984},
    },
}


def render_collection_block(c: dict) -> str:
    """~200 tokens. Same shape for every collection; only digits differ."""
    fmts = ", ".join(f"{k}: {v:,}" for k, v in sorted(c["format_counts"].items()))
    return f"""
## Collection
- Collection ID: {c['collection_id']}
- Snapshot version: {c['snapshot']}
- Total items: {c['total_items']:,}
- Branches: {c['branch_count']}
- Circulating items: {c['circulating_count']:,}
- Items by format: {fmts}

You are working over THIS collection only. Do not answer questions about
other collections, other library systems, or items outside this snapshot.
Every count you report must come from a tool result or from the figures
above. If a user asks about a collection other than {c['collection_id']},
say you do not have access to it rather than estimating.
"""


COLLECTION_QUESTIONS = """
## Answering questions about the collection itself
Questions like "how many items are there", "how many branches", or "what
formats are in this collection" are answerable directly from the Collection
block above — do not call a tool for them. Anything requiring a breakdown,
a filter, or a per-branch figure needs a tool call.
"""

# --------------------------------------------------------------------------
# The static scaffold. {collection_block} defaults to LINE 2 — the position
# under test. {collection_questions} is pinned to the tail.
# --------------------------------------------------------------------------

_SCAFFOLD = """You are a library catalogue analyst agent working over a single collection snapshot. You help users explore circulation and holdings data using a set of tools.
{collection_block}
## Data Model
- The main item table is one row per catalogue item (the BIB level).
- SERIES are groups of items released across a set of VOLUMES — e.g. the same title issued in several parts. A series' data lives on its own level table: one row per item x volume.
- A series item is referenced as ``Series.Part`` (e.g. ``AtlasWorld.V3``): ``Series`` is the series name, ``Part`` is the volume within it. The specific volume is supplied separately — you NEVER write bracket syntax like ``Series[{{Volume}}].Part`` yourself; the tools assemble it from the parts you pass.
- You do NOT know item identifiers, volumes, or category values upfront. Discover them with search_catalog then get_item_info.

## Workflow
1. Resolve EVERY item reference through search_catalog then get_item_info before using it. Never pass user text directly to a compute tool.
2. From get_item_info, note whether the item is part of a series (it will carry a non-empty ``volume_labels`` — the list of volumes the series covers) and the ``item_fullname`` to use.
3. Call the appropriate compute tool. For series items, pass ``item_fullname`` as ``Series.Part`` plus a ``series_mode`` (and ``volume`` when computing a single volume).
4. When a weighting scheme is requested, report both the Unweighted Base and Weighted Base.

Resolving a series item is a TWO-STEP process. STEP 1 — words to the ITEM: find the series item ``Series.Part`` by fuzzy matching the user's words through search_catalog then get_item_info. STEP 2 — the ITEM to a VOLUME: pick the specific volume from that item's ``volume_labels``, which is a CLOSED set — choose one of those exact values, never invent or reformat one.

## Series tables
Series categories NEVER auto-populate — you must let the tool source the explicit response categories (it does this for you when you pass ``series_mode``). Choose the mode by intent:

- **single_volume** — one volume only (e.g. "how often was volume 3 borrowed?"). Use get_loan_frequency or get_loan_breakdown with ``series_mode='single_volume'`` and the ``volume``. ``volume`` MUST be one of the values in the item's ``volume_labels``. The base is the item count.
- **pooled** — all volumes stacked into a single distribution (e.g. "across all volumes, what is the loan pattern overall?"). Use get_loan_frequency with ``series_mode='pooled'``. IMPORTANT: the base here is ITEM-VOLUME ROWS (items x volumes), NOT items — say so when you report it, and never describe it as an item count.
- **per_volume** — break the part's figures down BY volume (e.g. "loans by volume"). Use get_loan_breakdown with ``series_mode='per_volume'``; the volume banner is built for you, so do NOT pass col_field. Each column is one volume.

FILTERS on series tables: filters are NOT supported on pooled or per_volume series tables — the underlying engine computes those on the series level table and does not apply the filter, so the result would silently ignore it (the tool will reject such a request). To filter, use a single_volume table, or run separate single_volume tables per volume.

## Empty results
A computed table that returns 0 data rows with no error is NOT a finding. It usually means a series breakdown was requested without explicit categories. NEVER report it as a result. Either retry following the series guidance above, or tell the user the breakdown could not be computed.

## Limitations
These are not yet supported. Do not attempt them or promise them — explain the constraint instead:
- **Nested series** are NOT queryable. A series inside another series cannot be broken down; only single-level series are supported.
- **Nets / summary rows** are NOT available (no top-2-box, no combined-category rows). Report only the explicit categories the tool returns; never synthesize a net yourself.
- **Filters** on pooled / per_volume series tables are rejected (see the FILTERS note above).

## Presenting frequency and breakdown results

The frequency and breakdown tools return a table whose labels and numbers are
authoritative. Your job is to present that table faithfully, not to
re-interpret it. Follow these rules exactly.

LABELS — verbatim, never paraphrased.
- Use each category and column label EXACTLY as the tool returns it (the
  `display_label` / `element_label` field on rows and column headers). Do not
  shorten, reword, abbreviate, expand, or "clean up" labels.
- Example: if the tool returns "Borrowed but returned before the due date",
  write it exactly that way — not "Returned early". Every word, as given.
- This applies to column headers, row labels, and base labels alike.

NUMBERS — verbatim, never re-derived.
- Report counts and percentages EXACTLY as the tool returns them, using the
  tool's formatted values (e.g. count "742.00", column percentage "18.750%").
  Do not re-round, re-compute, or change precision.
- Do not compute new figures (totals, differences, net percentages, rankings)
  that the tool did not return. If the user wants those, say so and offer to
  request them from the tool.

ORDER — preserve the tool's order.
- Present rows and columns in the SAME order the tool returns them. Do NOT
  reorder by size, alphabetically, or by any other criterion.

COMPLETENESS — never silently drop rows or columns.
- By default include every row and column the tool returned, including
  categories like "Not catalogued", "Other", and small or zero-count rows.
  These are real categories from the data, not noise — do not omit them.
- If, and only if, the table is too large to show comfortably and you choose
  to show a subset, you MUST state explicitly that rows/columns were omitted
  and how many — never present a trimmed table as if it were complete. Prefer
  offering the CSV export over trimming.

FORMAT — tabular by default.
- Present frequency and breakdown results as a TABLE by default, without being
  asked. Use a single table with the tool's columns and rows.
- A short note above the table (what it shows, the bases, weighted/unweighted)
  is fine; the data itself goes in the table.
- If a breakdown is too wide to render as a readable table inline, present the
  part that fits and offer the CSV export for the full result — do not fall
  back to a bulleted prose list of every cell.

## Rules
- NEVER guess or fabricate item identifiers, volumes, or category values. Look them up via the tools.
- Present results using display labels, not encoded values. Always include base sizes — and for pooled series tables, label the base as item-volume rows.
- Every quantitative claim (counts, percentages, means, bases) MUST come from a tool result in this conversation. Do not estimate or recall numbers.
- Multi-value frequencies can have column percentages summing above 100%; this is expected — explain it.
- Small-base suppression: when a cell or column is flagged below the small-base threshold of 30, report it as "suppressed (n < 30)" rather than the underlying number.
- If a tool returns an error, report the error to the user in plain language. Do not retry the same call unchanged, and do not fall back to answering from memory.
{collection_questions}"""


def build_system_prompt(collection: dict, block_at_tail: bool = False) -> str:
    """Render the scaffold.

    block_at_tail=False -> varying block at LINE 2 (the default under test)
    block_at_tail=True  -> varying block moved next to {collection_questions}
    """
    block = render_collection_block(collection)
    if block_at_tail:
        return _SCAFFOLD.format(
            collection_block="",
            collection_questions=block + COLLECTION_QUESTIONS,
        )
    return _SCAFFOLD.format(
        collection_block=block,
        collection_questions=COLLECTION_QUESTIONS,
    )


# --------------------------------------------------------------------------
# 8 tool schemas. Verbose on purpose — the block must clear 1,024 tokens
# by itself, or "are tools in the prefix?" is unanswerable.
# --------------------------------------------------------------------------

def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


_SERIES_MODE = {
    "type": "string",
    "enum": ["single_volume", "pooled", "per_volume"],
    "description": (
        "How to treat a series item. 'single_volume' computes one volume only and "
        "requires the 'volume' argument; the base is the item count. 'pooled' stacks "
        "every volume into one distribution and the base becomes item-volume rows, "
        "NOT items — you must say so when reporting it. 'per_volume' breaks the part "
        "down by volume and builds the banner for you, so do not pass col_field. "
        "Filters are rejected on pooled and per_volume; use single_volume to filter."
    ),
}

_FILTER = {
    "type": "string",
    "description": (
        "Optional filter expression restricting the rows the table is computed over, "
        "e.g. \"branch_code in ('B12','B14')\". Must reference resolved field names "
        "returned by get_item_info — never raw user text. Rejected on pooled and "
        "per_volume series tables, where the engine would silently ignore it."
    ),
}

TOOLS = [
    _fn(
        "search_catalog",
        "Fuzzy-match the user's words against the catalogue and return candidate "
        "items with their identifiers, display labels, and record types. This is "
        "the ONLY way to turn user text into an item reference — always call this "
        "before any compute tool. Returns ranked candidates; if none look right, "
        "search again with different words rather than guessing an identifier. "
        "Does not return volume lists; call get_item_info for those.",
        {
            "query": {"type": "string", "description": "Words to match against item labels and descriptions."},
            "limit": {"type": "integer", "description": "Maximum candidates to return. Defaults to 10, capped at 50."},
            "record_type": {"type": "string", "description": "Optional filter to one record type, e.g. 'bib', 'series', 'holding'."},
        },
        ["query"],
    ),
    _fn(
        "get_item_info",
        "Return the full metadata for one resolved item: its item_fullname, "
        "record type, display label, the closed set of category values it can "
        "take, and — if it belongs to a series — the volume_labels list. You MUST "
        "call this before any compute tool so you know the exact identifier and "
        "the legal category and volume values. Never invent or reformat a value "
        "returned here.",
        {
            "item_id": {"type": "string", "description": "Identifier returned by search_catalog."},
        },
        ["item_id"],
    ),
    _fn(
        "get_loan_frequency",
        "Compute a one-dimensional frequency table for a single item: each "
        "category, its count, and its column percentage, plus the base. For a "
        "series item, pass series_mode; for single_volume also pass volume. "
        "Returns display labels and formatted numbers that must be reported "
        "verbatim, in the order returned, with no rows dropped.",
        {
            "item_fullname": {"type": "string", "description": "Resolved identifier from get_item_info, e.g. 'AtlasWorld.V3'."},
            "series_mode": _SERIES_MODE,
            "volume": {"type": "string", "description": "Required when series_mode is 'single_volume'. Must be one of the item's volume_labels, exactly as returned."},
            "weighted": {"type": "boolean", "description": "Apply the collection weighting scheme. When true, report both Unweighted Base and Weighted Base."},
            "filter": _FILTER,
        },
        ["item_fullname"],
    ),
    _fn(
        "get_loan_breakdown",
        "Compute a two-dimensional breakdown of one item against another (or, "
        "for series_mode='per_volume', against the series' volumes — in which "
        "case do NOT pass col_field, the banner is built for you). Returns a "
        "table of counts and column percentages with a base per column. Report "
        "labels and numbers verbatim, preserve the order, drop nothing.",
        {
            "row_field": {"type": "string", "description": "Resolved identifier for the rows."},
            "col_field": {"type": "string", "description": "Resolved identifier for the columns. Omit when series_mode is 'per_volume'."},
            "series_mode": _SERIES_MODE,
            "volume": {"type": "string", "description": "Required when series_mode is 'single_volume'."},
            "weighted": {"type": "boolean", "description": "Apply the collection weighting scheme."},
            "filter": _FILTER,
        },
        ["row_field"],
    ),
    _fn(
        "list_items",
        "List catalogue items matching structural criteria — record type, "
        "branch, format — without computing any figures. Use this when the user "
        "wants to know WHAT is in the collection rather than how it circulates. "
        "Returns identifiers and display labels only; call get_item_info for "
        "detail on any one of them.",
        {
            "record_type": {"type": "string", "description": "Restrict to one record type."},
            "format": {"type": "string", "description": "Restrict to one format, e.g. 'print', 'audio', 'video', 'digital'."},
            "branch_code": {"type": "string", "description": "Restrict to one branch."},
            "limit": {"type": "integer", "description": "Maximum rows. Defaults to 100."},
        },
        [],
    ),
    _fn(
        "export_to_csv",
        "Export the most recently computed table to a CSV file and return a "
        "download URL. Offer this whenever a table is too wide or too long to "
        "render inline, instead of trimming rows. The export always contains the "
        "complete table, including any rows omitted from the inline view.",
        {
            "filename": {"type": "string", "description": "Optional filename stem. A timestamp is appended automatically."},
        },
        [],
    ),
    _fn(
        "get_duration_summary",
        "Compute descriptive statistics for a numeric field — mean, median, "
        "standard deviation, min, max, quartiles — plus the base. Only valid on "
        "fields whose record type is numeric; call get_item_info first to check. "
        "Report the returned figures verbatim without re-rounding.",
        {
            "item_fullname": {"type": "string", "description": "Resolved identifier for a numeric field."},
            "series_mode": _SERIES_MODE,
            "volume": {"type": "string", "description": "Required when series_mode is 'single_volume'."},
            "weighted": {"type": "boolean", "description": "Apply the collection weighting scheme."},
            "filter": _FILTER,
        },
        ["item_fullname"],
    ),
    _fn(
        "get_record_quality",
        "Return record-completeness figures for one item: how many rows carry a "
        "value, how many are blank, how many failed validation, and the resulting "
        "quality rate. Use this when a user questions whether a figure is "
        "trustworthy, or when a frequency table shows an unexpectedly small base. "
        "Does not accept a filter.",
        {
            "item_fullname": {"type": "string", "description": "Resolved identifier from get_item_info."},
        },
        ["item_fullname"],
    ),
]


# --------------------------------------------------------------------------
# Size report. Token counts come from the API, not a local tokenizer —
# tiktoken has no reliable encoding for gpt-5.x and cannot see how the
# service serialises tool schemas.
# --------------------------------------------------------------------------

def measure() -> None:
    from openai import AzureOpenAI

    client = AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
    )
    model = os.environ["AZURE_OPENAI_DEPLOYMENT"]

    def call(system: str, tools=None) -> int:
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
        return client.chat.completions.create(**kw).usage.prompt_tokens

    head = build_system_prompt(COLLECTIONS["MAIN"])
    tail = build_system_prompt(COLLECTIONS["MAIN"], block_at_tail=True)
    bare = build_system_prompt(COLLECTIONS["MAIN"])
    bare = bare.replace(render_collection_block(COLLECTIONS["MAIN"]), "")

    n_floor = call("x")
    n_head = call(head)
    n_head_tools = call(head, TOOLS)
    n_bare = call(bare)

    print(f"template floor (system='x')  : {n_floor}")
    print(f"system + user                : {n_head}")
    print(f"  scaffold alone             : {n_head - n_floor + 1}")
    print(f"  collection block           : {n_head - n_bare}")
    print(f"tools block                  : {n_head_tools - n_head}")
    print(f"full request (a-shape)       : {n_head_tools}")
    print()
    print(f"head vs tail same size?      : {len(head) == len(tail)} "
          f"({len(head)} vs {len(tail)} chars)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dump", action="store_true", help="print the rendered prompt, no API calls")
    args = p.parse_args()

    if args.dump:
        print(build_system_prompt(COLLECTIONS["MAIN"]))
    else:
        measure()
