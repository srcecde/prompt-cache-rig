# Prompt-cache tool-list experiments

Measurement rig and raw data behind the post *"Drop one tool from your
request: one GPT-5 version keeps 76% of it cached, another keeps nothing."*

Nothing here is proprietary. Point it at your own deployment and read your
own numbers — expect your *delivery rates* to differ from ours (that is one
of the post's findings); every `cached_tokens` value should still land on a
128-token-multiple boundary.

## Scripts

| file | what it does |
|---|---|
| `cache_rig.py` | The synthetic library-catalogue agent: ~1.9k-token system prompt, 8 verbose tool schemas (~1.5k tokens), a switchable per-collection block. Everything else imports from it. |
| `cache_tool_var.py` | Single-run Test 3: system prompt held identical, tool list varied (drop last / drop first), positive control. Produced the first per-version runs and the Azure-vs-OpenAI provider check. |
| `replicate.py` | Batched Test 3: N runs per model, fresh nonce per run, 30s write-visibility sleep, void detection, per-cell medians. Produced the three replication batches. |
| `diagnose.py` | Delivery reliability: cold write → 30s → identical resend → second resend one second later, rounds interleaved across models so both see the same load. Produced the two diagnostic runs. |
| `probe.py` | Background Tests 1 & 2 (does passing `tools=` alter the early token stream; is the tools block itself inside the first 1,024 tokens). Not used in the post's tables; included for traceability. |

## Data

Five CSVs. **Schemas differ**: the 2026-07-20 files carry per-call
`prompt_tokens` columns (the scripts gained them between runs so the CSVs
hold their own percentage denominators); the 2026-07-17 files predate that.

| file | run | integrity fingerprint |
|---|---|---|
| `replication_batch1_20260717.csv` | batch 1 | `gpt-5.1` rows: (3072,0,1664), (3072,1664,3328), (0,0,3328), (0,1664,3072), (0,1664,3072); `gpt-5.5` void on runs 2 and 5. **Reconstructed** from console output after the original file was overwritten by batch 2 (the script then reused a fixed filename; it now timestamps). Verified against the console log; treat with that provenance in mind. |
| `replication_batch2_20260717.csv` | batch 2 | `gpt-5.1` rows: (0,1664,3328) ×3 then (3072,0,3328) ×2; all runs `ok`. |
| `replication_batch3_20260720.csv` | batch 3 | 10 columns; `gpt-5.4` run 3 = (0,0,2688) — the delayed-write signature; `gpt-5.1` = (3072,1664,3328) ×4 + (3072,0,3328). |
| `diagnose_20260717.csv` | diagnostic 1 | `gpt-5.1` a2 = 3328 ×10; `gpt-5.2` a2 = 3328 ×8, 0 ×2 (both rescued by a3). |
| `diagnose_20260720.csv` | diagnostic 2 | Inverted: `gpt-5.1` a2 = 3328 ×7, 0 ×3 (all rescued); `gpt-5.2` a2 = 3328 ×10. |

If a file on your disk doesn't match its fingerprint, it isn't that file.

## Running

Env (OpenAI direct): `OPENAI_API_KEY`, optional `OPENAI_MODEL`.
Env (Azure): `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`,
`AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` — flip `USE_AZURE`
in the script.

```
python replicate.py    # ~15 min for 4 models x 5 runs; timestamped CSV out
python diagnose.py     # ~12 min for 10 interleaved rounds x 2 models
```

Whole thing costs well under a dollar in tokens. The nonce makes every run
cold by construction; the positive control makes every zero interpretable.
A run whose control returns 0 is void — the write never became visible —
and proves nothing.
