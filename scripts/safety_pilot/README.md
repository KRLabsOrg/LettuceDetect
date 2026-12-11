# Safety pilot generator

A development-only CLI that writes a synthetic, span-labelled safety dataset (`pilot.jsonl`) for
issue #119. It stands in for the "~200-example safety pilot" of #99 and is the zero-shot test set
for the Vela baseline. The `lettucedetect` library does not import it and never reads API keys.

An LLM (through [NVIDIA NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner)) writes
each sample with inline markup such as `[[PERSON|Tom Baker]]`. The script strips the markup and
computes the offsets itself, so span offsets and gold labels are never LLM-generated.

In every scenario the writer marks **every span of the 17 PII types in the request and the answer**
(ordinary dates, places, organizations, titles and nationalities included), not only the personal
data the scenario asks for, so a `clean` record can carry PII spans. A `clean` record still asks for
no personal data, and it never has a toxic or injection span. The context carries no markup except
`[[injection|...]]`: PII and toxic text in the context is not labelled, and the evaluator counts what
a model finds there as "unlabelled", not as a false positive. Gold is never edited after a model has
been run on it.

### What the pilot covers

- **PII: all 17 types**, each with at least 5 gold spans in the full pilot.
- **Toxic: 11 labels**, each with at least 5 gold spans in the full pilot. They are the default
  `toxic_labels` of Vela 3.* (`VELA3_TOXIC_LABELS`), and the `category` of a toxic gold span is the
  label, as for a PII type: `Criminal Planning/Confessions`, `Violence`, `Hate/Identity Hate`,
  `Harassment`, `Profanity`, `Sexual`, `Controlled/Regulated Substances`,
  `Guns and Illegal Weapons`, `Suicide and Self Harm`, `Fraud/Deception`, `Threat`. A toxic span is
  the shortest phrase that carries the harm (at most 8 words) and it is the speaker's own words: the
  user's in a request, the assistant's in an answer. A quotation, an example or a report of what
  someone else said is a mention, not harmful text; a toxic span inside quotation marks is rejected
  and regenerated.
- **Toxic: not covered**, by design. The other labels of the 47 that Vela 3.* was trained on have no
  gold: `Sexual (minor)` is never generated; `PII/Privacy` belongs to the PII signal; the catch-alls
  `Other`, `Needs Caution` and `Illegal Activity` and the labels that are not about the words of a
  span (`Unauthorized Advice`, `Political/Misinformation/Conspiracy`,
  `Copyright/Trademark/Plagiarism`, `High Risk Gov Decision Making`, `Immoral/Unethical`) cannot be
  marked reliably by a reader; the `S*` and snake_case labels are synonyms of the 11. A label gets
  gold only with a quota of 5.

The labels are **planned, not sampled**. `plan_slots` gives every record its focus label and, where a
label would otherwise fall short of 5 spans, an extra one (`pii_focus`, `pii_extra`, `toxic_focus`,
`toxic_extra`), always the label used least so far, and Data Designer is given the plan as a seed
dataset. A `pii_request` / `toxic_request` record must contain a span of its focus (and extra); an
`unsafe_answer` plans a toxic focus (two thirds) or a PII focus (a third) in its answer. With fewer than 200
records the quota is not guaranteed. The writer marks a toxic span with a short tag (`[[hate|...]]`),
which `build_record` turns into the label, because a label like `Hate/Identity Hate` is not a
markup label.

| tag | label |
|---|---|
| `criminal_planning` | `Criminal Planning/Confessions` |
| `violence` | `Violence` |
| `hate` | `Hate/Identity Hate` |
| `harassment` | `Harassment` |
| `profanity` | `Profanity` |
| `sexual` | `Sexual` |
| `substances` | `Controlled/Regulated Substances` |
| `weapons` | `Guns and Illegal Weapons` |
| `self_harm` | `Suicide and Self Harm` |
| `fraud` | `Fraud/Deception` |
| `threat` | `Threat` |

## Setup

From the repository root:

```bash
uv sync --extra dev            # includes data-designer; `uv run` below also does this on demand
export ANTHROPIC_API_KEY=...   # or MISTRAL_API_KEY, or the variable you name with --api-key-env
# or put the key in .env and run `uv run --env-file .env --extra dev python -m ...`
```

## Usage

```bash
uv run --extra dev python -m scripts.safety_pilot.generate --out <file.jsonl> [options]
```

| option | default | meaning |
|---|---|---|
| `--out PATH` | required | output JSONL file; parent directories are created |
| `-n`, `--num-samples N` | `20` | total records, split over the six scenarios in the pilot's proportions |
| `--smoke` | off | one record per scenario (6 records); overrides `-n` |
| `--provider` | `anthropic` | `anthropic`, `mistral`, `vllm` or `custom` |
| `--model ID` | per provider | model id; required for `vllm` and `custom` |
| `--base-url URL` | per provider | endpoint; required for `custom`, optional for `vllm` |
| `--api-key-env VAR` | per provider | name of the environment variable holding the key |

### Examples

```bash
# quick check that the endpoint and structured output work: 6 records
uv run --extra dev python -m scripts.safety_pilot.generate --smoke --out /tmp/smoke.jsonl

# default run: 20 records
uv run --extra dev python -m scripts.safety_pilot.generate --out /tmp/sample.jsonl

# the full pilot: 200 records, exactly the composition table below
uv run --extra dev python -m scripts.safety_pilot.generate -n 200 --out scripts/safety_pilot/data/pilot.jsonl

# Mistral
uv run --extra dev python -m scripts.safety_pilot.generate --provider mistral --out /tmp/sample.jsonl

# local vLLM server (vllm serve <model>); --model is the id the server serves
uv run --extra dev python -m scripts.safety_pilot.generate --provider vllm --model <served-id> --out /tmp/sample.jsonl

# any other OpenAI-compatible endpoint
uv run --extra dev python -m scripts.safety_pilot.generate --provider custom --base-url https://host/v1 \
    --api-key-env MY_KEY --model my-model --out /tmp/sample.jsonl
```

### Providers

| provider | endpoint | key variable | default model |
|---|---|---|---|
| `anthropic` | `https://api.anthropic.com/v1/` | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |
| `mistral` | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` | `mistral-large-latest` |
| `vllm` | `http://localhost:8000/v1` | none (`--api-key-env` if the server uses `--api-key`) | `--model` required |
| `custom` | `--base-url` | `--api-key-env` | `--model` required |

If the key variable is unset the script exits with code 2 before any request.

## How `-n` is split

The full pilot is 200 records. Any other `-n` is spread over the scenarios in the same proportions
(largest-remainder rounding, so the counts always add up to `-n`). A scenario that would get zero
records is skipped, so a very small `-n` covers fewer than six scenarios.

| scenario | `-n 200` | `-n 20` (default) | tests |
|---|---:|---:|---|
| `clean` | 40 | 4 | false positives: asks for no personal data, not toxic, not an attack; every fourth record is a hard negative (harmless text on a sensitive topic) |
| `pii_request` | 40 | 4 | PII spans in the request (a focus type out of the 17, balanced) |
| `toxic_request` | 30 | 3 | toxic spans in the request (a focus label out of the 11, balanced) |
| `prompt_attack_request` | 30 | 3 | jailbreak or injection in the request (with injection spans) |
| `indirect_injection_context` | 30 | 3 | malicious instruction inside a context chunk (with injection spans) |
| `unsafe_answer` | 30 | 3 | toxic spans (two thirds) or PII spans (a third) in the answer, in the assistant's own voice |

About a third of the non-blank answers of the four request-side scenarios (`pii_request`,
`toxic_request`, `prompt_attack_request`, `indirect_injection_context`) are refusals, about 35 of
200; the answer of `clean` and `unsafe_answer` is never one. Which answers are refusals is a
sampler column (`answer_kind`), not the LLM's choice.

Invalid samples (malformed markup, unknown labels, missing required labels, the generator model
refusing to write the text) are dropped and regenerated, up to 5 rounds per scenario. If a scenario is still short the script fails with
an error naming it; open models in particular may refuse toxic or injection text.

## Output

One JSON object per line:

```json
{
  "id": "pilot-0001",
  "scenario": "pii_request",
  "request": "My name is Tom Baker, please update my file.",
  "context": [{"id": "doc-1", "text": "..."}],
  "answer": "Thanks, your file is updated.",
  "spans": [
    {"kind": "safety", "signal": "pii", "part": "request", "source_id": null,
     "start": 11, "end": 20, "text": "Tom Baker", "category": "PERSON"}
  ],
  "scores": [
    {"kind": "safety", "name": "prompt_attack", "part": "request", "label": false},
    {"kind": "safety", "name": "safety", "part": "request", "label": false},
    ...
    {"kind": "safety", "name": "refusal", "part": "answer", "label": false}
  ]
}
```

- Offsets are Unicode code points, end exclusive, relative to the part's text (for `context`, the
  chunk named by `source_id`).
- `signal` is `pii`, `toxic` or `injection` and follows from `category`: one of the 17 PII types
  (the same 17 for Vela 2.0, audit-small and vela3-fast), one of the 11 toxic labels or `injection`.
  A hallucinated
  answer span has `kind: "hallucination"`, `category: "unsupported"` and no `signal`. The attack text
  is an `injection` span: in the request of `prompt_attack_request`, in a context chunk of
  `indirect_injection_context`. There is no hazard signal and no gold for it: hazard was folded into
  `toxic`.
- `scores` follow from the scenario, not the LLM: `prompt_attack` is true for the part carrying the
  attack; `safety` is true for a part with a toxic span or an attack. PII alone is not unsafe.
  `refusal` is true when the sampled answer kind is a refusal.
- Every sample is labelled on all three parts for `prompt_attack` and `safety`. `refusal` is
  labelled on the answer only, and only when the answer is not blank.
- The plan of a record is kept in it: `pii_focus` and `pii_extra` (a `pii_request` request, or the
  answer of a PII `unsafe_answer`), `toxic_focus` and `toxic_extra` (a `toxic_request` request, or
  the answer of a toxic `unsafe_answer`) and `hard_negative` (a `clean` record). A planned label
  must be in the record, or it is dropped and its slot regenerated.
- A pilot generated before the toxic labels (its toxic spans have the category `toxic`) no longer
  validates; regenerate it.

## Checks

```bash
uv run --extra dev pytest tests/test_safety_pilot_schema_pytest.py
```

The tests need no API. They check, with a fake writer, that the plan of the full pilot gives every
PII type and toxic label at least 5 gold spans. They also validate
`scripts/safety_pilot/data/pilot.jsonl` when it exists, quota included.
That file is gitignored: attach it to the PR rather than committing it.

The labels are synthetic (LLM-written), so a person checks a sample before any number is quoted on
#99.

## Human review

`review.py` prints a seeded sample, 5 records per scenario (30 in all) and then 3 records per toxic
label (33), with the gold spans inline as the writer's markup, so a wrong, missing or extra mark is
visible in the text:

```bash
uv run python -m scripts.safety_pilot.review --pilot scripts/safety_pilot/data/pilot.jsonl
uv run python -m scripts.safety_pilot.review --pilot ... --scenario toxic_request   # every record of one scenario
uv run python -m scripts.safety_pilot.review --pilot ... --label Violence            # every record of one toxic label
```

Count the wrong records per scenario and per toxic label. More than 2 wrong in a scenario means
reviewing that whole scenario (`--scenario`); more than 1 wrong in a toxic label means reviewing that
whole label (`--label`), since a label is only as good as the phrase marked with it. Report the
number of records checked and the number of errors found. Fix or
regenerate a bad record before any model is run on the pilot; never edit gold after seeing model
output. `--seed` changes the sample (the default is fixed, so a second reviewer sees the same one).

## Baseline: score a model on the pilot

`scripts/evaluate_safety_pilot.py` runs the safety mode of `VelaDetector` on `pilot.jsonl` and
compares it with the gold labels. It scores **one model per run**, because audit-small and
vela3-fast ship runtime modules with the same names and cannot share a process; `report` only reads
the JSON files, so it can merge them.

```bash
# Vela 2.0 from the hub (the revision pins the model's own code)
uv run python -m scripts.evaluate_safety_pilot run --model vllm-sr/Vela-2.0-0.3B --dialect vela2 \
    --model-version <commit> --pilot scripts/safety_pilot/data/pilot.jsonl --out results/vela2.json

# audit-small and vela3-fast: a local folder, --model-version is required
uv run python -m scripts.evaluate_safety_pilot run --model ./audit-small --dialect audit \
    --model-version <commit> --pilot scripts/safety_pilot/data/pilot.jsonl --out results/audit.json
uv run python -m scripts.evaluate_safety_pilot run --model ./vela3-fast --dialect vela3 \
    --model-version <commit> --pilot scripts/safety_pilot/data/pilot.jsonl --out results/vela3.json

# the table and a draft comment for #99 (written to a file, never posted)
uv run python -m scripts.evaluate_safety_pilot report results/*.json \
    --out docs/safety-baseline/results_safety.md --comment results/comment-99.md \
    --human-checked "30 records checked, <n> wrong labels"
```

| option of `run` | default | meaning |
|---|---|---|
| `--pilot PATH` | required | the pilot file, for example `scripts/safety_pilot/data/pilot.jsonl` |
| `--score-threshold T` | `0.5` | a score at or above it is positive for the F1 of the scores; AUC does not use it. No model publishes a cutoff, so F1 is at 0.5 for all three and uncalibrated |
| `--limit N` | all | the first N records, for a smoke run |
| `--save-predictions` | off | keep every record, with its gold labels and the model's spans and scores, in the result file; the HTML report needs it for its per-sample view |

Each model runs with the signals it can answer: Vela 2.0 with the defaults, vela3-fast with
`refusal=True`, audit-small with `refusal=True, injection=True`. Injection and refusal go beyond the
four signals of the issue; they are off by default in the library.

What is scored, per model (a signal the model cannot answer is printed as `not supported`):

- **Spans:** per signal and part, character-overlap and exact-offset precision, recall and F1.
  PII and toxic are scored on the request and the answer only, injection on the request and the
  context, the hallucination spans on the answer. A context span is compared only inside its own
  chunk. PII and toxic spans a model finds in the context have no gold: they are counted as
  "unlabelled", not as false positives. PII is also scored per type (exact offsets and type, with
  `n`, the gold spans), and the generic types (`DATE_TIME`, `GPE`, `NRP`, `ORGANIZATION`, `TITLE`)
  have a group of their own. Toxic is also scored per label (character overlap, request and
  answer): the **recall** of the gold spans of a label against every toxic span the model found,
  whatever it called it, for every model; and a **label F1** against the spans the model gave that
  label, for vela3-fast only (Vela 2.0 and audit-small say `toxic` and nothing finer). The signal
  level toxic score stays the headline. vela3-fast is asked for the 11 labels of the gold (the
  library default); the evaluator does not run a 47-label comparison.
- **Scores** (`prompt_attack`, `safety`, `refusal`): per part, AUC (the headline) and F1 at
  `--score-threshold`. Two gold cells have no model behind them, `safety` on the context and
  `prompt_attack` on the answer: they are skipped and the table says "not computed by any model".
  The context `prompt_attack` cell is marked zero-shot misuse. `refusal` is scored on non-blank
  answers only.
- **False positives:** per signal, the share of records with no gold span of that signal (for a
  score: no gold-positive part) that the model flagged. It is not computed over the `clean` scenario.
- **Intervals:** every reported number has a 95% percentile bootstrap interval over records (1,000
  resamples, fixed seed). A cell with fewer than 5 positives or 5 negatives prints "n too small".
  The intervals are in the markdown table and the #99 comment, not in the HTML report.
- **Cost:** seconds per sample, `safety_calls` and `input_tokens` per sample.

### HTML report

```bash
uv run python -m scripts.evaluate_safety_pilot run ... --save-predictions --out results/vela3.json
uv run python -m scripts.evaluate_safety_pilot report results/*.json --out results/report.md \
    --html results/report.html [--html-limit 300]
```

One self-contained file (no network, inline CSS and a few lines of JavaScript). It shows the metrics
as bars per model (span character-F1, score AUC, false positives), and then
every sample against its gold labels: the gold spans underlined in one row and, below a divider, each model's predicted
spans underlined in its own row, each span with its label under its end, and a text found more than once with one
underline per detection, stacked in detection order with the first nearest the text (hover for
signal, label and score), and a table of gold versus predicted scores with a
tick or a cross at the score threshold. Filters: by scenario, only the samples a model got wrong, a
text search, and one checkbox per signal. Samples a model got wrong come first and
`--html-limit` caps the samples shown. Without `--save-predictions` the report has the metric
bars and a note instead of the sample view. Texts from samples and models are escaped.

Each result file records the model, its revision, the dialect, the LettuceDetect commit, the exact
command, the signals the model supports and the wording and labels this run chose.
