# Detection Methods

LettuceDetect supports four ways to detect hallucinations, each with different trade-offs.

## Transformer (Recommended)

Fine-tuned encoder models that classify each token in the answer as supported or hallucinated. Best balance of speed and accuracy.

```python
detector = HallucinationDetector(
    method="transformer",
    model_path="KRLabsOrg/lettucedect-large-modernbert-en-v1"
)
```

**How it works:** The model reads the context, question, and answer together. It labels each answer token, then merges consecutive hallucinated tokens into character spans. A single forward pass — fast enough for production use (30-60 samples/sec on GPU).

**When to use:** Production systems, latency-sensitive applications, or when you need precise span locations.

## LLM-based

Uses OpenAI-compatible APIs (GPT-4, Claude, etc.) for hallucination detection. No fine-tuning needed.

```python
detector = HallucinationDetector(method="llm", model_path="gpt-4o-mini")
```

**How it works:** Sends context + question + answer to the LLM with a prompt requesting hallucination spans in a structured format.

**When to use:** Quick prototyping, or when you want the LLM to explain *why* something is hallucinated.

### Backends

Beyond OpenAI-compatible APIs, the detector now ships an `LLMClient` abstraction with an AWS Bedrock backend. Select it with `provider`, or pass your own `client` for a custom backend:

```python
detector = HallucinationDetector(
    method="llm",
    provider="bedrock",
    model="anthropic.claude-3-5-sonnet-20240620-v1:0",
    region_name="us-east-1",
)
```

The OpenAI backend uses strict JSON-schema structured output; Bedrock obtains the same structured output through a forced tool call.

### Reasoning and confidence

Set `include_reasoning=True` to make the model reason before it judges. The response opens with a claim-by-claim `analysis` scratchpad, and each span carries a short `reasoning`, a `confidence` score (0–1), and an `is_hallucination` verdict. Spans the model talks itself out of (verdict `false`) are discarded automatically, and the `confidence`/`reasoning` keys are added to the returned spans.

```python
detector = HallucinationDetector(
    method="llm",
    model="gpt-4.1-mini",
    include_reasoning=True,
    min_confidence=0.7,   # drop low-confidence spans
)
```

`min_confidence` filters out spans scored below the threshold (only meaningful together with `include_reasoning`).

### Taxonomy classification

Set `include_taxonomy=True` to classify each hallucination into one of the unified taxonomy categories, or pass a list of category names to use a custom set. The chosen label is returned under a `category` key on each span.

```python
detector = HallucinationDetector(method="llm", model="gpt-4.1-mini", include_taxonomy=True)
```

With `include_taxonomy=True` the unified taxonomy is used, with these categories:

| Category | Definition |
|---|---|
| `contradiction` | The span directly conflicts with the context: the context states one thing and the answer asserts a different, incompatible thing. |
| `unsupported_addition` | The span asserts something the context neither states nor implies — plausible, but not derivable from the context. |
| `fabricated_reference` | The span references a named element (identifier, section, file, entity, attribute) that does not appear anywhere in the context. |

Pass a `{category: description}` dict instead of `True` to classify against your own taxonomy. The descriptions are injected into the prompt so the model knows what each label means:

```python
detector = HallucinationDetector(
    method="llm",
    model="gpt-4.1-mini",
    include_taxonomy={
        "unsupported_claim": "a statement not backed by anything in the source",
        "contradiction": "directly contradicts the source",
        "wrong_entity": "right relation but the wrong name, place, or number",
    },
)
```

You can also pass a plain list of names; definitions are reused from the built-in taxonomy where the name matches and omitted otherwise.

### Verification pass

Set `verify=True` to run a second, deliberately strict pass that re-judges each flagged span against the source and drops the ones it cannot confirm. Spans the verifier does not return are kept, so a malformed verdict never silently discards confirmed detections.

```python
detector = HallucinationDetector(method="llm", model="gpt-4.1-mini", verify=True)
```

These options compose freely and are all cached, so repeated runs over the same inputs avoid redundant API calls.

## RAG Fact Checker

Triplet-based fact checking that breaks the answer into structured claims and verifies each one.

```python
detector = HallucinationDetector(method="rag_fact_checker", model_path="gpt-4o-mini")
```

**How it works:** Extracts (subject, predicate, object) claims from the answer, then checks each claim against the context.

**When to use:** When you want claim-level granularity and structured verification results.

## Vela 2.0

[Vela 2.0](https://huggingface.co/collections/vllm-sr/vela-20) models (a 0.3B encoder; 0.8B, 4B and 9B decoders) answer typed SystemOne questions about a request, a context and an answer. `VelaDetector` asks the hallucination span question and returns the unsupported spans of the answer with their probability as score.

**How it works:** The question and the sources go to Vela as one context, in the format it was trained on (`User request: <question>` followed by the sources). An input over the 8,192-token window is cut, and the result carries the `input_truncated` warning instead of failing.

Run the model in-process. Its code ships in the model repository and runs with `trust_remote_code=True`, so pin `revision` to a commit you have reviewed:

```python
from lettucedetect.detectors import Chunk, SourcesInput, VelaDetector

detector = VelaDetector.from_pretrained("vllm-sr/Vela-2.0-0.3B", revision="<commit>")
result = detector.detect(
    SourcesInput(
        question="When does it ship?",
        sources=[Chunk(id="doc-1", text="Ships Friday.")],
        answer="Ships Monday.",
    ),
    min_score=0.5,
)
```

Or call a SystemOne server (`POST /v1/systemone`), such as the `vela2_serve.py` script in the model repository. The URL and the key come from the caller; nothing is read from the environment:

```python
detector = VelaDetector.from_server(
    "http://127.0.0.1:8001", model="vllm-sr/Vela-2.0-0.3B", api_key="<key>"
)
```

Call `detector.close()`, or use the detector in a `with` block, to close its HTTP connections when it is no longer needed.

A rejected key raises `ConfigurationError`. A timeout, a connection error, a rate limit, a server error or an unreadable reply raises `UpstreamError`, with `retryable` set when a retry can help. Install the in-process runtime with `pip install 'lettucedetect[vela]'`; the server mode needs no extra.

### audit-small and vela3-fast

`VelaDetector` also runs the hallucination question on [KRLabsOrg/audit-small](https://huggingface.co/KRLabsOrg/audit-small) and [vllm-sr/vela3-fast](https://huggingface.co/vllm-sr/vela3-fast). They answer SystemOne a little differently, so say which one you hold with `VelaConfig(dialect=...)`: `"vela2"` (the default), `"audit"` or `"vela3"`. The dialect is never guessed from a reply.

The library never imports a model's own runtime files, so for these two you load the model and pass it in. `VelaDetector.from_pretrained` loads through `AutoModel`, which only works for a model that has a `system_one` method behind it; for audit-small and vela3-fast it raises `ConfigurationError` (`invalid_config`) after loading. Both cards pin `transformers==5.17.0`; the `vela` extra allows newer versions, which worked in a smoke run but is not a guarantee. Fill in `<commit>` with a revision you have reviewed:

```python
# audit-small
import sys
from huggingface_hub import snapshot_download
from lettucedetect.detectors import VelaConfig, VelaDetector

path = snapshot_download("KRLabsOrg/audit-small", local_dir="audit-small", revision="<commit>")
sys.path.insert(0, path)
from inference import AuditModel

detector = VelaDetector(
    AuditModel.from_pretrained(path),
    config=VelaConfig(dialect="audit"),
    model_id="KRLabsOrg/audit-small",
    model_version="<commit>",
)
```

```python
# vela3-fast: only the weights the detector needs, not the whole 6.6 GB
path = snapshot_download(
    "vllm-sr/vela3-fast",
    local_dir="vela3-fast",
    revision="<commit>",
    allow_patterns=[
        "*.json", "*.py", "model.safetensors", "router_adapter.safetensors",
        "span_adapter.safetensors", "span_sets_adapter.safetensors",
    ],
)
sys.path.insert(0, path)
from vela3_encoder import Vela3Encoder

detector = VelaDetector(
    Vela3Encoder.load(path),
    config=VelaConfig(dialect="vela3"),
    model_id="vllm-sr/vela3-fast",
    model_version="<commit>",
)
```

`vela3-fast` also runs behind its `vela3_server.py` with `VelaDetector.from_server(..., config=VelaConfig(dialect="vela3"))`; audit-small has no server.

Other models of the [Vela 3.0 collection](https://huggingface.co/collections/vllm-sr/vela-30) speak the `"vela3"` dialect too. Checked on CPU with the "Ships Friday." example (each one flagged "Monday"):

| Model | Load with |
|---|---|
| `vela3.1-fast`, `vela3.1-pico-150m` | `Vela3Encoder.load(path)` as for vela3-fast; the span threshold is 0.65 |
| `vela3-lite` | `VelaDetector.from_pretrained("vllm-sr/vela3-lite", config=VelaConfig(dialect="vela3"), revision="<commit>")` (needs `accelerate`; the reply reports 0 `input_tokens`) |

`vela3.1-pico-380m` ships the same runtime files as the 150m, and `vela3-mini`, `vela3-flash` and `vela3-turbo` the same as `vela3-lite`; they were not run. `vela3-fast-vision` is an image model and is not covered.

What differs from Vela 2.0:

- **One process per model.** Both ship modules with the same names (`vela3_encoder`, `vela3_schema`, `ub_d3_common`), so audit-small and vela3-fast cannot be loaded in one Python process.
- **Thresholds.** With `threshold=None` each model uses its own: 0.5 for audit-small, 0.45 for vela3-fast. `VelaConfig.threshold` still overrides it.
- **The question.** audit-small routes a question by its label set and ignores its wording, so `dialect="audit"` accepts only the default `instructions` and `criteria`. On `"vela3"` they are used, but only the `unsupported` label is trained and calibrated.
- **`max_length` is ignored.** audit-small scores a long input in windows and vela3-fast cuts nothing (it refuses over 32,768 tokens), so there is no `input_truncated` warning. An input a model refuses as too long raises `InvalidInputError` (`input_too_long`); a question it rejects raises `UpstreamError` (`invalid_model_output`).
- **The context.** The request and the sources are sent as the `context` part, joined as for Vela 2.0. vela3-fast's card does not document its training layout for the question, so how it scores with this join is worth measuring on your data.

### When to choose Vela

Hallucination example-F1 on the 10,698-example test set and on RAGTruth, as reported by Vela ([EVALUATION.md](https://huggingface.co/vllm-sr/Vela-2.0-4B/blob/main/EVALUATION.md)); the 0.3B number is reproduced in [Vela 2.0 0.3B results](../code-hallucination/results_vela.md):

| Model | 10,698 examples | RAGTruth |
|---|--:|--:|
| Vela 2.0 0.3B (encoder, CPU) | 0.848 | 0.706 |
| Vela 2.0 4B | 0.874 | 0.770 |
| Vela 2.0 9B | 0.885 | 0.774 |
| lettucedect-v2-mmbert-base | 0.869 | 0.743 |
| lettucedect-v2-qwen-2b | 0.921 | 0.817 |

**Choose Vela** when one model should answer more than hallucination: the same Vela call can also return PII spans and prompt-attack and safety scores (not yet exposed by `VelaDetector`), or when you need a CPU model with an 8,192-token window between the encoder and generative lines.

**Choose the LettuceDetect models** for the best hallucination F1, and when you need typed categories: they label each span with the hallucination taxonomy, while Vela returns one `unsupported` label.
