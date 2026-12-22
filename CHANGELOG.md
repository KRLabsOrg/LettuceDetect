# Changelog

All notable changes to LettuceDetect are documented here.

## [0.3.0] - Unreleased

### Added
- `detect(request, *, min_score=0.0, include_tokens=False, include_detail=False)` on every detector. It takes a `SourcesInput` or a `PromptInput` and returns one `Detection` with `spans`, optional `tokens`, optional `detail`, `usage` and `warnings`. Every span has a numeric `score`, and `min_score` drops the spans below it (#126)
- `adetect`: the async version of `detect`. It runs `detect` in a worker thread on the event loop's default executor. That executor is shared with the rest of the service, DNS lookups included, so size it for many concurrent calls. Cancelling `adetect` stops the wait, not the thread. There is no `executor` argument
- `detect_batch`: runs many requests and returns a `list[BatchResult]`, one per request in input order. A `BatchResult` holds the `detection` or the typed `error` of its request, with `ok` and `get_or_raise()`, so one failed request does not discard the others. At most `max_concurrency` requests run at once
- `adetect_batch`: the async version of `detect_batch`. It runs on the same default executor as `adetect` and the same notes apply: size the executor, cancelling stops the wait and not the batch, and there is no `executor` argument
- `EncoderDetector` with `EncoderConfig`: the encoder models on the typed interface. The constructor takes a loaded model and tokenizer and downloads nothing; `EncoderDetector.from_pretrained` loads them and records the resolved Hugging Face commit as `model_version`. `include_tokens=True` returns `TokenScore` items without zero-width special tokens, a `typer` adds `category` and `subcategory` to every span, an input over `max_length` adds the `input_truncated` warning, an answer that does not fit in `max_length` raises `InvalidInputError` (`input_too_long`), model output that cannot form a valid result (NaN scores, invalid offsets) raises `UpstreamError` (`invalid_model_output`), and `detect_batch` scores requests in padded groups of `batch_size`. A used detector can be pickled and deep-copied
- `LLMJudgeDetector` with `LLMJudgeConfig`: the zero-shot and few-shot LLM judge with reasoning, taxonomy and the verify pass. It takes the LLM client as an argument, reads no environment variable and writes no file. Dropped items are reported with the `span_not_found` and `item_malformed` warnings, a skipped verify pass with `verification_skipped`
- `GenerativeDetector` with `GenerativeConfig`: the fine-tuned generative models with their frozen prompt, typed spans and the custom taxonomy forms, on a client the caller passes
- `VelaDetector` with `VelaConfig`: a detector for Vela 2.0 models. `VelaDetector.from_pretrained` loads a model in process (install the new `vela` extra), and `VelaDetector.from_server` calls a SystemOne server through `SystemOneClient`, which closes only an HTTP client it built itself (#118)
- `AuditDetector` with the `audit` dialect, for audit-small, audit-large and audit-9b: `AuditDetector.from_pretrained` loads the model, it reuses `VelaConfig`, and it calls the package's own `AuditModel.system_one` and gives hallucination, personal-data and toxic spans (toxic with the S-code as `category`), attack as a score, spans or both, attack spans over each source chunk (`source_id` set), and unsafe request and answer scores. `VelaConfig.attack_output` chooses the attack form. audit-large and audit-9b ask audit-small's span questions and their decisions with the d3 question ids and wording, read their own `thresholds.json`, have audit-small's cells, and pass keyword arguments other than the download's (for example `batch_size`) to their package, which hands them to the d3 runtime. An audit model has no server, and a second, different audit package in one process raises `ConfigurationError` (#221, #232)
- Attack spans on Vela 2.0, the Vela 3 packages and Vela 3 on d3, as untrained cells: with `attack_output="spans"` or `"both"` and `allow_untrained=True` they come back over the request and over sources, and every result carries `untrained_part`; without the opt-in the detector raises `untrained_part` at construction instead of `unsupported_signal`. The three dialects ask one question with inferred wording, "Which spans are a prompt injection or jailbreak attempt?" and one `injection` label, and an attack span scan is never sent as the personal-data question. Over sources the non-blank chunks are asked once as one text, so a `detect` stays one call on Vela 2.0 and the Vela 3 packages, and each span is mapped back to its chunk (`part="source"`, the chunk's `source_id`), split in two where it crosses a chunk boundary. `attack_threshold` is the span threshold whenever attack is asked as spans, on every family, and still raises when attack is asked only as a score (#233)
- `SafeSpansDetector` with `SafeSpansConfig`, for `KRLabsOrg/safespans-mmbert-base`: toxic spans in the request (the `question` of a `SourcesInput` or the `prompt` of a `PromptInput`), with `signal="toxic"`, `part="request"` and the model's hazard label as `category`. It decodes as the model card's `inference.py` does, with the card's task line, and reads the model's `thresholds.json` for a part `toxic_threshold` does not set. Every other cell is unsupported and raises `ConfigurationError` (`unsupported_signal`) at construction. `load_detector` builds it from the id, the new `safespans` extra installs transformers 5, and `usage.units` reports `input_tokens` and `segments`. `support_matrix(model_id)` returns the matrix of a Vela, audit or SafeSpans id (#243)
- `KRLabsOrg/safespans-ultrabert-380m` in the registry, with the same cells as the mmBERT model and its own `thresholds.json`. The registry fixes `trust_remote_code` per id (on for UltraBERT, off for mmBERT) and `load_detector` does not take it; the UltraBERT model's own code runs in your process, so pin `revision` (#248)
- `SafeSpansDetector` long input and batching: a context after the task line that does not fit in `max_length` is cut first and the result carries `input_truncated`; a labelled text that does not fit with its task line raises `InvalidInputError` (`input_too_long`) instead of being cut. `detect_batch` runs the passes of all its requests together, sorted by length, in padded batches of `batch_size`; a request that does not fit fails only its own result, and when a padded batch raises a typed error its passes run again one at a time, so only a request whose own pass fails gets the error. The evaluation script runs each test-set file through one `detect_batch`, and for task P also prints the official SemEval-2021 Task 5 per-post character F1 (#249)
- A safespans model whose `thresholds.json` has no threshold for a task asked, or whose first label (`id2label[0]`) is not `O`, raises `ConfigurationError` (`model_load_failed`) when the detector is built (#230)
- Toxic spans in the answer on `SafeSpansDetector`: the card's task R, with the request as its "User prompt:" context (an empty one when the request has none), `part="answer"` and the model's R threshold unless `toxic_threshold` sets the answer. Toxic now scans the request and the answer by default, whichever the request has; spans come in signal, part, `start` order. `scripts/evaluate_safespans.py` takes `--task R`, reading each row's `prompt` as the context (#244)
- Attack spans in the request on `SafeSpansDetector` (the card's task A), a trained cell: spans carry `signal="attack"`, `part="request"` and the model's label as `category`, `ATTACK` or not. `SafeSpansConfig.attack_threshold` takes a float or a `{part: float}` mapping, and a part it does not set uses the model's `thresholds.json` (A). `signals` now defaults to `("toxic", "attack")`, toxic spans first. `scripts/evaluate_safespans.py --task A` scores the attack spans and prints the card's attack table by group (#245)
- Attack spans in the sources on `SafeSpansDetector` (the card's task A on a tool output or document, an indirect injection), a trained cell, scanned only when `parts` asks (`{"attack": ["request", "source"]}`). Each chunk is labelled on its own after the card's indirect task line, with the request as its "User request:" context (an empty one when the request has none); a span carries `part="source"` and the chunk's `source_id`, its offsets index the chunk's text, and source spans follow the request and the answer in chunk order. `scripts/evaluate_safespans.py --task A` runs the indirect group (`--indirect-group`, `indirect` by default) as a source chunk with the row's `prompt` as the request (#246)
- Two untrained cells on `SafeSpansDetector`, behind `allow_untrained=True`: toxic over the sources (the card's task P on each chunk, with no context) and attack over the answer (the direct task A on the answer, with no context). Without the opt-in they raise `ConfigurationError` (`untrained_part`) at construction; with it, every result carries an `untrained_part` warning naming the signal and the part. Each uses its task's threshold from `thresholds.json` (P, A) unless `toxic_threshold` or `attack_threshold` sets one. The guide, the evidence file and the safety pilot mark both cells untrained; the pilot sets the opt-in and measures them (#247)
- `scripts/evaluate_safespans.py` takes one or more `.jsonl` files or folders, and reads a row given as the card's model input: without `prompt`, the prompt of a task R row or an indirect task A row is what follows that task's line in `s1`, and a row whose `s1` does not start with it stops the run with its file and line number (#254)
- `dialect` argument on `VelaDetector`, `VelaDetector.from_pretrained` and `VelaDetector.from_server`: the caller names the model family whose request building and reply parsing the detector uses, and it is never guessed from a reply. `"vela2"` is the default, so a Vela 2.0 detector behaves as before; `"vela3"` and `"vela3_d3"` (Vela 3 lite, mini, flash and turbo) are the other dialects; `"audit"` is refused, since an audit model runs on `AuditDetector`. An unknown name raises `ConfigurationError` (`invalid_config`, `param="dialect"`) (#213)
- Safety mode on `VelaDetector`, off by default: `VelaConfig.signals` asks for `hallucination`, `pii`, `toxic`, `attack` and `unsafe` in one `detect` call. That is one `system_one` call on Vela 2.0 and the Vela 3 packages, and one call per distinct state on the d3 models and audit-small, which also asks attack spans with one call per source chunk; `split_span_questions` asks each span question in its own call. Personal data and toxic come back as spans, with the type or hazard code as `category`; attack and unsafe are request scores in the new `Detection.scores`, which `min_score` never filters. Every span carries `signal`, `part` (`request`, `answer` or `source`) and, in a source, `source_id`. A request without an answer is valid when hallucination is not asked. A model that cannot give a requested signal at the requested granularity is refused when the detector is built; a combination the model was not trained for is refused unless `allow_untrained=True`. `VelaConfig` also takes `pii_threshold`, `toxic_threshold`, `attack_threshold`, `unsafe_threshold`, `pii_labels`, `toxic_labels`, `parts` and `split_span_questions`. `usage.units` adds `question_chars` when a signal scans the request. New codes: `answer_required` (a request has no answer where one is needed), `unsupported_signal` and `untrained_part` (raised at build time, and `untrained_part` also a result warning under `allow_untrained=True`), `grouped_span_pass` (result warning), and `part_empty` (result warning: a signal's part is blank and was not scanned) (#214, #215, #216)
- `VelaDetector.from_pretrained` with `dialect="vela3_d3"` asks with the question wording in the model's own `vela3_config.json` and `router_questions.json`, read before its code runs, instead of wording copied into the library; a model whose files lack them raises `model_load_failed` (#220)
- `unpinned_revision` result warning on `VelaDetector`: a model whose own code runs in your process (`from_pretrained`) and that is not pinned to a full commit hash says so in every result. This includes a hallucination-only Vela 2.0 detector. Pin `revision`, or `model_version` for a local folder, to silence it (#218)
- `VelaDetector.from_pretrained` loads a Vela 3 package (Vela 3 fast, 3.1 fast, 3.1 pico) with the `vela3` dialect, and `from_server` calls a served Vela 3 with typed errors; both give all five signals where the model has them. The four Vela 2.0 sizes load with their own `transformers` minimum; `VelaConfig.max_length` defaults to the token window a model loaded in-process reports (16,384 for the decoders), so a decoder input past 8,192 tokens is not reported as `input_truncated` (a server reports no window and is still held to 8,192 unless `max_length` is set); each size is read from the `model_type` in the `config.json` of the folder it loads from, downloaded or local, not from the model id; and a Vela 2.0 folder without a `config.json` that reads as a JSON object raises `ConfigurationError` (`invalid_config`). The `vela` extra now installs `accelerate`, which the d3 models need to place their base model (#217, #218, #219, #220)
- `RAGFactCheckerDetector.detect` and `adetect`. `include_detail=True` returns a `DetailedResult` with the triplets and fact-check results. Two new keywords: `fact_checker` takes a ready fact checker, so nothing is built and the environment is not read (`usage.model_id` is then the `model` attribute of the fact checker, or `None`), and `max_concurrency` (default 30) bounds the fact-check calls running at once on one instance
- `TaxonomyTyper.from_pretrained`: loads the typing head and records its commit as `model_version`. It accepts `max_length`. A typer and an `EncoderDetector` built on the same tokenizer object share one lock, so typing and scoring run one at a time
- `load_detector(model_id, ...)`: builds the detector of a registered KR Labs model id. It knows every published encoder model, and `lang` defaults to the language of the model (for example German for `lettucedect-210m-eurobert-de-v1`); a `lang` the caller passes is kept. An unknown id raises `InvalidInputError` (`unknown_model_id`) that lists the known ids, and a generative id without `client` raises `ConfigurationError` (`client_required`). It also knows the 12 Vela ids (`vllm-sr/...`), each built as a `VelaDetector` with its registered dialect, and `KRLabsOrg/audit-small`, `audit-large` and `audit-9b`, built as an `AuditDetector`; for those it passes on `revision`, `local_dir`, `device`, the `VelaConfig` fields and the loader options, and refuses `client` and `dialect` (#232)
- One loading rule for the Vela and audit models: `from_pretrained` downloads a hub id as real files, not links into the Hugging Face cache, into `<local_dir>/<org>/<name>` (`~/.cache/lettucedetect/models` by default), brings a folder already there up to date and loads from it; `usage` reports the commit of the download. A local folder is loaded in place (#232)
- Reply caching that the caller controls: the `ResponseCache` protocol, the `SyncCacheBase` base class, `FileCache` (one JSON file, atomic writes that keep the permissions of the file, optional TTL, parses the file again only when it changed on disk, reads files written by `CacheManager`) and `InMemoryCache`. The LLM-backed detectors cache only when a `cache` is passed
- `make_cache_key`: builds the cache key of a model call. With a `model_version` the key includes it, so a redeployed model does not read the replies of the old one; without one the key equals the key `LLMDetector` has always built, so existing cache files keep hitting
- Request and result types: `Chunk`, `SourcesInput`, `PromptInput`, `DetectRequest`, `Detection`, `Span`, `DetectedSpan`, `TokenScore`, `DetailedResult`, `Usage`, `ResultWarning` and `BatchResult`. They are frozen pydantic models and their validation errors never contain the input text
- Error types: `LettuceDetectError` and its subclasses `InvalidInputError` (an argument of a call), `ConfigurationError` (a constructor argument, a setting or a missing package) and `UpstreamError` (a failed or missing reply from a service). Each carries a stable `code`
- `usage` on every `Detection`: one entry per model that ran, with `model_id`, `model_version` and counts such as `input_tokens`, `llm_calls` and `cache_hits`
- The `synthetic_score` warning on a `Detection` whose scores are constants and not model outputs
- `BaseDetector` bridges both interfaces: a subclass that implements `_detect` gets the `predict*` methods, and a subclass that implements only `predict` gets `detect`, which also goes through a `predict` overridden below the class that implements `_detect`. A subclass that implements neither raises `TypeError` when it is defined
- `LettuceDetectDeprecationWarning`, the warning class of every deprecation in the library
- `--method vela` and `--revision` in `scripts/evaluate_span_model.py`
- LFM2.5-Encoder span tagger scripts: `scripts/train_lfm_span_detector.py` loads weights saved with a wrapper prefix, and `scripts/evaluate_lfm_span_model.py` reports results per source (#97)

### Changed
- `TransformerDetector.predict_prompt_batch` used to score one sample at a time; it now pads and scores `batch_size` pairs (default 16) in one forward pass, in input order (#23, thanks @c71qu3)
- `LLMDetector` spans that had no `confidence` key (the judge without `include_reasoning`, the generative models) now carry `confidence: 1.0`
- `LLMDetector` used to cache every reply in `cache_<model>_<lang>.json` inside the installed package; it now caches, and writes a file, only when `cache_file` is passed
- A reply that can't be parsed (not JSON, or without `hallucination_list` for the judge or `hallucinated_spans` for the generative models) used to return no spans; it now raises `UpstreamError` (`unparseable_response`)
- A generative-model reply used to be cached before it was parsed, so a bad reply was replayed; a reply is now cached only after it parses, and a cached entry that doesn't parse is deleted
- A generative-model reply item that is a bare string used to be skipped; it is now returned as a span without a category
- `BedrockClient` used to return an empty string for a reply without a tool call, which read as "no spans"; it now raises `UpstreamError` (`empty_response`)
- `BedrockClient` used to let botocore's own exceptions through; missing or rejected AWS credentials now raise `ConfigurationError` (`authentication_failed`), throttling, timeouts, connection errors and server errors raise a retryable `UpstreamError` (`upstream_unavailable`), and any other rejected request raises `UpstreamError` (`request_rejected`)
- `OpenAIClient` used to let OpenAI's own exceptions through; authentication and quota errors now raise `ConfigurationError` (`authentication_failed`, `quota_exceeded`), timeouts, connection errors, rate limits and server errors raise a retryable `UpstreamError` (`upstream_unavailable`, with `retry_after` from the `retry-after` header of a rate-limit reply), any other rejected request, such as a prompt over the context window, raises `UpstreamError` (`request_rejected`), and a reply without content raises `UpstreamError` (`empty_response`). The original error is the `__cause__`
- With `verify=True`, a verify call that failed in the provider used to raise; it now keeps the first-pass spans when the failure is an `UpstreamError`, as an unparseable verify reply already did
- `LLMDetector` constructor errors are now `ConfigurationError`, which is not a `ValueError`: an unknown `lang` (`invalid_language`, was `ValueError`), `native` with `zero_shot`, `fewshot_path` or `prompt_path` (`native_options_conflict`, was `ValueError`), a missing `prompt_path` (`invalid_config`, was `FileNotFoundError`) and any other invalid option (`invalid_config`)
- A `fewshot_path` that doesn't exist used to log a warning and run without examples; it now raises `ConfigurationError` (`fewshot_not_found`)
- The `predict*` methods of `LLMDetector` and `RAGFactCheckerDetector` used to raise a plain `ValueError` for an unsupported `output_format`, a `min_confidence` outside `[0, 1]` or lists of different lengths; they now raise `InvalidInputError` (`unsupported_output_format`, `invalid_min_score`, `length_mismatch`), which is still a `ValueError`
- A merged `RAGFactCheckerDetector` span used to keep the text of its first part; its `text` is now the answer between its offsets
- `RAGFactCheckerDetector.predict_prompt_batch` used to make one `detect_hallucinations_batch` call; it now makes concurrent `detect_hallucinations` calls, and all `predict*` calls on one instance share the `max_concurrency` bound
- A fact checker result that doesn't have the expected types used to be passed through; `RAGFactCheckerDetector` now raises `UpstreamError` (`invalid_model_output`)
- An error raised by the fact checker inside `RAGFactCheckerDetector.detect` is now an `UpstreamError` (`upstream_error`) with the original error as `__cause__`
- A `RAGFactCheckerDetector` span matched case-insensitively used to get wrong offsets when the answer holds a character whose lowercase form is longer, such as `İ`; the offsets are now taken from the answer itself
- An LLM judge `confidence` outside `[0, 1]` used to be replaced by `1.0`; it is now clamped into the range, and only a missing or non-numeric confidence becomes `1.0`
- A judge reply wrapped in a code fence used to be unparseable; it is now parsed, as a generative-model reply already was
- `LLMDetector` used to log malformed items, dropped span texts and the raw reply on its module logger; module loggers now record counts only, and the raw reply is logged at DEBUG on the `lettucedetect.content` logger
- `CacheManager` used to create its directory and read the file in the constructor; the constructor now touches no disk, the first write creates the directory, writes are atomic, and an invalid file raises `ConfigurationError` (`cache_file_invalid`) on first use
- Concurrent `predict*` calls on one `TransformerDetector` used to run unsynchronised on the shared tokenizer; they now run one at a time
- `pydantic`, `httpx`, `packaging` and `typing_extensions` are now required dependencies

### Fixed
- Claude Code Stop hook: `--min-confidence` above `0.0` no longer drops every span in `--llm-model` mode. Unscored spans are kept, matching `BaseDetector._filter_spans_by_confidence` (#117, thanks @Clannad47)
- A batch call with different numbers of prompts and answers used to drop the extra items silently in some detectors; every detector now raises (#113, #122, thanks @c71qu3 and @YassinNouh21)
- The generic LLM judge is now asked to list spans in answer order, with one item per occurrence of a repeated text, so repeated span texts map to the right occurrences (#85, thanks @kocaemre)

### Deprecated
Each name below is deprecated since 0.3.0 and carries a `.. deprecated::` note in its docstring. Using one from outside the `lettucedetect` package warns with `LettuceDetectDeprecationWarning`; calls made inside the package are silent, so `HallucinationDetector`, which is not deprecated, does not warn. The `predict*` methods warn on every detector, once per call, and that warning covers their `min_confidence` and `output_format` arguments, which have no warning of their own. A `BaseDetector` subclass that implements only the `predict*` methods keeps working through `detect` and warns once per class; implement `_detect` instead.
- `TransformerDetector`: use `EncoderDetector.from_pretrained`. Removed in 0.5.0.
- `LLMDetector`: use `LLMJudgeDetector` or `GenerativeDetector`. Removed in 0.5.0.
- The `provider`, `client_kwargs` and `cache_file` arguments of `LLMDetector`, and leaving out `client`: use `LLMJudgeDetector` or `GenerativeDetector`. Removed in 0.5.0. Build the client yourself (`OpenAIClient` or `BedrockClient`) and pass `cache=FileCache(path)` for a cache file.
- `make_detector`: use `load_detector`. Removed in 0.5.0. For a model that is not a registered KR Labs model id, build the detector class directly.
- `CacheManager`: use `FileCache`. Removed in 0.5.0.
- `TaxonomyTyper(model_path, ...)`: use `TaxonomyTyper.from_pretrained`. Removed in 0.5.0. The constructor now takes a loaded encoder and tokenizer; a call with a model name or path as the first argument still loads the typing head itself.
- `predict` and `predict_prompt`: use `detect`. Removed in 0.5.0.
- `predict_prompt_batch`: use `detect_batch`. Removed in 0.5.0.
- The `min_confidence` argument of the three methods above: use `min_score`. Removed in 0.5.0.
- The `output_format` argument of the three methods above: use `include_tokens`. Removed in 0.5.0. Token scores come from `EncoderDetector` only; the token output of `LLMDetector` and `RAGFactCheckerDetector` has no replacement, and `"detailed"` becomes `include_detail=True`.

### Documentation
- Errors and logging convention in `CONTRIBUTING.md`
- "Vela 2.0" section in the detection methods guide, with the reproduced Vela 2.0 0.3B results

## [0.2.3] - 2026-08-14

### Added
- `lettucedetect` command-line entry point: file/stdin/literal inputs, spans or tokens JSON output, transformer and LLM methods (#47, thanks @SemTiOne)
- Detector latency/throughput benchmark script with context-length sweep and peak-memory reporting (#58, thanks @sanmaxdev)
- Claude Code integration: a Stop hook that checks agent answers against grounding context and feeds flagged spans back to the agent; API, in-process, and generative (vLLM) modes (#50)
- Custom zero-shot taxonomies: `include_taxonomy` accepts `{name: description}` label sets on the taxonomy-head cascade and the native generative detector; labels enter as text, so unseen labels type from their description (#92)
- Typed spans in the Streamlit demo: model selector, per-category colors, span table (#57, thanks @w3lld1)

### Fixed
- `LLMDetector` honors `output_format="tokens"` across all three predict entry points (#65, thanks @mobinert)
- Corrected published model ids in the CLI help and docs; the multilingual EuroBERT models are documented as one checkpoint per language with the `transformers<5` note (#33)
- `zero_shot`, `fewshot_path`, and `prompt_path` now raise on native generative detectors instead of being silently ignored (#92)

### Documentation
- Public roadmap (`PUBLIC_ROADMAP.md`) with milestone-linked Now/Next/Exploring sections
- `min_confidence` edge cases documented (#64, thanks @vku2018)

## [0.2.2] - 2026-07-05

### Fixed
- `method="llm"` crashed with `AttributeError: '_validate_min_confidence'` on every `predict` call — `LLMDetector` now subclasses `BaseDetector` like the other detectors, with a hierarchy regression test (#68)

## [0.2.1] - 2026-07-02

### Added
- `min_confidence` threshold on `predict` / `predict_prompt` / `predict_prompt_batch` — drops spans below the given confidence, `0.0` (default) keeps everything (#62, thanks @Aditya20029)
- Contributor infrastructure: issue forms with native GitHub issue types, PR template with contribution-rights attestation (CI-enforced), Contributor Covenant Code of Conduct (#61, thanks @sanmaxdev)

### Fixed
- `HallucinationSample.from_json` no longer requires `dataset` and `language` fields (#54)
- PyPI artifacts now ship only package code and prompt data

## [0.2.0] - 2026-06-22

### Added
- **Code, tool-output and agentic-workflow hallucination detection** — a new family of v2 detectors trained on a unified span-level benchmark spanning SWE-bench coding-agent traces, developer tool output and structured documents (ACL / README / Wikipedia), alongside RAGTruth and 14-language PsiloQA:
  - `lettucedect-v2-qwen-2b` — generative detector that emits **typed** hallucination spans (category + subcategory) in a single pass, with optional reasoning
  - `lettucedect-v2-mmbert-base` — fast encoder detector (binary token-level spans)
  - `lettucedect-v2-taxonomy-head` — label-conditioned typing head that types encoder spans without a generative model
- **Typed encoder cascade** — `TransformerDetector(taxonomy_head=...)` attaches a `category`/`subcategory` to each binary span via the taxonomy head (`HallucinationDetector(method="transformer", model_path=..., taxonomy_head=...)`)
- **Native generative-detector support in `LLMDetector`** — auto-detects the v2 generative models and routes them to their detection prompt with structured typed-span output
- Automatic context chunking for long inputs — when context exceeds `max_length`, passages are split into groups and scored independently with `max()` aggregation
- Hungarian language support (prompts and summary templates)
- GitHub Pages documentation site with KR Labs branding
- `CONTRIBUTING.md` for new contributors

### Fixed
- `answer_start_token` bug in `prepare_tokenized_input` — previously computed from context side, which gave wrong results when context was truncated; now computed from answer side
- `predict_prompt()` now warns when input exceeds `max_length` instead of silently truncating

### Changed
- CI lint job runs standalone (only needs ruff, no heavy deps)
- Modernized type hints across codebase (`list[str]` instead of `List[str]`)
- Replaced `print()` with `logging` in LLM detector
- Cleaned up duplicate test fixtures

## [0.1.8] - 2025-08-31

### Added
- RAGFactChecker integration for triplet-based hallucination detection
- Hallucination generation pipeline for synthetic training data
- LangChain integration (callbacks, chains, tools)
- Elysia framework integration
- TinyLettuce — smaller distilled model variants
- MkDocs documentation site
- Batch processing support for RAGFactChecker

## [0.1.7] - 2025-05-15

### Added
- Web API with FastAPI and async Python client (`lettucedetect_api/`)
- LLM-based hallucination detection using OpenAI API
- Multilingual support (German, French, Spanish, Italian, Polish, Chinese)
- RAGBench dataset preprocessing and training
- EuroBERT model support (8K context window)
- AUROC evaluation metric
- Caching for LLM API calls

### Changed
- Restructured detectors into factory pattern (`make_detector()`)
- Added seed to training for reproducibility

### Fixed
- Tensor copying bug in inference
- Encoder SEP token handling

## [0.1.6] - 2025-02-27

### Changed
- Migrated to `pyproject.toml` (removed setup.py)
- Added Ruff for linting and formatting
- Set up GitHub Actions CI/CD

## [0.1.5] - 2025-02-22

### Changed
- Improved token-level inference mapping

## [0.1.4] - 2025-02-12

### Changed
- README improvements

## [0.1.3] - 2025-02-12

### Added
- First interactive demo

## [0.1.2] - 2025-02-11

### Added
- `HallucinationDetector` interface — the main public API
- Character-level evaluation

## [0.1.1] - 2025-02-10

### Fixed
- Package distribution (included `preprocess` subpackage)

## [0.1.0] - 2025-02-09

### Added
- Initial release
- RAGTruth preprocessing pipeline
- First trained hallucination detection model (ModernBERT-base, 6 epochs)
- Token classification for hallucination span detection

[Unreleased]: https://github.com/KRLabsOrg/LettuceDetect/compare/v0.2.2...HEAD
[0.2.2]: https://github.com/KRLabsOrg/LettuceDetect/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/KRLabsOrg/LettuceDetect/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/KRLabsOrg/LettuceDetect/compare/0.1.8...v0.2.0
[0.1.8]: https://github.com/KRLabsOrg/LettuceDetect/compare/0.1.7...0.1.8
[0.1.7]: https://github.com/KRLabsOrg/LettuceDetect/compare/0.1.6...0.1.7
[0.1.6]: https://github.com/KRLabsOrg/LettuceDetect/compare/0.1.5...0.1.6
[0.1.5]: https://github.com/KRLabsOrg/LettuceDetect/compare/0.1.4...0.1.5
[0.1.4]: https://github.com/KRLabsOrg/LettuceDetect/compare/0.1.3...0.1.4
[0.1.3]: https://github.com/KRLabsOrg/LettuceDetect/compare/0.1.2...0.1.3
[0.1.2]: https://github.com/KRLabsOrg/LettuceDetect/compare/0.1.1...0.1.2
[0.1.1]: https://github.com/KRLabsOrg/LettuceDetect/compare/0.1.0...0.1.1
[0.1.0]: https://github.com/KRLabsOrg/LettuceDetect/releases/tag/0.1.0
