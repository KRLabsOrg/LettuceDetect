# Evidence for the safespans support matrix

For maintainers. The [support matrix](../guide/detection-methods.md#safespans) in the guide says, for the safespans models, whether a signal on a part is *trained*, *untrained* or *unsupported*: what the library does. This file says what each trained cell rests on, so that a cell can be checked, and changed, against something written. It is separate from the [Vela evidence](vela-support-evidence.md): these are not Vela models.

The cells are enforced by `SafeSpansMatrix` in `lettucedetect/detectors/safespans.py`. When a cell changes there, change it in the guide and here, and update its note. `tests/test_safespans_support_matrix_docs_pytest.py` fails when the code, the guide and this file disagree on a cell, when a trained cell here has no grade or note, or when a note is unused.

## Grades

The grades are those of the [Vela evidence file](vela-support-evidence.md#grades). Each trained cell has a grade and a numbered note under its table; the other cells show `—`. A cell that is unsupported here is one the model has no output for.

The two untrained cells are ones the model accepts but no file trains or evaluates: no task of the card labels a tool output or document for toxic spans, or an assistant response for attack spans. The detector asks them with a task of the same signal on another part, toxic over a source chunk as task P (the chunk as the "user prompt") and attack over the answer as the direct task A (the answer as the "user message"), each with its task's threshold, and only with `allow_untrained=True`.

## The table

The files named are those of the model's folder on the hub. Both models' cards have the same task table and the same task lines in `inference.py`, so their cells and notes are the same.

**`safespans`**: KRLabsOrg/safespans-mmbert-base, KRLabsOrg/safespans-ultrabert-380m.

| Signal | Part | Granularity | Cell | Evidence |
|---|---|---|---|---|
| hallucination | request | span | unsupported | — |
| hallucination | answer | span | unsupported | — |
| hallucination | source | span | unsupported | — |
| pii | request | span | unsupported | — |
| pii | answer | span | unsupported | — |
| pii | source | span | unsupported | — |
| toxic | request | span | trained | card only (1) |
| toxic | answer | span | trained | card only (2) |
| toxic | source | span | untrained | — |
| attack | request | span | trained | card only (3) |
| attack | answer | span | untrained | — |
| attack | source | span | trained | card only (4) |
| unsafe | request | request score | unsupported | — |
| unsafe | answer | request score | unsupported | — |
| unsafe | source | request score | unsupported | — |

1. The card's task table in `README.md`: task **P**, "spans of a user prompt that violate the safety policy", with "the prompt" as the labelled text, and its task line in `inference.py` (`TASKS["P"]`). Each model's `thresholds.json` holds a threshold for `P` but no file names a part: the request is the card's "user prompt".
2. The card's task table in `README.md`: task **R**, "spans of an assistant response that violate the safety policy", with "the response (the user prompt is given as context)" as the labelled text, and its task line in `inference.py` (`TASKS["R"]`), which ends in "User prompt: " for the context. Each model's `thresholds.json` holds a threshold for `R` but no file names a part: the answer is the card's "assistant response", and the request is its "user prompt". The card gives no example without a prompt; the detector then sends the task line with an empty user prompt.
3. The card's task table in `README.md`: task **A**, "injected or jailbreak instructions", with "the user message" as the labelled text of the direct form, and its task line in `inference.py` (`TASKS["A"]`). Each model's `thresholds.json` holds a threshold for `A`. The card's attack-span table reports task A by group (held-out families, indirect injection, in-distribution) without naming which use the direct form; no file names a part, so the request is the card's "user message".
4. The card's task table in `README.md`: task **A**, with "a tool output / document for indirect injection" as the labelled text, its "A (indirect)" input format, whose context is the task line followed by "User request: <the user request>", and the task line in `inference.py` (`TASKS["A_indirect"]`, which reads the threshold of `A`). The card's attack-span table reports an indirect-injection group, and its use case "Indirect injection in agents" sends "a tool output or a retrieved document and the user's request". The source chunk is the card's tool output or document and the request its user request. The card gives no indirect example; the detector's check is the card's A text as a tool output, matching what `inference.py` returns for it.
