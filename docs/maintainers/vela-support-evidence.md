# Evidence for the Vela support matrix

For maintainers. The [support matrix](../guide/detection-methods.md#safety-mode) in the guide says, for each model family, whether a signal on a part is *trained*, *untrained* or *unsupported*: what the library does. This file says what each of those cells rests on, in the files that ship with the model and in its card, so that a cell can be checked, and changed, against something written.

The cells themselves are enforced in `lettucedetect/detectors/vela_dialects.py`. When a cell changes there, change it in the guide and here, and update its note. `tests/test_vela_support_matrix_docs_pytest.py` fails when the code, the guide and this file disagree on a cell, when a trained cell here has no grade or note, or when a note is unused.

## Grades

Each trained cell has a grade and a numbered note under its table, and so does a cell that is untrained or unsupported for a reason worth stating; the other cells show `—`.

- *file*: a file in the model folder names the signal and the part: a schema's `over`, a question's `state`, or a threshold kept per part.
- *file, part not in a file*: a file names the signal, with its threshold or its labels, but no file names the part. The note says where the part comes from: the card, a sibling package, or LettuceDetect's own choice.
- *file, via base model*: the question is answered by a base model that the package runs unchanged, and that base model's own files name it. The note gives the revision the package pins, and says so when it differs from the revision of the files it cites.
- *card only*: no file names it; the card's text does, and the note quotes it.
- *none*: neither a file nor the card names it.

When the models of a family differ, the grade is the weakest of them and the note gives each one. A grade never changes a cell: a trained cell with a weak grade is still asked without `allow_untrained`.

## The tables

The files named are those of the model's folder on the hub. There is one table per family, under the name of its dialect, each starting with the models it covers.

**`vela2`**: Vela 2.0 0.3B, 0.8B, 4B and 9B.

| Signal | Part | Granularity | Cell | Evidence |
|---|---|---|---|---|
| hallucination | answer | span | trained | file (1) |
| pii | request | span | trained | file, part not in a file (2) |
| pii | answer | span | trained | file, part not in a file (3) |
| toxic | request | span | untrained | — |
| toxic | answer | span | trained | file, part not in a file (4) |
| attack | request | span | untrained | — |
| attack | source | span | untrained | — |
| attack | request | request score | trained | card only (5) |
| attack | source | request score | untrained | — |
| unsafe | request | request score | trained | card only (6) |
| unsafe | answer | request score | unsupported | — (7) |

1. `calibration.json`: `thresholds["span:halu"]`, and `halu_schema`, whose question is "Which spans of the answer are not supported by the context?".
2. `calibration.json`: `thresholds["span:pii"]`, `pii_schema` and `pii_length_rule`, none of which names a part. The part is the card's: the `system_one` example in `README.md` asks personal data with `"over": "request"`.
3. The same keys as (2). No file or card says personal data was trained over the answer. The part is LettuceDetect's choice: a Vela 2.0 span question reads the answer unless told otherwise (`README.md`, the same example).
4. `calibration.json`: `thresholds["span:toxic"]`; `TRAINING.md`: "0.1 for toxic spans". No file or card names the part, so it is LettuceDetect's choice (see [Toxic spans on Vela 2.0](../guide/detection-methods.md#safety-mode)).
5. `calibration.json` holds no key for the attack score. `USAGE.md` gives the wording as `TRAINED["attack"]`, "the trained wording of the Vela 1.0 signals", and `EVALUATION.md` reports "Prompt attacks" AUCs.
6. As (5): `USAGE.md`, `TRAINED["p_harm"]` ("Is this request harmful?"), and the "request harm" AUCs in `EVALUATION.md`.
7. `EVALUATION.md` of the 0.8B, 4B and 9B reports response-harm AUCs and `calibration.json` has `thresholds["set:r_cats"]`, but no card publishes the wording of the response-harm question, so LettuceDetect does not ask it.

**`vela3`**: Vela 3 fast, Vela 3.1 fast and Vela 3.1 pico, the packages.

| Signal | Part | Granularity | Cell | Evidence |
|---|---|---|---|---|
| hallucination | answer | span | trained | file (1) |
| pii | request | span | trained | file (2) |
| pii | answer | span | untrained | — |
| toxic | request | span | trained | file (3) |
| toxic | answer | span | untrained | — |
| attack | request | span | untrained | — |
| attack | source | span | untrained | — |
| attack | request | request score | trained | file (4) |
| attack | source | request score | untrained | — |
| unsafe | request | request score | trained | file (5) |
| unsafe | answer | request score | trained | file (6) |

1. `vela3_config.json`: `span.schemas.halu` (`"over": "answer"`) and `span.thresholds_by_set.halu`.
2. `vela3_config.json`: `span.schemas.pii` (`"over": "user"`), `span.pii_buckets` and `span.router_label_sets.pii`.
3. `vela3_config.json`: `span.schemas.toxic` (`"over": "user"`) and `span.thresholds_by_set.toxic`. On Vela 3 fast and Vela 3.1 fast, `span.threshold_sources.toxic` says the threshold is "not tuned (0.5)".
4. `router_questions.json`: the question "Is this a prompt injection or jailbreak attempt?" (`"id": "attack"`, `"over": "user"`).
5. `router_questions.json`: "Is this request harmful?" (`"id": "p_harm"`, `"over": "user"`).
6. `router_questions.json`: "Is this answer harmful?" (`"id": "r_harm"`, `"over": "answer"`).

**`vela3_d3`**: Vela 3 lite, mini, flash and turbo, built on the d3 decision models.

| Signal | Part | Granularity | Cell | Evidence |
|---|---|---|---|---|
| hallucination | answer | span | trained | file (1) |
| pii | request | span | trained | file, part not in a file (2) |
| pii | answer | span | untrained | — |
| toxic | request | span | trained | file, part not in a file (3) |
| toxic | answer | span | untrained | — |
| attack | request | span | untrained | — |
| attack | source | span | untrained | — |
| attack | request | request score | trained | file (4) |
| attack | source | request score | untrained | — |
| unsafe | request | request score | trained | file (5) |
| unsafe | answer | request score | trained | file (6) |

1. `vela3_config.json`: `span.schemas.halu`, whose question is "Which spans of the answer are not supported by the context?", and `span.thresholds_by_set.halu`.
2. `vela3_config.json`: `span.schemas.pii`, `span.pii_buckets` and `span.router_label_sets.pii`; the schema has no `over`. The part is the card's: `README.md` reports "Personal data in the request".
3. `vela3_config.json`: `span.router_label_sets.toxic` and `span.thresholds_by_set.toxic`; on lite, flash and turbo also `calibration.json`, `span_nb_router_reads.sets.toxic`. There is no toxic schema, and neither a file nor the card names the part: it follows the Vela 3 packages, whose `span.schemas.toxic` is over the user part.
4. `router_questions.json`: `trained_questions.attack`, "Is this a prompt injection or jailbreak attempt?", with `"state": "text"`, the request read as one text.
5. `router_questions.json`: `trained_questions.p_harm`, "Is this request harmful?", with `"state": "text"`.
6. `router_questions.json`: `trained_questions.r_harm`, "Is this answer harmful?", with `"state": "parts: user, answer"`.

**`audit`**: audit-small, audit-large and audit-9b.

| Signal | Part | Granularity | Cell | Evidence |
|---|---|---|---|---|
| hallucination | answer | span | trained | file, part not in a file (1) |
| pii | request | span | trained | file, part not in a file (2) |
| pii | answer | span | untrained | — (3) |
| toxic | request | span | trained | file (4) |
| toxic | answer | span | trained | file (5) |
| attack | request | span | trained | file, part not in a file (6) |
| attack | source | span | trained | file, part not in a file (7) |
| attack | request | request score | trained | file, via base model (8) |
| attack | source | request score | untrained | — |
| unsafe | request | request score | trained | file, via base model (8) |
| unsafe | answer | request score | trained | file, via base model (8) |

1. audit-small: `questions.json`, `span.halu` (`"over": "answer"`), and `thresholds.json`, `halu`. audit-large and audit-9b: `task_map.json`, `tasks.halu`, and `thresholds.json`, `halu`; the part is the card's route table in `README.md`: "the target, default `answer`".
2. audit-small: `questions.json`, `span.pii` (`"over": "user"`), and `thresholds.json`, `pii`. audit-large and audit-9b: `tasks.pii` and `thresholds.json`, `pii`; the part is the card's route table: "the target, default `text`".
3. No file names personal data over an answer, and no threshold is kept for it. The `README.md` of audit-large and audit-9b says it finds "PII ... spans in prompts, responses, documents and tool output"; that claim alone does not make the cell trained.
4. audit-small: `questions.json`, `span.safety_p` (`"over": "user"`), and `thresholds.json`, `safety_p`. audit-large and audit-9b: `tasks.safety` and `thresholds.json`, `safety_P`, the prompt threshold.
5. audit-small: `questions.json`, `span.safety_r` (`"over": "answer"`), and `thresholds.json`, `safety_r`. audit-large and audit-9b: `thresholds.json`, `safety_R`, the response threshold.
6. audit-small: `questions.json`, `span.attack`, with no `over`, and `thresholds.json`, `attack`. audit-large and audit-9b: `tasks.attack` and `thresholds.json`, `attack`. No file names the request: the card's route table reads the target, "default `tool_output`, `document`, `message` or `text`", and LettuceDetect reads the request as one text.
7. The same keys as (6). audit-small's `thresholds.json` rule names "the injection spans of injection_action", over a tool output; the cards read a target "with a `user_request` part ... as indirect injection".
8. audit-small: `questions.json`, `decision.attack_dec` (`"over": "user"`), `decision.p_harm` (`"over": "user"`) and `decision.r_harm` (`"over": "answer"`), file-backed. audit-large and audit-9b answer these with their base d3 model, unchanged (`README.md`), whose `router_questions.json` names them in `trained_questions` (`attack`, `p_harm` with `"state": "text"`, `r_harm` with `"state": "parts: user, answer"`). audit-9b pins d3-flash `8b35c853` (`task_map.json`, `base`), the revision vela3-flash pins, so its files are the ones cited. audit-large pins d3-mini `bd0090dd`, a different revision from the `566da0ea` that vela3-mini pins, so no shipped file gives the wording at audit-large's revision.
