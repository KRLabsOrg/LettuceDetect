# LettuceDetect roadmap

LettuceDetect is maintained and evidence-driven. This roadmap separates near-term release work from research directions, and it intentionally has no delivery dates. Every item links to a GitHub issue where the discussion happens; milestones group them.

## Now: [0.3.0 — One typed detect interface for the detectors](https://github.com/KRLabsOrg/LettuceDetect/milestone/5)

Release 0.3.0 gives the detectors package one typed interface: `detect`, `adetect`, `detect_batch` and `adetect_batch` take a typed request and return a typed result with spans, scores, usage and warnings. The existing API keeps working through adapters that are deprecated in 0.3.0 and removed in 0.5.0. The [changelog](CHANGELOG.md) lists every deprecated name and every behavior that changes through the existing API.

The release also carries what was merged since 0.2.3: [real batched inference](https://github.com/KRLabsOrg/LettuceDetect/issues/23) for the encoder models, one length check for batch calls on every detector, and a [fix to the Claude Code Stop hook](https://github.com/KRLabsOrg/LettuceDetect/issues/117). The work is merged; [the release issue](https://github.com/KRLabsOrg/LettuceDetect/issues/100) tracks what is left.

## Next: [Lighter installs, consistent inference, API follow-ups](https://github.com/KRLabsOrg/LettuceDetect/milestone/1)

Making the detectors cheaper to install and more consistent to run:

- [Lighter installs](https://github.com/KRLabsOrg/LettuceDetect/issues/69): lazy top-level imports so the LLM detector never touches torch. How to slim the default install without breaking existing users is an open design question; input welcome on the issue.
- [Define evidence aggregation for chunked inference](https://github.com/KRLabsOrg/LettuceDetect/issues/74): benchmark whether evidence in any chunk or every chunk is required before changing the current conservative behavior.
- [Dataset-level hallucination-rate evaluation and reporting](https://github.com/KRLabsOrg/LettuceDetect/issues/56)

Follow-ups of the typed interface:

- [Facade migration](https://github.com/KRLabsOrg/LettuceDetect/issues/206): move the `HallucinationDetector` facade, the CLI, the integrations, the evaluator and `lettucedetect_api/` off the deprecated names, then remove the rule that keeps calls from inside the package silent.
- The HTTP contract: a typed detect route in `lettucedetect_api/` and deprecation of the old routes, part of [the stable HTTP contract](https://github.com/KRLabsOrg/LettuceDetect/issues/75).
- [Shared types](https://github.com/KRLabsOrg/LettuceDetect/issues/207): where `Chunk`, `Span`, `Usage` and the error classes live, and whether source ids must be unique. In 0.3.0 they are defined in `lettucedetect.detectors`, and source ids are not checked.
- [The LLM-call layer](https://github.com/KRLabsOrg/LettuceDetect/issues/208) that replaces `LLMClient`, so that `usage` can report provider model names and token counts.
- [Native async LLM calls](https://github.com/KRLabsOrg/LettuceDetect/issues/209), the first follow-up after the LLM-call layer decision. The change adds to the signatures and results and removes nothing. The thread path stays as the default, because Bedrock, the fact checker and the encoder have no native async path. The caller owns the async client, as it owns the sync one. Two behaviors change and go in that release's changelog: cancelling `adetect` really cancels the call, and the OpenAI path stops using worker threads.
- [Documentation site](https://github.com/KRLabsOrg/LettuceDetect/issues/210): a migration page and pages for the new API. Re-exporting the new names from the `lettucedetect` root is also open.

## Next: [Validation — Typed-span workflows](https://github.com/KRLabsOrg/LettuceDetect/milestone/3)

The detectors already emit typed spans (category and subcategory per detected span). This milestone tests whether that localization improves real debugging, evaluation, monitoring, and agent workflows.

- [A stable HTTP contract for typed spans and detector selection](https://github.com/KRLabsOrg/LettuceDetect/issues/75)

Shipped: typed spans in the Streamlit demo ([#57](https://github.com/KRLabsOrg/LettuceDetect/issues/57)) and the Claude Code Stop hook ([#50](https://github.com/KRLabsOrg/LettuceDetect/issues/50)).

## Exploring: [transferable span detection](https://github.com/KRLabsOrg/LettuceDetect/milestone/2)

A collaborator playground. These issues are experiments and design discussions, not committed release features or stable APIs. Reproducible comparisons, failure analyses, and short design notes are valuable contributions even when the result is negative.

- [Span-based safety classification](https://github.com/KRLabsOrg/LettuceDetect/issues/43) and [span-level supervision from Aegis 2.0](https://github.com/KRLabsOrg/LettuceDetect/issues/44): extending span detection from hallucination to safety dimensions.
- [Span-level prompt-injection and jailbreak detection](https://github.com/KRLabsOrg/LettuceDetect/issues/55)
- [Safety spans with Vela 2.0](https://github.com/KRLabsOrg/LettuceDetect/issues/119) as the zero-shot baseline for the safety work, on top of [a decision-model detector backend](https://github.com/KRLabsOrg/LettuceDetect/issues/118) that returns hallucination and safety results in one call.
- [Zero-shot token classification via label conditioning](https://github.com/KRLabsOrg/LettuceDetect/issues/70): GLiNER-style label conditioning, but token-level, so unseen span taxonomies work without retraining.

## Exploring: [efficient span detection](https://github.com/KRLabsOrg/LettuceDetect/milestone/4)

Experiments on lower-cost and long-context paths. As above, these are not release commitments.

- [Long-context bidirectional encoders](https://github.com/KRLabsOrg/LettuceDetect/issues/42)
- [A rule-based detection tier](https://github.com/KRLabsOrg/LettuceDetect/issues/15): low-compute lexical checks for unsupported numbers, dates, durations, and entities, with inspectable rule outputs and optional candidate synthesis through [RuleChef](https://github.com/KRLabsOrg/rulechef). Synthesized rules remain hypotheses until they are frozen and evaluated against held-out gold labels.

## How this roadmap changes

- Items move from Exploring to Now only with evidence: a working prototype, a benchmark result, or a design note that survived discussion.
- Simpler baselines and negative results can narrow or stop a direction.
- Anything user-facing lands with documentation and an entry in the changelog.
- Accepted, scoped work belongs in issues. Open product and research questions belong in [Discussions](https://github.com/KRLabsOrg/LettuceDetect/discussions).
- The roadmap is updated when evidence or milestones change, not on a schedule.
