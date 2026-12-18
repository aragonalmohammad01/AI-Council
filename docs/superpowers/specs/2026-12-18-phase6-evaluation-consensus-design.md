# Phase 6: Intelligent Evaluation and Consensus Engine

## Intent

Add an evidence-aware evaluation and consensus layer to AI Council while preserving existing session logs, public APIs, budget controls, and replay behavior. No live providers are invoked in phase 6 implementation or tests.

## Goals

- Correct phase 5.3 version and passage-scope decisions without hard-coding CPython.
- Recover only structurally valid parts of malformed model replies and preserve the raw record.
- Evaluate arguments with separate deterministic and model-derived signals.
- Produce evidence-weighted consensus, minority arguments, contradictions, and unresolved questions.
- Provide adaptive final-answer metadata and a reproducible offline evaluation framework.
- Track per-model operational statistics without permanent rankings.

## Non-goals

- No paid OpenRouter or Exa calls.
- No model replacement, automatic budget increases, persistent storage, UI, or phase 7 work.
- No mutation of historical session archives.

## Approaches

1. A central debate rewrite was rejected because it would increase replay and budget regressions.
2. An isolated offline-only layer was rejected because it would not expose evaluation and consensus to the existing debate flow.
3. The selected approach is a compatible modular layer: research fixes remain in research modules; argument evaluation, consensus, statistics, and benchmark definitions are separate modules consumed by the orchestrator and synthesis code.

## Design

- `argument_evaluation.py` emits immutable per-argument assessments. Deterministic checks (citation/reference validity, explicit contradiction, completeness fields, and evidence relation) are marked `DETERMINISTIC`; optional model judgments are marked `MODEL_BASED` and never override deterministic failures.
- `consensus.py` aggregates assessments by evidence support, contradiction, uncertainty, and source quality. Agreement count is only a tie-breaker after evidence quality; a well-supported minority remains visible.
- `evaluation_framework.py` contains domain-tagged benchmark cases, a run record, and metric aggregation for correctness, reasoning, source support, completeness, cost, and latency. It records observations rather than permanent rankings.
- Existing `debate_validation.py` recovery is extended conservatively: retain valid scalar/list fields, drop only invalid items with indexed diagnostics, and never infer missing facts or IDs.
- Existing research quality/retrieval functions gain section-level version scope and direct/partial support signals while keeping the original source text immutable.
- Existing synthesis receives a structured evaluation brief and renders unresolved disagreements and uncertainty explicitly; local fallback remains available.

## Constraints and invariants

- Maximum rounds remains 20.
- Existing safety, budget, timeout, and prompt-injection protections remain active.
- Historical JSON and Markdown reports are read-only inputs for replay tests.
- All new behavior is covered by mock/offline tests before full-suite verification.
