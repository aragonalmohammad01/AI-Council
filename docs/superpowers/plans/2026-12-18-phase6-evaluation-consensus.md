# Phase 6 Implementation Plan

## Task 1: Version-scoped research fixes

Files: `backend/research_quality.py`, `backend/research_retrieval.py`, `tests/test_research_phase6.py`.

- Add failing tests for a version-neutral document title whose relevant section explicitly names the requested version, and for partial support that must not become direct support.
- Run those tests and confirm failure.
- Implement section-level metadata inspection and explicit `RELEVANT`/`PARTIALLY_RELEVANT`/mismatch outcomes without changing source text.
- Run focused tests, then the research regression suite.

## Task 2: Safe replay recovery

Files: `backend/debate_validation.py`, `tests/test_debate_phase6_recovery.py`.

- Add offline tests using synthetic malformed Claude/Gemini records, asserting valid fields survive, invalid fields are omitted with diagnostics, and no content is fabricated.
- Run tests red.
- Extend recovery only for independently valid fields and preserve raw content/status.
- Run focused replay tests and existing private replay tests.

## Task 3: Argument evaluation

Files: create `backend/argument_evaluation.py`, `tests/test_argument_evaluation.py`.

- Define immutable assessment models and deterministic checks for correctness evidence, logic flags, relevance, completeness, assumptions, contradictions, uncertainty, and correction behavior.
- Add tests proving deterministic evidence outranks agreement count and model-based judgments are labeled separately.
- Implement minimal pure functions with no provider calls.

## Task 4: Consensus engine

Files: create `backend/consensus.py`, `tests/test_consensus.py`.

- Add tests for majority-wrong/minority-supported, contradictory sources, unresolved questions, and no-verdict cases.
- Implement evidence-weighted aggregation with explicit minority and uncertainty output; never rank by provider identity.
- Integrate the resulting brief into existing synthesis context without changing archive schemas.

## Task 5: Dynamic discussion and statistics

Files: `backend/debate_convergence.py`, create `backend/model_statistics.py`, `tests/test_phase6_statistics.py`.

- Add tests for targeted questions, repetition detection, changed conclusions, early stop, and preservation of open objections.
- Add per-agent counters for usable replies, schema errors, timeouts, truncations, evidence contributions, corrections, tokens, cost, and latency.
- Keep `MAX_ROUNDS = 20` and existing stop reasons.

## Task 6: Evaluation framework

Files: create `backend/evaluation_framework.py`, `tests/test_evaluation_framework.py`, `tests/fixtures/phase6_benchmarks.json`.

- Define benchmark cases for programming, mathematics, architecture, ML, science, economics, and complex problem solving, including deterministic and qualitative rubrics.
- Add fair metric aggregation and budget metadata tests.
- Provide offline replay adapters only; no live calls.

## Task 7: Documentation and verification

Files: `README.md` and phase 6 documentation.

- Document architecture, offline evaluation, metric interpretation, and proposed new live-test question.
- Run all tests and secret checks.
- Report changed files, offline results, limitations, and estimated cost; request approval before any paid run.
