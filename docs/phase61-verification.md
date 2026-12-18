# Phase 6.1 integration verification

No paid requests, commits or pushes were made.

The original live runner selected Standard (three rounds) without applying the requested two-round override. The coordinator respected the supplied settings, rather than the user's unrepresented limit. The runner already explicitly replaces that setting; the CLI now also accepts explicit rounds, output tokens and budget alongside a named profile. Precedence is absolute validated bounds, then explicit values, then profile defaults. Standard remains three rounds; the absolute ceiling remains twenty.

The coordinator prints effective rounds, debate and synthesis call caps, output and total token limits, total and research budgets, search limit and synthesis context allocation before catalog access. Monetary synthesis reservation still requires catalog prices and happens before generation.

Execution order is debate, memory/evidence review, argument assessment, consensus, bounded synthesis context, synthesis dispatch. The brief now includes strong argument IDs and evidence assessments in addition to shared conclusions, conflicts, unsupported/minority items and unresolved issues. Result fields `consensus_transmitted` and `consensus_delivery_note` distinguish dispatch from context omission. A context fallback explicitly reports omission. Sending a brief proves transmission, not that a model followed it.

Verification: 370 passed, zero failed, zero skipped (365 existing plus five regressions). Tests inspect actual mocked HTTP request bodies, enforce six debate calls and one synthesis call, exercise explicit profile overrides, zero budget, insufficient synthesis context, and replay the phase 6 archive while verifying its hash is unchanged. Existing minority/majority, contradiction, budget, timeout and reservation tests remain passing.

Changed files: backend/debate.py, backend/debate_cli.py, tests/test_phase61.py, this document. Earlier uncommitted phase 6 work is preserved.

Limitations: consensus remains a simple heuristic. Model evidence reviews are not independent factual verification; inherited assessment provenance and correctness scoring overstate this distinction. Distinct supported claims are not necessarily contradictions, and unsupported claims are not necessarily minority positions. The brief explicitly labels its evidence basis, but these underlying semantic shortcomings remain. List/text shortening is disclosed generically, not per omitted argument. Model statistics remain operational observations, not proof of answer quality. These issues limit what a live run could demonstrate.

Proposed final bounded integration run: two rounds, six debate requests and one synthesis, 1500 output tokens, at most two searches, total ceiling USD 0.25. Planning reference only: the prior eight-request run reported USD 0.14091925 plus USD 0.008 held for searches; comparable volume suggests roughly USD 0.15, not a quote or reservation. Recompute from current catalog and actual prompts before any newly approved live run. No paid approval is assumed.
