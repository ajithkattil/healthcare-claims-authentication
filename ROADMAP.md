# Production Readiness and Scaling Plan

This is the canonical, code-verified plan for evolving the Healthcare Claims
Authentication project into a payer-side claims-review service. It consolidates and
corrects the proposals in `README.md`, `Claims_Authentication_E2E_Architecture (5).md`,
`production_additions_explainer.md`, and `agentic_patterns_review.md`.

**Current status:** this repository is a local, mock-first demonstration. It is not a
production claims system and must not process real claims or protected health
information (PHI). The roadmap is not approval to build every item: intended use,
payer policies, data access, regulatory scope, deployment environment, and review
authority must be agreed before implementation. Items are grouped by delivery gate;
the ordering reflects dependencies, not a promised schedule.

**Approved decision boundary:** the user selected a cloud-agnostic service direction
and qualified-human-review-only decisions. The system may provide triage recommendations,
but must never automatically approve or deny a claim. Model confidence and retrieval
similarity are not adjudication authority.

## Code-verified current state

| Area | Implemented today | Material gap / risk |
|---|---|---|
| User interface and intake | Gradio UI with preset and manually entered synthetic claims | No API, payer feed, EDI/FHIR ingestion, identity verification, or user authentication |
| Eligibility and coverage | `PAT-` prefix and claim-amount mock checks | Not connected to authoritative member, provider, benefit, or policy systems |
| Claim analysis | Deterministic sample flags, two specialist functions, deterministic Python synthesis, recommendations | Rules and thresholds are illustrative; all model-reviewed claims pause for human decision |
| Retrieval | Tiny in-memory sample FWA and guideline corpora; mock mode uses local BM25 plus deterministic hash embeddings | Not a governed or versioned corpus. Live FWA retrieval is dense-only. Guideline embeddings remain mock-generated 64-dimensional vectors while live Cohere embeddings are 1024-dimensional, so live guideline similarity is invalid |
| Model calls | Optional Anthropic calls in specialists and evaluator; model tier chosen by deterministic Python policy | `USE_LIVE_APIS` is hardcoded false. Model/provider, malformed-output, timeout, retry, and rate-limit behavior are not production hardened |
| Human review | LangGraph interrupt and demo buttons to inject a decision; identity/coverage uncertainty also pauses for review | No authenticated reviewer queue, case-management workflow, reviewer authorization, case notes, or appeal process |
| Safety and privacy | Basic narrative length, injection-pattern, and dashed-SSN checks; main graph does not send external notifications | No auth/RBAC, PHI tokenization, comprehensive detection, encryption, tenant isolation, retention controls, threat model, or compliant audit store. The graph checkpoint persists the claim narrative in local SQLite; the embedding cache stores a narrative hash and vector. Earlier standalone examples contain optional patient-ID notification payloads |
| Reliability and scaling | Per-thread SQLite checkpoint; one bounded retrieval retry; local SQLite embedding cache | One synchronous Gradio process, no queue, shared transactional state, idempotency, cross-claim dependency breaker, horizontal scaling, DR, or tested capacity |
| Evaluation and delivery | 42 deterministic tests in `evals/` | Tests use mock behavior; no live-provider contract tests, CI workflow, bias/impact acceptance criteria, production telemetry, or continuous evaluation |
| Release and operations | Local Python run and optional hosted Gradio demonstration instructions | No container, deployment manifests, infrastructure-as-code, secrets manager, SLOs, on-call runbooks, incident response, or rollback controls |

**Decision-safety fix now implemented in the demo graph:** specialist results are checked
for a valid object, an allowed finding, a non-empty rationale, and finite confidence in
the 0–1 range before synthesis. Invalid responses produce an explicit review escalation,
and all model-reviewed claims pause for a human decision. This does not make live model
processing production-safe: vendor behavior, schema validation, timeouts, privacy,
authorization, and payer policy still require the controls below.

Other verified behavior that must not be presented as production functionality:

- `supervisor_synthesize_findings` and `supervisor_synthesize_retry` are deterministic
  Python functions. The retry does not incorporate evaluator feedback or call a model to
  regenerate.
- The evaluator's mock check only validates cited IDs with a regular expression.
- The model's self-reported confidence and the illustrative similarity thresholds have
  not been calibrated against expert-labeled claims.
- Mock identity/coverage checks and claim thresholds are illustrative, not authoritative
  eligibility or payer policy. Invalid narrative input is marked not processed; it is
  not a claim denial.
- The circuit breaker is a per-claim retry counter for the FWA retrieval call; it is not
  a shared breaker monitoring dependency health across requests.
- Mock-path retrieval tests do not validate quality for a real corpus or provider.

## Delivery gates

### Gate 0 — Define intended use and requirements (Large)

Production deployment remains blocked until a payer/business owner and the engineering,
security, privacy, compliance, clinical/coding, and operations stakeholders agree on:

- Confirm the approved direction: payment-integrity decision support with
  qualified-human review only; no automated approvals or denials. Define reviewer
  qualifications and decision authority.
- Lines of business, jurisdiction, participating entities, tenant model, supported
  claim types, system-of-record boundaries, and launch environment.
- Accepted input/output contracts and authoritative integrations (for example, payer
  APIs and applicable X12 EDI transactions); define versioning, corrections, duplicates,
  reversals, and status/remittance flows.
- Applicable laws, contracts, retention obligations, privacy impact, security
  requirements, business associate agreements, vendor data-use terms, and model
  governance. HIPAA applicability and required controls need qualified legal/compliance
  review; do not treat this document as legal advice.
- Baseline volumes, burst profile, latency and availability targets, service hours,
  recovery objectives, cost ceilings, and support/on-call ownership.
- Expert-labeled evaluation data, permitted uses, protected attributes for fairness
  analysis, acceptable error/workload thresholds, and sign-off authority.

**Exit criteria:** signed requirements and data-flow inventory; threat and privacy
reviews started; named business/system owners; measurable acceptance criteria and a
deployment decision record.

### Gate 1 — Decision safety, security, and privacy foundation (Very Large; blocks PHI)

- Replace demo identity/coverage/rule checks with authoritative, versioned payer rules
  and verified member/provider/benefit data. Validate all inputs and reject unsupported
  or incomplete claim types safely.
- Fix malformed/invalid specialist output handling; define typed schemas and strict
  validation at every model boundary. Any invalid, unavailable, or contradictory
  evidence must fail closed to the correct human workflow.
- Separate claim status/adjudication from FWA suspicion. Define allowed outcomes,
  adverse-action explanations, appeals, and human review requirements with the payer.
  Do not treat similarity or LLM confidence as evidence sufficient to establish fraud.
- Add enterprise identity (OIDC/SAML), role-based permissions, least privilege, session
  security, reviewer authorization, and auditable authorization checks for every
  sensitive action.
- Add tenant identity derived from trusted credentials; enforce tenant isolation in
  APIs, databases, queues, retrieval, caches, logs, and backups. Test cross-tenant
  isolation explicitly.
- Define a PHI data-flow boundary; tokenize structured identifiers, inspect free text,
  minimize data sent to vendors, encrypt in transit and at rest, restrict and audit any
  token resolution, and prevent sensitive content from entering logs/traces.
- Replace SQLite production state with managed, access-controlled stores. Define
  retention, deletion, legal holds, backup expiry, key management/rotation, and verified
  deletion behavior.
- Create an append-only, tamper-evident audit record covering claim/version, policy and
  model versions, evidence/source references, routing, system actions, reviewer actions,
  timestamps, and correlation IDs.
- Complete threat modeling and security testing for prompt injection, retrieval/data
  poisoning, authorization bypass, insecure direct object references, dependency
  compromise, secrets exposure, denial of service, and replay/duplicate requests.
- Approve each third-party processor, model, embedding service, vector database, and
  notification destination for the data class it will receive; execute required
  agreements and configure vendor data retention/training settings.

**Exit criteria:** security/privacy/compliance sign-off for synthetic-only test traffic;
no unresolved critical/high findings; negative tests prove authorization boundaries,
tenant isolation, safe model-output handling, and audit completeness. PHI use requires
separate written approval.

### Gate 2 — Build a reliable claims service (Large)

- Split UI from service execution. Provide a versioned API for claim intake, status,
  review actions, and results; keep a UI as a client, not the system-of-record boundary.
- Normalize supported source formats into a validated canonical claim schema with
  explicit schema/version migrations and source traceability.
- Use a durable queue and independent workers for long-running graph execution.
  Support bounded retries, dead-letter handling, cancellation, backpressure, and
  graceful shutdown.
- Add idempotency keys and a transactional outbox for claim submission, graph launches,
  and external notifications. Make checkpoint resume and replay safe and prevent
  duplicate side effects.
- Replace local SQLite with a managed relational database and supported LangGraph
  checkpoint backend. Use Redis or an equivalent shared cache only where measured and
  appropriate; define cache key versioning, tenant scoping, TTL/eviction, and PHI
  handling.
- Add provider-specific timeouts, exponential backoff with jitter, retry classification,
  per-tenant/provider rate limits, circuit breakers across requests, and explicit
  degradation/escalation behavior.
- Make external integrations injectable/configured rather than a module-level boolean.
  Validate configuration at startup, check health/readiness, and prevent accidental
  live-mode activation.
- Containerize the API and workers; add reproducible builds, infrastructure-as-code,
  environment promotion, secret-manager integration, database migrations, deployment
  health checks, rollback, backup/restore, and disaster-recovery procedures.

**Exit criteria:** load and failure testing meet the agreed throughput, latency, SLO,
recovery, and cost targets; replay/duplicate tests show no duplicated decisions or
notifications; horizontal worker scaling preserves claim and tenant isolation.

### Gate 3 — Governed retrieval and decision quality (Large)

- Implement ingestion for authoritative billing policies and approved historical
  cases. Track source, owner, version, effective dates, jurisdiction/line of business,
  access rights, expiration, and retraction.
- Validate, chunk, deduplicate, embed, index, and publish corpus versions through a
  repeatable pipeline with review, test, rollback, and re-indexing controls.
- Fix the live embedding dimension/model mismatch. Ensure query and indexed vectors use
  the same model, dimension, normalization, and version. Implement real dense + lexical
  fusion for the intended corpus; measure whether reranking improves outcomes.
- Apply metadata/temporal filters so decisions use the policy effective for the service
  date. Return source citations and provenance, not just a similarity score.
- Establish expert-labeled datasets and offline evaluation for retrieval quality,
  decision precision/recall, calibration, abstention, false positives/negatives,
  reviewer overrides, and subgroup performance. Protect against leakage between
  training, tuning, and test sets.
- Define acceptance thresholds and independent sign-off before any automated decision.
  Start in shadow mode (recommendation only), compare against existing operations,
  investigate disagreements, and roll back on drift or safety regression.
- Add a controlled human feedback workflow. Only appropriately reviewed/confirmed
  outcomes may enter the case corpus; include poisoning detection, provenance, appeal
  reversals, correction, and removal processes.
- Implement versioned prompt/model/policy configuration and record the exact versions
  used for every run. Any regeneration must incorporate the evaluator's critique and be
  bounded; otherwise escalate.

**Exit criteria:** approved data provenance; reproducible corpus builds; independently
reviewed evaluation results meet payer-approved thresholds overall and for defined
subgroups; decision explanations are traceable; rollback and drift response are tested.

### Gate 4 — Reviewer operations and external workflows (Medium to Large)

- Replace demo approve/deny buttons with an authenticated SIU/payment-integrity queue:
  assignment, prioritization, SLAs, escalation, case notes, evidence access, disposition,
  and workload management.
- Define `approve`, `deny`, `pend`, and `request-information` semantics against the
  payer's authoritative workflow. Prevent conflicting or stale reviewer actions with
  state/version checks.
- Provide clear explanations that separate verified rule results, retrieved evidence,
  model suggestions, and reviewer judgment. Support provider-facing reason codes,
  inquiry, appeal, correction, and resubmission through approved channels.
- Integrate existing claim adjudication, eligibility, provider, case-management,
  remittance, and notification systems via documented contracts. Keep notifications
  idempotent and free of unnecessary PHI.
- Add administrator tooling for access, policy/corpus activation, audit queries, and
  controlled configuration changes.

**Exit criteria:** end-to-end user acceptance testing with examiners, SIU, operations,
and provider-relations stakeholders; accessibility and workflow security reviewed;
case lifecycle reconciles with systems of record.

### Gate 5 — Production operations and scale (Large)

- Define service-level indicators/objectives for intake success, queue age, decision
  latency, dependency health, review turnaround, availability, and data freshness.
- Instrument structured, PHI-minimized logs, distributed traces, metrics, model/API
  latency, token/cost use, cache performance, retrieval quality, and queue saturation.
  Add tenant-scoped dashboards and actionable alerts.
- Size worker pools and database/vector capacity using representative load tests and
  vendor quotas. Scale on queue depth and latency; use admission control and backpressure
  instead of assuming every burst can be processed immediately.
- Establish backup/restore drills, regional/zone failure plans, RTO/RPO, incident
  command, on-call rotation, vendor escalation, security incident/PHI breach response,
  and business continuity procedures.
- Run continuous regression and scheduled quality/bias evaluation on approved,
  minimized samples; gate releases on evaluation, security scans, dependency/SBOM scans,
  and migration tests.
- Operate a staged rollout: offline replay → shadow mode → limited analyst pilot →
  approved low-risk automation if authorized → broader rollout with monitoring and
  rollback triggers.

**Exit criteria:** production-readiness review approves operational owners, SLOs,
recovery tests, support/runbooks, compliance evidence, evaluation gates, deployment
rollback, and limited-rollout results.

### Later, separate product capability — provider pre-submission assistance

Provider billing offices are not users of the payer's internal SIU workflow in the
current target. A provider-facing checker would be a separate product surface with its
own provider identity/tenant boundaries, supported transactions, rules and coding
guidance, explainability, correction workflow, security review, and validation. It must
not reveal payer fraud indicators, another provider's information, or internal
investigation details.

## Cross-cutting quality and release gates

Every release that changes decisions, retrieval, prompts, data handling, or execution
must include:

- Unit, contract, integration, graph-trajectory, end-to-end, replay/idempotency,
  migration, authorization, tenant-isolation, and failure-injection tests.
- Golden claim sets independently labeled by qualified reviewers; explicit handling
  for disagreement, missing evidence, distribution shift, and policy changes.
- Model, prompt, embedding, corpus, and policy provenance; reproducible evaluation;
  approval/rollback controls and auditability.
- Dependency pinning, vulnerability and secret scanning, SBOM/provenance, code review,
  CI, artifact signing, and deployment approval.
- Data minimization, retention/deletion, encryption, access review, audit retention,
  vendor-contract review, and privacy/security sign-off.

## Existing documents and source of truth

- `README.md` describes the current demonstration, usage, and high-level gaps.
- `Claims_Authentication_E2E_Architecture (5).md` and
  `production_additions_explainer.md` contain target-state design ideas. They are not
  implementation evidence and contain assertions that must be reconciled with this plan.
- `agentic_patterns_review.md` is a pattern commentary; some implementation status
  statements are stale.
- `Claude outputs/claims-final-architecture.md` is a historical reference draft and
  contains multiple unimplemented architecture elements presented as if implemented.
- This roadmap is the authoritative prioritized plan until requirements are approved.

Implementation of these gates should be approved incrementally. Production readiness is
a high-complexity, multi-disciplinary effort involving payer integration, security and
privacy, claims policy, evaluation, and operations—not a simple conversion flag or
deployment task. A reliable calendar estimate requires the Gate 0 decisions, selected
deployment environment, vendor commitments, data access, and engineering team capacity.
