# Agentic AI Pattern Review — Healthcare Claims Authentication Platform
### Mapping this project to 2026 agentic AI best practices, and where to extend it

> **Status note:** this is pattern commentary, not an as-built or production design.
> Earlier passages below that call the low-risk pre-filter or MCP integration
> implemented/next-step, or describe the supervisor/evaluator as future work, are stale.
> The current graph has two specialist functions, deterministic synthesis, and an
> evaluator node; the pre-filter, real feedback-driven regeneration, and MCP servers are
> not implemented. `ROADMAP.md` is the code-verified production plan.

---

## 1. How this project already scores against canonical patterns

Before adding anything, it's worth naming what's *already* solid here — this project already reflects several canonical patterns correctly, not just an ad-hoc pipeline.

| Canonical pattern (Anthropic's "Building Effective Agents" taxonomy) | Where it lives in this project |
|---|---|
| **Workflow, not a freewheeling agent** — predefined code paths orchestrating LLM calls, chosen deliberately over an open-ended agent loop | The whole LangGraph `StateGraph` — intake → verify → retrieve → reason → gate → route |
| **Routing** — classify input, send to specialized path | Deterministic model-tier policy; the active graph routes all model-reviewed claims to a human reviewer |
| **Prompt chaining** | identity → coverage → code validation → retrieval → reasoning, each stage consuming the prior stage's state |
| **Parallelization (sectioning)** | Hybrid retrieval running dense (Pinecone) and keyword (BM25) search independently, fused after |
| **Evaluator step** | Evaluator checks rationale references; a separate human-review gate prevents model confidence or similarity from deciding claims |
| **Tool documentation / ACI investment** | Structure-aware chunking so retrieval returns clean, well-scoped context to the reasoning node |

This matters concretely: most public "agent" tutorials are a single ReAct loop with unconstrained tool access. This platform is the counter-example — the industry's actual 2026 consensus (Anthropic, LangChain, OpenAI Agents SDK docs) is that **deterministic workflows with narrow, well-scoped LLM calls beat open-ended agents for anything regulated or high-stakes.**

*Sources: [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)*

---

## 2. What's missing relative to the 2026 landscape

These are the patterns that have become the default vocabulary in agentic AI discourse since this architecture doc was written. Each entry: what it is, why the field converged on it, and a concrete way to slot it into *this* codebase so it stays a real, working addition rather than a paragraph of description.

### 2.1 Context Engineering (the successor discipline to prompt engineering)

**What changed:** the field's framing shifted from "how do I word the prompt" to "what set of tokens does the model actually need at this step" — Anthropic now describes this explicitly as *"the set of strategies for curating and maintaining the optimal set of tokens during LLM inference."* It has four pillars: **instructions, retrieval, memory, tools** — each deliberately budgeted, not just concatenated.

**Where your project already half-does this, and where to make it explicit:**
- Your RAG generation step already does #2 well (retrieved chunks only, never full documents — "context window management" and "retrieval & re-ranking" done right).
- What's missing: **compaction** and **tool-result summarization**. As a claim's state accumulates (identity result, coverage result, retrieved chunks, fraud-similarity match), nothing currently trims it. Add a `compact_state` node before the LLM reasoning call that summarizes anything not needed verbatim (e.g., collapse the full coverage-check payload to a one-line status) — a concrete, measurable before/after token-count reduction.
- **Sub-agent isolation**: if you add a second reasoning path (see 2.2), each sub-agent should retrieve against its own narrow scope and report a summary upward — never share the full accumulated `ClaimState` with a worker that only needs one field of it.

*Sources: [Sourcegraph — Context Engineering for AI Agents](https://sourcegraph.com/blog/context-engineering), [Atlan — Context Engineering vs Prompt Engineering](https://atlan.com/know/context-engineering-vs-prompt-engineering/)*

### 2.2 Multi-agent orchestration patterns (naming what you have, and what's next)

2026 industry consensus has converged on five named patterns. Worth laying out all five as a taxonomy, then noting which one this platform uses and why the others weren't chosen:

| Pattern | What it is | Fits your platform? |
|---|---|---|
| **Pipeline (sequential chain)** | Each stage's output feeds the next | **This is what you have today** — intake → verify → retrieve → reason → gate |
| **Supervisor (hierarchical delegation)** | A coordinator decomposes work across specialist sub-agents; called *"the 2026 production default"* | **Natural next step** — see below |
| **Fan-out (parallel scatter-gather)** | Independent tasks run simultaneously, results aggregated | You already do a *mini* version of this in hybrid retrieval (dense + BM25 in parallel) |
| **Debate (multi-perspective critique)** | Multiple agents get the same input, answer independently, a judge adjudicates | The "why not use this" case — ~2.5× cost, reserved for high-stakes externally-visible decisions |
| **Swarm (dynamic peer coordination)** | Open-ended agent population coordinating via shared memory, no fixed hierarchy | Overkill here — good contrast case for "when NOT to reach for the fanciest pattern" |

**Current implementation (verified).** The primary graph fans out to
`billing_coding_specialist` and `narrative_fraud_specialist`, then merges their
single-shot findings in `supervisor_synthesize_findings`. It also runs
`evaluator_optimizer_check`. These are fixed graph steps, not independently
autonomous agents. In mock mode, findings and evaluation are deterministic; in live mode,
the specialist/evaluator calls use Anthropic.

**Important limitation.** `supervisor_synthesize_retry` repeats the same deterministic
merge and does not pass the evaluator critique into a new model call. Malformed
specialist responses are not safely rejected before synthesis. The evaluator node is
not, by itself, a safety guarantee. Fix and test those behaviors before enabling live
decisions; see `ROADMAP.md`.

*Sources: [Digital Applied — Multi-Agent Orchestration: 5 Patterns That Work in 2026](https://www.digitalapplied.com/blog/multi-agent-orchestration-5-patterns-that-work), [Beam.ai — 6 Multi-Agent Orchestration Patterns for Production](https://beam.ai/agentic-insights/multi-agent-orchestration-patterns-production)*

### 2.3 Model Context Protocol (MCP) as the tool-integration layer

**What changed:** MCP has become the de facto standard for how agents talk to tools — described as *"the universal connector for AI agents."* The July 2026 spec update (2026-07-28) made the protocol **stateless at its core** (any request can land on any server instance behind a plain round-robin load balancer — no session affinity needed), added **list caching** with `ttlMs`/`cacheScope` so agents don't re-fetch tool/prompt lists every call, graduated **long-running task support** out of experimental status, and hardened auth (RFC 9207 issuer validation, issuer-bound client credentials).

**Why this matters for this project specifically:** right now Cohere, Pinecone, and Zapier are called via direct SDK integration inside graph nodes. Re-framing those three as **MCP servers** — one for embeddings/retrieval, one for the vector store, one for notifications — is a concrete architectural upgrade: it's the difference between "an agent with hardcoded tool integrations" (what almost every tutorial does) and "an agent with a standardized, swappable tool interface" (what production platforms are converging on). It also means the circuit breaker becomes a protocol-level concern (per-tool call reliability) rather than something hand-rolled per SDK.

*Sources: [MCP Blog — 2026-07-28 Specification](https://blog.modelcontextprotocol.io/posts/2026-07-28/), [ChatForest — The MCP Ecosystem in 2026](https://chatforest.com/guides/mcp-ecosystem-2026-state-of-the-standard/)*

### 2.4 Agent memory: naming your long-term memory gap with the current framework vocabulary

The architecture doc proposes long-term memory (claim history + append-only FWA vector store) — it is not implemented, as noted in `production_additions_explainer.md`. Here's how to describe it with 2026-current vocabulary instead of a generic "vector store":

- The field now names **three memory types**: *episodic* (past interactions — your claim history table), *semantic* (facts/preferences — the confirmed-FWA case store), *procedural* (learned behavior — your prompt/policy versioning, arguably).
- **The critical gap your plain vector-store design has**: it can't do temporal reasoning. Zep/Graphiti-style memory stores facts as a *knowledge graph with validity windows* — "when was this true, when was it superseded" — which is exactly the problem your billing-guideline corpus already has (`effective_date` filtering, since guidelines update quarterly) but your FWA case memory doesn't yet address. A confirmed-fraud pattern from two years ago under an old coding scheme shouldn't carry the same retrieval weight as one from last month.
- **The three-way comparison worth having on hand:** **Mem0** (three-tier user/session/agent scopes, hybrid vector+graph+KV, good general-purpose default), **Zep/Graphiti** (best temporal accuracy, right fit for a domain where "when" changes the answer), **Letta** (OS-inspired tiering — core/archival/recall — a clear illustration of *why* context budgets matter). For this platform, Zep/Graphiti's temporal-validity model is the strongest fit, given the quarterly-guideline-update requirement already in the architecture doc.

*Sources: [Atlan — Best AI Agent Memory Frameworks in 2026](https://atlan.com/know/best-ai-agent-memory-frameworks-2026/)*

### 2.5 Agent evaluation: upgrading from "RAGAS weekly sample" to the 2026 three-level stack

The architecture proposal describes RAGAS + DeepEval, but neither is currently wired
into this project. The existing suite has deterministic component tests, golden-claim
graph tests, and hand-labeled retrieval metrics over the tiny mock corpus. A production
evaluation system should cover at least three levels:

1. **End-to-end** — does the system meet the payer-approved outcome and safety criteria on independently labeled cases?
2. **Trajectory** — did it take the expected path? Test tool selection, parameters, escalation behavior, idempotency, and step efficiency deterministically.
3. **Component-level** — isolate exactly which node degraded (retrieval precision vs. reasoning faithfulness vs. gate calibration), rather than one blended end-to-end score.

**Next step:** extend the existing `evals/` suite with trajectory assertions for
implemented paths, then add live/provider tests and expert-labeled evaluations only
after the data, policy, and evaluation process are approved. A low-risk pre-filter
example is not applicable until that feature exists.

*Sources: [Confident AI — LLM Agent Evaluation Metrics in 2026](https://www.confident-ai.com/blog/llm-agent-evaluation-complete-guide)*

### 2.6 Agentic security: OWASP Top 10 for Agentic Applications (2026) as a structured checklist

This is genuinely new since the architecture doc was written, and it's a useful checklist to walk through because this platform already mitigates roughly half of it by accident of good design — explaining *why* those design choices exist is more convincing than presenting the checklist cold.

| # | Risk | Already mitigated in your design? |
|---|---|---|
| ASI01 | **Agent Goal Hijack** — malicious instructions embedded in inputs redirect the agent's objective | ⚠️ Narrow regex patterns inspect one free-text field; not a comprehensive injection defense |
| ASI02 | **Tool Misuse & Exploitation** — legitimate tools chained in unsafe ways | ⚠️ Fixed graph limits tool choice, but external calls, payloads, permissions, and side effects still need controls |
| ASI03 | **Identity & Privilege Abuse** — cached credentials, delegation chains misused | ❌ No app authentication, authorization, or tenant identity is implemented |
| ASI04 | **Agentic Supply Chain Vulnerabilities** — compromised third-party models/plugins/tools | ❌ Dependency versions are partly unpinned; no SBOM/release provenance process is present |
| ASI05 | **Unexpected Code Execution (RCE)** | Not currently applicable: no code-execution tool is present |
| ASI06 | **Memory & Context Poisoning** — corrupted memory biases future reasoning | ⚠️ No long-term feedback memory exists; mock data and external corpus governance still need provenance controls |
| ASI07 | **Insecure Inter-Agent Communication** | Not currently applicable as an inter-service-agent issue: specialist functions execute within one graph/process and do not communicate as independent agents |
| ASI08 | **Cascading Failures** | ⚠️ One retrieval call has a bounded per-claim retry; no shared dependency-health breaker, comprehensive timeouts, or provider backoff |
| ASI09 | **Human-Agent Trust Exploitation** — users over-trusting confident-sounding agent output | ❌ Demo confidence is illustrative and uncalibrated; no user training, audit, or production review workflow |
| ASI10 | **Rogue Agents** — deviation from intended purpose | ⚠️ Fixed graph topology constrains autonomy, but auth, policy validation, output validation, and operational controls remain insufficient |

**Summary:** the checklist is a threat-modeling prompt, not evidence of mitigation.
Current controls are narrow and several risks have no implementation. Validate the
applicable OWASP risks against a deployment-specific threat model; see `ROADMAP.md`.

*Sources: [Teleport — OWASP Top 10 for Agentic Applications 2026](https://goteleport.com/blog/owasp-top-10-agentic-applications/), [OWASP GenAI Security Project](https://genai.owasp.org/2025/12/09/owasp-genai-security-project-releases-top-10-risks-and-mitigations-for-agentic-ai-security/)*

---

## 3. Highest-value next steps, if build time is limited

These three give the highest "current with the field" signal per hour invested:

1. **Keep implementation status accurate** — distinguish implemented graph behavior from target architecture and this document's pattern commentary.
2. **Correct and test the live decision safety path** — validate raw specialist outputs and ensure malformed, contradictory, or unsupported results escalate rather than approve.
3. **Use the security checklist as input to threat modeling** — prioritize identity, tenant isolation, PHI, audit, vendor, and replay controls before any real claims data.

MCP re-platforming, temporal memory, and advanced agentic patterns are optional architecture
choices, not production prerequisites by themselves. Prioritize the verified readiness
gates in `ROADMAP.md`.
