# APEX · Agentic Pipeline for Executive Decisions

APEX helps scientists decide whether a drug target deserves more research. Five AI reviewers examine the evidence from different angles, challenge each other’s assumptions and send their findings to a director. You can trace a recommendation back to the study behind it.

**[Try the interactive case →](https://patroche2026.github.io/apex-framework/#review)** · [Inspect the LangGraph workflow](agents/graph.py) · [Run offline checks](#offline-checks) · [Start the API](#quick-start)

Built by Pat Ovando Roche for MIT Media Lab’s AI Studio (MAS.664). This repository contains the original Python framework and a browser-based case study. The case uses recorded model responses and runs its evidence check in your browser. No account, installation or API key is required.

## Try one decision in 30 seconds

**A knee scan improves. Can we say the patient feels better?**

In the [FORWARD randomized trial](https://pubmed.ncbi.nlm.nih.gov/31593273/), higher doses of sprifermin increased cartilage thickness relative to placebo. At two years, the difference in total WOMAC scores, a measure of symptoms and function, was statistically inconclusive. The distinction matters when deciding what a study supports.

1. [Open the case](https://patroche2026.github.io/apex-framework/#review). Leave **Llama · Original** selected. The director voted **Hold**. The review flags a mismatch because the trial did measure patient outcomes.
2. Select **Llama · Revised prompt**. The director voted **Stop** on the same evidence. Below the controls, expand **Four replies between reviewers** to read an exchange from the separate local Gemma run.
3. Switch to **MRI only · Hypothetical**. The rule now expects **Hold** because the patient outcome is missing from this view. The recorded vote stays unchanged. Select **Download audit JSON** to inspect both values.

| Evidence shown | What the rule asks the reviewer to do |
| --- | --- |
| MRI only | **Hold** the claim until patient outcomes are available. |
| MRI and an inconclusive patient outcome | **Stop** the claim that this study demonstrated patient benefit. Whether a benefit exists remains uncertain. |

The rule applies to this specific claim. It does not decide whether to abandon a drug program. The public case and the broader portfolio workflow use different decision criteria.

## What the evaluation caught

| Recorded run | Director’s vote | Rule with both outcomes | Result |
| --- | --- | --- | --- |
| Llama 3.3 70B, original instruction | Hold | Stop | Review needed |
| Llama 3.3 70B, evidence first | Stop | Stop | Matches rule |
| Gemma 4 26B, local review | Stop | Stop | Matches rule |

The first two hosted runs took 15.1 and 14.8 seconds. These are individual observations. They cannot establish that the prompt change caused the different decision or that one model performs better. In the local run, ten responses cited the same passage. A reviewer still had only one source for that point.

[Inspect the rule](docs/audit.js) · [Read the test cases](tests/audit.test.cjs) · [Review the evidence checklist](docs/case-study.md)

## What you can run

| Edition | What happens | Entry point |
| --- | --- | --- |
| Interactive case | Compare three recorded votes against two evidence selections. The selected rule runs locally and exports JSON. | [Open in a browser](https://patroche2026.github.io/apex-framework/#review) |
| Open-source Python framework | Run the research scout, five specialist assessments, debate and portfolio decision. Requires configured providers. | [Quick start](#quick-start) · [API reference](#api-reference) |
| Separate hosted review | Invited reviewers can request a fresh review with six specialist assessments, four directed responses and a director’s decision. | Access by invitation. The hosted implementation is separate from this checkout. |

## Architecture

```mermaid
flowchart TD
    S[Research scout] --> A[Science]
    S --> B[Technology]
    S --> C[Medicine]
    S --> D[Commercial]
    A & B & C & D --> I[IP review]
    I --> R[Four parallel replies]
    R --> P[Portfolio director]
    P -->|Below threshold and rounds remain| R
    P -->|Otherwise| F[Recommendation]
```

| Stage | Implementation | Engineering detail |
| --- | --- | --- |
| Evidence | [Scout](agents/scout.py), [retrieval](rag/retriever.py), [grading](rag/crag.py) | The scout searches PubMed and filters results for relevance. Retrieval from the local corpus supplies additional context. |
| Parallel review | [Executives](agents/executives.py), [IP](agents/ip_attorney.py) | Four reviewers contribute before IP review. Inspect patent coverage separately. An empty search cannot establish freedom to operate. |
| Debate | [Graph](agents/graph.py), [director](agents/director.py), [routing](routing.py) | Each director pass increments the round. Defaults end discussion at confidence ≥60 or after two rounds, whichever comes first. Confidence is a model judgment, not a probability. |
| Provider selection | [Router](agents/llm_router.py), [comparison](agents/tribunal.py) | The comparison endpoint requests parallel evaluations and a synthesis. Check which providers actually returned results. Each can incur separate costs. |
| Direct query | [Mention parser](agents/mention.py), [query graph](agents/ask_graph.py) | Route a question such as `@cmo Which outcome was measured?` to a specific role. |
| Human review | [Server](server.py), [planning](agents/planning.py) | Review, reject or request changes to an evaluation. Explicit approval can trigger a separate planning workflow. |

[Configuration](config.py) defines five equal default weights for scientific validity, technical feasibility, clinical path, commercial potential and IP. Treat these as explicit priorities. Changing a weight changes the decision criteria. It does not supply additional evidence.

## Offline checks

Use Python 3.11+ and Node.js 22. These checks need no credentials, model downloads or third-party packages. Run from the repository root.

```sh
python -m unittest discover -s tests -v
node tests/audit.test.cjs
python -m compileall -q agents rag server.py routing.py
python -m http.server 8080 --bind 127.0.0.1 --directory docs
```

Visit [the local case](http://127.0.0.1:8080/#review). The Python tests change the configured thresholds and check the exact boundaries. The JavaScript tests cover all six run/evidence combinations, JSON serialization and invalid inputs. These tests verify software behavior. They do not measure model quality.

The export uses schema `apex.forward.v1`. The original vote is preserved on disagreement. For example, the first run with all evidence has `vote="Hold"`, `expected="Stop"`, `hypothetical=false` and `mismatch=true`. The export is a comparison record, not a full inference trace. To update it, use the [case review checklist](docs/case-study.md).

## Quick start

For the full Python service, use a fresh virtual environment. The commands below use a POSIX shell. On Windows PowerShell activate with `.venv\Scripts\Activate.ps1` and use `Copy-Item .env.example .env` for a new configuration.

```sh
git clone https://github.com/PatRoche2026/apex-framework.git
cd apex-framework
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set credentials locally in the new `.env` file. Keep existing settings if you already have one.

| Variable | Use |
| --- | --- |
| `ANTHROPIC_API_KEY` | Default model calls |
| `VOYAGE_API_KEY` | Embeddings for retrieval and ingestion |
| `OPENAI_API_KEY`, `GOOGLE_AI_API_KEY` | Additional model providers for comparisons |
| `LENS_API_TOKEN` | Optional patent search |

Check model IDs in [agent defaults](agents/__init__.py) and [provider routing](agents/llm_router.py) against your account before running. Provider access and prices vary. The dependencies specify minimum versions. Record the installed versions and model identifiers alongside any experiment.

```sh
python -m rag.ingest
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Ingestion uses the five public examples under [knowledge/shared](knowledge/shared/). It can incur embedding charges. In a second terminal check the service before making paid requests.

```sh
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/personas
curl http://127.0.0.1:8000/targets
```

Open [the local API explorer](http://127.0.0.1:8000/docs) for request and response schemas. An example directed query follows. This step can call a paid provider.

```sh
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"query":"@cmo Which outcomes were measured in the FORWARD trial?"}'
```

## API reference

<details>
<summary>REST endpoints and WebSocket streams</summary>

### REST

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Root info |
| `/health` | GET | Health check + session count |
| `/personas` | GET | Agent metadata (role titles, colors) |
| `/targets` | GET | Demo target catalog (from `config.DEMO_TARGETS`) |
| `/metrics` | GET | Framework-level stats |
| `/evaluate` | POST | Synchronous full evaluation (optional `provider` field) |
| `/evaluate/tribunal` | POST | Multi-LLM Truth Tribunal with parallel evaluation on anthropic/openai/google and a synthesis step |
| `/ask` | POST | Direct @mention query to a single agent |
| `/ask/aliases` | GET | Alias → canonical-role map for @mention UI |
| `/results/{session_id}` | GET | Fetch completed evaluation |
| `/sessions` | GET | List all sessions |
| `/export/{session_id}` | GET | Download Markdown report |
| `/download/ddp/{session_id}` | GET | Download DDP PDF |
| `/feedback/{session_id}` | POST | Submit feedback + re-evaluate, or `action:"approve"` to trigger DDP |
| `/reject/{session_id}` | POST | Mark session rejected |
| `/batch/evaluate` | POST | Multi-target batch evaluation |
| `/batch/status/{batch_id}` | GET | Batch progress |

### WebSocket (streaming)

| Route | Description |
|-------|-------------|
| `/ws/evaluate` | Stream evaluation events node-by-node |
| `/ws/feedback/{session_id}` | Stream re-evaluation after feedback |
| `/ws/plan/{session_id}` | Stream DDP planning pipeline |
| `/ws/ask` | Stream the 3 nodes of a single-agent @mention query |

</details>

## Operating limits and troubleshooting

- **Keep the Python server local.** It has no built-in user authentication and allows cross-origin requests. Sessions and batch records live in process memory. Export records before restarting and use one worker for local testing.
- **Keep inputs public.** Providers can receive the query and retrieved context. Do not include patient data, credentials or confidential research. Keep local environment files and generated reports out of Git.
- **Missing retrieval results.** Check the embedding key, ingestion output and working directory. The API health check alone cannot prove retrieval or inference works.
- **Provider error or timeout.** Check access to the configured model, quota and connectivity. Inspect individual provider results before trusting a comparison. A retry can incur charges.
- **Review quality.** Inspect each source and preserve disagreements. Assess changes on held-out claims with independent labels before drawing conclusions about accuracy. This example has one study and a hand-written rule.

## Background

The spring 2026 AI Studio project asked how a team of AI reviewers could disagree productively while keeping the evidence visible. The case study makes that question testable by preserving the original votes alongside the review rule.

[GitHub](https://github.com/PatRoche2026) · [LinkedIn](https://www.linkedin.com/in/patrickovandoroche) · [MIT license](LICENSE)
