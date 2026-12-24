# APEX · Agentic Pipeline for Executive Decisions

**Can an AI reviewer tell the difference between a missing result and an inconclusive one?** APEX lets you follow a claim from a published study through specialist reviews, challenges and a final decision. You can inspect the evidence even when several reviewers agree.

[**Try the interactive case**](https://patroche2026.github.io/apex-framework/#review) · [Read the graph](agents/graph.py) · [Run offline tests](#offline-checks) · [Start the API](#quick-start) · [API reference](#api-reference)

## Try it in a minute

Open the [FORWARD case](https://patroche2026.github.io/apex-framework/#review). No account, installation or API key is required.

1. Leave **Llama · Original** selected. The director chose **Hold**. The study measured patient outcomes, so the rule flags that vote.
2. Select **Llama · Revised prompt**. Asking for the evidence before the vote produced **Stop** in this run. Compare the local Gemma review and open the six assessments and four replies below the controls.
3. Select **MRI only**. This deliberately hides the patient score from the rule. The expected vote changes to **Hold** while the recorded model vote stays intact.
4. Download the JSON. Check the source, model, evidence selection, recorded vote, expected vote and mismatch flag.

The page replays recorded decisions. JavaScript recalculates the check locally. The hypothetical toggle never sends a new prompt. With JavaScript disabled the underlying study and discussion remain readable.

## What went wrong in the first run?

In the [FORWARD trial, JAMA 2019](https://pubmed.ncbi.nlm.nih.gov/31593273/), higher doses of sprifermin increased cartilage thickness on MRI relative to placebo. The two-year comparison of total WOMAC scores did not show a statistically significant advantage. The question here is whether this paper alone establishes a meaningful patient benefit.

| Recorded review | Director | Rule with both outcomes | Interpretation |
| --- | --- | --- | --- |
| Llama 3.3 70B, original instruction | Hold | Stop | The vote treats a measured, inconclusive outcome as missing. |
| Llama 3.3 70B, evidence first | Stop | Stop | The director separates structural change from patient benefit. |
| Gemma 4 26B, local | Stop | Stop | Five roles voted Stop. The legal reviewer withheld judgment. |

**Stop** means the paper does not justify that specific claim. **Hold** means the relevant measurement is unavailable in the selected evidence. Neither is a treatment recommendation. A lack of statistical significance leaves uncertainty about the true effect.

The first hosted run took 15.1 seconds and the evidence-first run took 14.8 seconds. These are individual observations. Several factors can vary between runs, including sampling and network conditions. There is no controlled estimate of prompt improvement, latency distribution or clinical accuracy. In the local example ten responses cited the same passage. Ten citations to one passage still represent one source.

## Three ways to inspect APEX

| Edition | What executes | Where to look |
| --- | --- | --- |
| Public case | A deterministic comparison over recorded director votes, with JSON export | [Page](docs/index.html) and [rule](docs/audit.js) |
| Live review | A separate access-controlled service retrieves public records and generates six assessments, four directed replies and one decision | Invited reviewers receive the link separately. The live service is outside this repository. |
| Python framework | The original MIT project uses a research scout, five specialist perspectives and a portfolio director. It combines medicine and clinical development in one role. | [Graph](agents/graph.py), [state](agents/state.py) and [FastAPI server](server.py) |

The Python graph evaluates a broader research question. Its portfolio verdicts and scoring are distinct from the narrow Stop/Hold check above. Cloning the repository gives you the Python framework and the public comparison. It does not reproduce the hosted model runs.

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
| Evidence | [Scout](agents/scout.py), [retrieval](rag/retriever.py), [grading](rag/crag.py) | The local corpus supplies context. Check retrieved passages against their original sources. |
| Parallel review | [Executives](agents/executives.py), [IP](agents/ip_attorney.py) | Four reviewers contribute before IP review. A missing search result cannot establish freedom to operate. |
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

---

## Operating limits and troubleshooting

- **Keep the Python server local.** It has no built-in user authentication and allows cross-origin requests. Sessions and batch records live in process memory. A restart clears them. Export records before restarting and use one worker for local testing.
- **Keep inputs public.** Providers can receive the query and retrieved context. Do not include patient data, credentials or confidential research. Keep local environment files and generated reports out of Git.
- **Missing retrieval results.** Check the embedding key, ingestion output and working directory. The API health check alone cannot prove retrieval or inference works.
- **Provider error or timeout.** Check access to the configured model, quota and connectivity. Inspect individual provider results before trusting a comparison. A retry can incur charges.
- **Review quality.** Inspect each source and preserve disagreements. Assess changes on held-out claims with independent labels before drawing conclusions about accuracy. This example has one study and a hand-written rule.

## Background

Pat Ovando Roche built the original project for MIT Media Lab MAS.664, AI Studio, in spring 2026. The project explores how reviewers can challenge one another while keeping decisions traceable to evidence.

[GitHub](https://github.com/PatRoche2026) · [LinkedIn](https://www.linkedin.com/in/patrickovandoroche) · [MIT license](LICENSE)
