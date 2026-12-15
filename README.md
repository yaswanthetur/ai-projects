# AI Projects

[![CI](https://github.com/yaswanthetur/ai-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/yaswanthetur/ai-projects/actions/workflows/ci.yml)

Production-style generative AI systems built on **Amazon Bedrock**: agents, retrieval-augmented generation,
text-to-SQL, guardrails, and serverless deployment. Every project has tests, an evaluation harness, and
runs offline in CI with deterministic fakes, so the engineering is verifiable without cloud credentials.

| # | Project | What it demonstrates | Key tech |
|---|---|---|---|
| 01 | [Agentic Text-to-SQL Analyst](projects/01-text-to-sql-agent) | Plain-English questions → validated SQL → answers. Semantic model, schema retrieval, SQL guardrails, self-correction loop, execution-accuracy evals | LangGraph, Claude on Bedrock, SQLGlot, SQLAlchemy, FastAPI |
| 02 | [Hybrid RAG with Evaluation](projects/02-hybrid-rag-evals) | BM25 + vector retrieval fused with RRF, Bedrock reranking, cited answers, retrieval ablation and LLM-as-judge faithfulness metrics | Titan Embeddings, Cohere Rerank, Claude, FastAPI |
| 03 | [Multi-Agent Copilot over MCP](projects/03-multi-agent-mcp) | Supervisor routes work to specialist agents whose tools are served by an MCP server; human approval for write actions; per-thread memory | LangGraph, Model Context Protocol, Bedrock tool use |
| 04 | [LLM Guardrails](projects/04-llm-guardrails) | Prompt-injection detection (heuristic, LLM, hybrid), PII redaction, system-prompt leak detection, tracing, evaluation gate in CI | Bedrock Guardrails, Claude, FastAPI |
| 05 | [Serverless RAG on AWS](projects/05-bedrock-serverless-rag) | S3-triggered ingestion, Lambda query API, DynamoDB chat memory, least-privilege IAM, throttled API Gateway, all in Terraform | AWS Lambda, S3, DynamoDB, API Gateway, Terraform |

## Architecture at a glance

```mermaid
flowchart LR
    subgraph Shared
      K[bedrock-kit<br/>Converse API + Titan embeddings<br/>+ offline fakes]
    end
    K --> P1[01 Text-to-SQL agent]
    K --> P2[02 Hybrid RAG]
    K --> P3[03 Multi-agent + MCP]
    K --> P4[04 Guardrails]
    P2 -. sample corpus .-> P5[05 Serverless RAG<br/>Lambda + Terraform]
```

`shared/bedrock-kit` is a small typed wrapper around the Bedrock Converse API (including tool use) and Titan
embeddings. It also provides `FakeChat` and `HashingEmbedder`, which the test suites use to exercise agent
loops, retries, and error paths deterministically.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/yaswanthetur/ai-projects.git
cd ai-projects
uv sync --all-packages          # one virtual env for the whole workspace
uv run pytest shared projects   # 94 tests, no AWS needed
```

To use real models, enable Bedrock model access and configure credentials ([docs/aws-setup.md](docs/aws-setup.md)),
then follow each project's README.

## Repository layout

```
ai-projects/
├── shared/bedrock-kit/          # Bedrock client wrappers + test fakes
├── projects/
│   ├── 01-text-to-sql-agent/
│   ├── 02-hybrid-rag-evals/
│   ├── 03-multi-agent-mcp/
│   ├── 04-llm-guardrails/
│   └── 05-bedrock-serverless-rag/
├── docs/aws-setup.md
└── .github/workflows/ci.yml     # lint, tests per project, guardrail eval gate, terraform validate
```

## Engineering practices

- **Evaluation first.** Each AI component ships with a labeled dataset and a script that produces a metrics report.
- **Safety by default.** SQL is parsed and restricted to read-only queries, write tools need human approval, inputs and outputs pass through guardrails.
- **Testable agents.** LLM calls go through a small protocol, so tests run agent loops with scripted model responses.
- **Infrastructure as code.** The serverless project is fully reproducible with `terraform apply` and torn down with `terraform destroy`.

## Author

**Yaswanth Etur** · AI Engineer · [LinkedIn](https://linkedin.com/in/yaswanth-etur)
