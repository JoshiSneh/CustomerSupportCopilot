# Customer Support Copilot

A customer support chat application with a browser-based UI, a FastAPI backend, a LangGraph agent, and hybrid retrieval over a product manual and historical support tickets.

## Architecture

The browser UI sends requests to the FastAPI API. The backend owns the agent, model calls, retrieval, the support skill, and local conversation storage. The browser does not load the skill file or call the model or vector store directly.

```mermaid
flowchart LR
    Browser["Browser UI (HTML/CSS/JS)"] -->|"HTTP /api/v1"| API["FastAPI"]
    API --> Agent["LangGraph support agent"]
    Agent --> Model["AWS Bedrock chat model"]
    Agent --> Retrieval["FAISS semantic + BM25 keyword search"]
    Retrieval --> Embeddings["AWS Bedrock Titan embeddings"]
    Agent --> Skill["skills/support-resolution/SKILL.md"]
    API --> DB["Local SQLite conversations"]
```
The active chat model is AWS Bedrock Claude Sonnet 4.5. Retrieval uses AWS Bedrock Titan embeddings, FAISS for semantic search, and BM25 keyword search. The chat model and embedding model are separate settings. The ChatGroq integration remains in the code as an optional alternative, but it is not active by default.

## Quick start

### Requirements

- Windows, macOS, or Linux
- Python 3.11 or 3.12
- AWS credentials with access to the configured Bedrock chat and embedding models
- The source manual PDF and ticket CSV described below

The AWS SDK uses your normal AWS credential provider (for example, an AWS profile, environment credentials, or an instance role). Keep credentials outside the repository. Bedrock use may incur charges.

### 1. Create a virtual environment and install the project

From the cloned repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[scripts]"
```

The scripts extra installs the PDF and CSV dependencies needed by the ingestion pipeline.
On macOS or Linux, activate the environment with source .venv/bin/activate and copy the template with cp .env.example .env.

### 2. Configure the application

Copy the example environment file and edit it if needed:

```powershell
Copy-Item .env.example .env
```

The default configuration uses AWS Bedrock for both chat and embeddings. Set AWS_REGION to a region where the configured models are available and make sure AWS credentials are configured outside the repository. You do not need a Groq key for the default setup.

### 3. Add the local source files

The source data and generated index are excluded from Git. Download the sources from their publishers and keep the files local:

- Cisco ASR 903 and ASR 903U Hardware Installation Guide: [Cisco documentation page](https://www.cisco.com/c/en/us/td/docs/wireless/asr_900/hardware/installation/b-asr903u-hig/overview.html) or [Cisco PDF](https://www.cisco.com/c/en/us/td/docs/wireless/asr_900/hardware/installation/b-asr903u-hig.pdf). Save the PDF as ``data/raw/cisco_asr903_manual.pdf``.
- Customer Support Ticket Dataset: [Kaggle dataset page](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset). Check the dataset's license, download and extract its CSV, then save it as ``data/raw/tickets_sample.csv``.

This repository links to the publishers' pages but does not redistribute the manual or ticket data. Download and use local copies only as permitted by Cisco's and Kaggle's applicable terms.

Create the raw-data directory if it does not exist:

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
```

- data/raw/cisco_asr903_manual.pdf
- data/raw/tickets_sample.csv

The CSV must contain Ticket ID and Ticket Description columns. The pipeline also reads optional fields such as Product Purchased, Ticket Subject, Ticket Type, Ticket Status, Ticket Priority, and Resolution.

Review and remove sensitive customer information from the CSV before indexing. The pipeline normalizes ticket fields but does not guarantee full PII detection or redaction.

### 4. Build the staging data and search index

Run from the repository root:

```powershell
python -m src.ingestion.pipeline
```

This stages the manual and ticket records under data/staging/ and creates the FAISS index files under vector_store/. The pipeline checks source hashes and skips work when inputs, configuration, and index artifacts are unchanged. The pipeline does not watch for file changes in the background. Run the same command after changing either source file. To inspect whether a rebuild is needed without embedding, run:

```powershell
python -m src.ingestion.pipeline --check
```

Use --force to rebuild both sources:

```powershell
python -m src.ingestion.pipeline --force
```

The first index build and later changed-source builds call the Bedrock embedding model. Restart the API after a successful rebuild so it loads the updated index.

### 5. Start the API and UI

```powershell
uvicorn src.main:app --reload --port 8002
```

Open:

- Chat UI: http://127.0.0.1:8002/
- API documentation: http://127.0.0.1:8002/docs
- Liveness: http://127.0.0.1:8002/health/live
- Readiness: http://127.0.0.1:8002/health/ready

The API loads the index during startup. If readiness reports not_ready, check that the pipeline completed and that vector_store/store.index and vector_store/docs.json exist. Also check the API logs for AWS or configuration errors.

## Configuration

Edit .env for local settings. .env is ignored by Git. The main settings are:

| Variable | Default | Purpose |
| --- | --- | --- |
| AWS_REGION | us-east-1 | AWS region for Bedrock |
| BEDROCK_LLM_MODEL_ID | us.anthropic.claude-sonnet-4-5-20250929-v1:0 | Active chat model |
| BEDROCK_EMBED_MODEL_ID | amazon.titan-embed-text-v2:0 | Embeddings used for indexing and search |
| RETRIEVAL_TOP_K | 10 | Candidate results considered during retrieval |
| MAX_EVIDENCE_RESULTS | 5 | Maximum evidence chunks supplied per search |
| MAX_EVIDENCE_CHARS_PER_CHUNK | 1200 | Maximum characters retained from each evidence chunk |
| MAX_TICKET_RECORDS | 5 | Maximum ticket records returned |

Other agent call limits and optional LangSmith tracing settings are listed in .env.example.

### Switching to Groq

Groq is not enabled by changing the model ID alone. To switch providers, add GROQ_API_KEY to your ignored .env, set GROQ_MODEL_ID, and change the model selection in src/services/agent_builder.py: enable its ChatGroq block and disable the ChatBedrockConverse block. The embedding provider remains AWS Bedrock unless the vector indexing and search code is changed as well. Rebuild the index if you change the embedding model.

### LangSmith tracing

Tracing is optional. Set LANGSMITH_TRACING=true and add your LangSmith API key to .env, then restart the backend. Treat traces as potentially sensitive because they can include prompts, retrieved context, and model outputs.

## Project structure

```text
customer-support-copilot/
  src/                    FastAPI backend and Python application code
    api/                  HTTP endpoints and request/response models
    core/                 Settings and SQLite database
    ingestion/            Staging and index-building pipeline
    services/             Agent, retrieval, and support services
    main.py               FastAPI entry point
  ui/                     Browser client (HTML, CSS, JavaScript)
  skills/                 Agent behavior and support policy
  data/                   Local source and generated staging data (ignored)
    raw/                  Add the manual PDF and ticket CSV here
    staging/              Pipeline output
    processed/            Local processed snapshots, if used
  vector_store/            Generated FAISS index (ignored)
  .local_data/             Local SQLite databases (ignored)
  tests/                   Repository tests
  .env.example             Safe configuration template
  .gitignore
  pyproject.toml
  README.md
```

The top-level folders are intentionally separate: src/ contains backend code, ui/ is the replaceable client, skills/ holds the agent policy, and data/ plus vector_store/ hold local inputs and generated artifacts. Moving these folders into src/ is unnecessary and would make the boundaries less clear.

## Data and Git

.gitignore excludes .env files (except .env.example), AWS credential folders, local databases and logs, raw and staged data, processed data, and generated vector-store artifacts. A fresh clone therefore needs its own approved source files and must build its own index before the API can become ready.

Before pushing, review git status and confirm that no credentials, customer data, local databases, or generated indexes are staged. Do not commit secrets or customer support records.

## License

Internal learning and demonstration application. Check company policy before sharing externally.
