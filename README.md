# Customer Support Copilot

A customer support chat application with a browser-based UI, a FastAPI backend, a LangGraph agent, and hybrid retrieval over a product manual and historical support tickets.

## End-to-end architecture

This diagram follows source data through indexing, then shows how one user question is routed, searched, answered, and saved. The browser talks to FastAPI; it never calls the model or search tools directly.

```mermaid
flowchart TD
  subgraph PREP["1. Prepare local knowledge"]
    direction LR
    MANUAL["Cisco ASR 903 manual PDF"] --> EXTRACT["Extract text and split into page-aware chunks"]
    TICKETS["Kaggle ticket CSV"] --> NORMALIZE["Validate columns and prepare ticket records"]
    EXTRACT --> STAGED["Staged records and source manifest"]
    NORMALIZE --> STAGED
    STAGED --> EMBED["Bedrock Titan creates document embeddings"]
    EMBED --> FILES["Local FAISS index, docs.json, and embeddings.npy"]
  end

  subgraph STARTUP["2. FastAPI starts"]
    direction LR
    FILES --> LOAD["Load FAISS index and document records"]
    LOAD --> FAISS["FAISS semantic index"]
    LOAD --> BM25["Build BM25 keyword index in memory"]
    SKILL["support-resolution/SKILL.md"] --> POLICY["Load support policy at startup"]
  end

  USER["User asks a question"] --> UI["Browser chat UI"]
  UI --> API["FastAPI message endpoint"]
  API --> CHECK["Validate conversation and save user message"]
  CHECK --> REQUEST["Support service adds response style and pins skill"]
  POLICY --> REQUEST
  REQUEST --> ORCH["Support orchestrator routes the question"]

  ORCH -->|"call model"| CHAT["Bedrock Claude Sonnet 4.5"]
  CHAT -->|"model response"| ORCH
  CHECKPOINT[("SQLite LangGraph checkpoint<br/>conversation state")]
  ORCH -->|"save thread state"| CHECKPOINT
  CHECKPOINT -->|"restore thread state"| ORCH

  ORCH -->|"Exact ticket ID"| LOOKUP["lookup_ticket_details tool"]
  LOOKUP --> EXACT["Direct match in indexed ticket records<br/>No embedding or BM25"]
  EXACT --> ORCH
  EXACT -. save citation details .-> APPDB

  ORCH -->|"Delegate with task tool"| TASK["Choose specialist agent"]
  TASK --> MANUAL_AGENT["manual_troubleshooter"]
  TASK --> TICKET_AGENT["similar_ticket_analyst"]
  TASK --> GENERAL_AGENT["general-purpose agent<br/>No retrieval tools"]
  MANUAL_AGENT -->|"call model"| CHAT
  CHAT -->|"model response"| MANUAL_AGENT
  TICKET_AGENT -->|"call model"| CHAT
  CHAT -->|"model response"| TICKET_AGENT
  GENERAL_AGENT -->|"call model"| CHAT
  CHAT -->|"model response"| GENERAL_AGENT

  MANUAL_AGENT --> MANUAL_TOOL["search_manual_evidence tool"]
  TICKET_AGENT --> TICKET_TOOL["search_similar_tickets tool"]
  MANUAL_TOOL --> HYBRID["Hybrid retrieval filters to manual or tickets"]
  TICKET_TOOL --> HYBRID
  HYBRID -->|"Embed query"| QUERY["Bedrock Titan query embedding"]
  QUERY --> FAISS
  HYBRID --> BM25
  FAISS --> FUSION["Reciprocal Rank Fusion combines rankings"]
  BM25 --> FUSION
  FUSION --> EVIDENCE["Return up to 5 chunks<br/>up to 1,200 characters per chunk"]
  EVIDENCE --> RESULT["Return evidence to the calling agent"]
  RESULT --> MANUAL_AGENT
  RESULT --> TICKET_AGENT

  GENERAL_AGENT -->|"Reasoning on provided information"| ORCH
  MANUAL_AGENT -->|"Manual findings"| ORCH
  TICKET_AGENT -->|"Candidate ticket matches"| ORCH
  ORCH -->|"Needs more details"| CLARIFY["Ask a focused follow-up question"]
  CLARIFY --> ANSWER
  ORCH -->|"No search needed"| ANSWER
  ORCH --> ANSWER["Orchestrator prepares grounded answer"]
  ANSWER --> FINISH["Support service collects citations and saves response"]
  EVIDENCE -. save citation details .-> APPDB[("SQLite application database<br/>conversations, messages, citations")]
  CHECK -->|"save user message"| APPDB
  APPDB -->|"retrieve citations for this request"| FINISH
  FINISH --> COMPLETE["Send completed event with answer and citations"]
  API -. send processing status while agent works .-> UI
  COMPLETE --> UI
  UI --> TYPEWRITER["Display answer, citations, and typewriter effect"]
  TYPEWRITER --> CUSTOMER["User reads the response"]

  LIMITS["Middleware limits model/tool calls and summarizes long context"]
  LIMITS -.-> ORCH
  LIMITS -.-> MANUAL_AGENT
  LIMITS -.-> TICKET_AGENT
  LIMITS -.-> GENERAL_AGENT
```

The active chat model is AWS Bedrock Claude Sonnet 4.5. AWS Bedrock Titan creates document embeddings during indexing and query embeddings during search. FAISS finds passages with related meaning; BM25 helps match exact words and technical identifiers. Reciprocal Rank Fusion combines both rankings.

### What happens when someone asks a question

1. The browser sends the question to FastAPI and receives a processing status.
2. The backend adds the chosen response style and support policy, then resumes that conversation's saved agent state.
3. The orchestrator routes the request. It can look up an exact ticket ID itself, delegate a manual search, delegate a ticket-history search, or use the general-purpose agent to reason about information already provided.
4. Search tools return selected evidence and record citation details. They do not send the entire manual or ticket dataset to the model.
5. The orchestrator writes the answer. The backend saves it with citations and sends the completed result to the browser.

The API sends a status event and then the completed answer; it does not stream model tokens as they are generated. The browser animates the completed answer with its typewriter effect.

## Features

- **Answers based on the manual:** A specialist searches the indexed Cisco guide and returns relevant passages with page or section citations. Product instructions must be supported by retrieved manual text.
- **Ticket search without an ID:** The ticket analyst searches staged ticket history by description, subject, product, or symptoms. Matches are shown as candidates for the user to confirm.
- **Exact ticket lookup:** If the user provides an ID, the app checks indexed ticket records for that exact ID. This path does not use semantic search.
- **Hybrid search:** FAISS finds related meaning; BM25 matches words and technical identifiers. The app combines their rankings to find useful evidence.
- **Local knowledge pipeline:** The pipeline stages the PDF and CSV, builds the local search index, and skips unchanged sources on later runs.
- **Specialist agents:** The orchestrator can delegate to a manual troubleshooter, ticket analyst, or general-purpose agent. Only the manual and ticket specialists have retrieval tools.
- **Source citations:** Answers can include the supporting manual passage or ticket record with a short excerpt.
- **Saved conversations:** Users can create, search, switch between, and delete conversations. A new conversation appears in the sidebar after its first message. Messages and citations are kept in local SQLite databases.
- **Response styles:** Choose clear and concise, step by step, or more technical.
- **Bounded agent runs:** Per-request model and tool limits control agent work; context summarization helps manage long conversations. These are not an HTTP rate limiter.
- **Status and typewriter display:** FastAPI sends a processing status and then the completed answer with citations. The browser animates the finished answer.
- **Tracing and health checks:** Optional LangSmith tracing helps inspect agent and retrieval activity. Liveness and readiness endpoints report API and index status.
- **Browser conveniences:** The responsive UI supports mobile navigation, light and dark themes, searchable conversations, and formatted answers.

Ticket searches use a local snapshot, not a live ticketing system. The browser communicates through the API, so a different client can replace the current UI without moving model or retrieval code into it.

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

- Cisco ASR 903 and ASR 903U Hardware Installation Guide: [Cisco documentation page](https://www.cisco.com/c/en/us/td/docs/wireless/asr_900/hardware/installation/b-asr903u-hig/overview.html) or [Cisco PDF](https://www.cisco.com/c/en/us/td/docs/wireless/asr_900/hardware/installation/b-asr903u-hig.pdf). Save the PDF as `data/raw/cisco_asr903_manual.pdf`.
- Customer Support Ticket Dataset: [Kaggle dataset page](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset). Check the dataset's license, download and extract its CSV, then save it as `data/raw/tickets_sample.csv`.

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
