# Curriculum Gap Analysis (Atlas)

An AI-powered curriculum analytics application that ingests course materials and target educational standards (**PDF**, **Word `.docx`**, or **pasted text**), retrieves grounded evidence using hybrid dense + sparse RAG (**ChromaDB** + **Okapi BM25** + **RRF** with **AWS Bedrock Amazon Titan Text Embeddings V2**), evaluates standard coverage via a three-agent LangGraph workflow (`Content Mapper`, `Standards Comparator`, `Report Generator`) connected over Model Context Protocol (MCP) using **Google Gemini**, and serves an interactive HTML/CSS/JavaScript web interface backed by **FastAPI**.

---

## 1. Prerequisites & Required Software

- **Python:** **Python 3.11 or higher** (developed and tested on **Python 3.13.14**; required by `PyMuPDF`, `python-docx`, `boto3`, `fastapi`, `chromadb`, `mcp`, and `google-genai`).
- **Git:** To clone the repository.
- **Hardware:** Standard CPU and 4+ GB RAM. No local GPU or local embedding model downloads are required because embeddings run remotely via **AWS Bedrock Runtime**.
- **Network & Cloud Access:**
  - **Google Gemini API** (`GEMINI_API_KEY`) for standard evaluation and report synthesis.
  - **AWS Bedrock Runtime** (`amazon.titan-embed-text-v2:0`, 1024 dimensions) for document and query embeddings.

---

## 2. Step-by-Step Local Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/YogendraSPSM/Curriculum_Gap_Analysis-.git
cd Curriculum_Gap_Analysis-
```

### Step 2: Create and Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once and re-run `.\.venv\Scripts\Activate.ps1`, or use Command Prompt (`.\.venv\Scripts\activate.bat`).

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

Upgrade `pip`, install all dependencies from `requirements.txt`, and verify dependency consistency:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
```

### Step 4: Configure `.env`

Copy `.env.example` to `.env` in the repository root (`.env` is gitignored — never commit real keys or secrets):

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Open `.env` and fill in your **Gemini API key** and **AWS Bedrock** settings:

#### A. Evaluation LLM Configuration (Google Gemini)

```ini
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TEMPERATURE=0.1
GEMINI_MAX_OUTPUT_TOKENS=2048
GEMINI_REQUESTS_PER_MINUTE=10
```

*(NVIDIA NIM is also supported as an optional alternative by setting `LLM_PROVIDER=nvidia` and `NVIDIA_API_KEY`.)*

#### B. AWS Bedrock Embeddings Configuration (Amazon Titan Text Embeddings V2)

Embeddings use **Amazon Titan Text Embeddings V2** (`amazon.titan-embed-text-v2:0`, 1024 dimensions) exclusively:

1. **Local Development (explicit IAM user credentials in `.env`):**
   ```ini
   EMBEDDING_PROVIDER=bedrock
   AWS_ACCESS_KEY_ID=your_aws_access_key_id
   AWS_SECRET_ACCESS_KEY=your_aws_secret_access_key
   AWS_SESSION_TOKEN=
   AWS_DEFAULT_REGION=us-east-1
   BEDROCK_EMBEDDING_MODEL_ID=amazon.titan-embed-text-v2:0
   BEDROCK_EMBEDDING_DIMENSIONS=1024
   BEDROCK_EMBEDDING_NORMALIZE=true
   ```
2. **AWS Deployment (IAM Role on EC2 / ECS / EKS / Lambda):**
   Leave `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN` blank so `boto3` automatically uses the attached IAM role / default credential provider chain:
   ```ini
   EMBEDDING_PROVIDER=bedrock
   AWS_ACCESS_KEY_ID=
   AWS_SECRET_ACCESS_KEY=
   AWS_SESSION_TOKEN=
   AWS_DEFAULT_REGION=us-east-1
   BEDROCK_EMBEDDING_MODEL_ID=amazon.titan-embed-text-v2:0
   BEDROCK_EMBEDDING_DIMENSIONS=1024
   BEDROCK_EMBEDDING_NORMALIZE=true
   ```

> **Important:** Missing AWS credentials, region, or Bedrock model access fail explicitly with a clear error rather than falling back to another embedding model.

---

## 3. AWS & DevOps Deployment Prerequisites

For AWS deployments (EC2, ECS Fargate, EKS, or App Runner), configure:

1. **Bedrock Model Access:** Ensure **Amazon Titan Text Embeddings V2** (`amazon.titan-embed-text-v2:0`) is enabled/accessible in your target AWS region (e.g., `us-east-1`).
2. **Minimum IAM Policy for Runtime Role / User:**
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Effect": "Allow",
         "Action": [
           "bedrock:InvokeModel"
         ],
         "Resource": "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-embed-text-v2:0"
       }
     ]
   }
   ```
   *(Replace `us-east-1` with your deployed `AWS_DEFAULT_REGION`.)*
3. **Environment Variables / Secrets Injection:** Supply `GEMINI_API_KEY` (via AWS Secrets Manager / SSM Parameter Store) and `AWS_DEFAULT_REGION`, `EMBEDDING_PROVIDER=bedrock`, `BEDROCK_EMBEDDING_MODEL_ID=amazon.titan-embed-text-v2:0`, `BEDROCK_EMBEDDING_DIMENSIONS=1024`, `BEDROCK_EMBEDDING_NORMALIZE=true`.
4. **Persistent Storage (`./data/`):** Mount persistent storage (e.g., EBS / EFS) at `./data/` if running stateful single-node deployments so ChromaDB, uploads, and exported reports survive container restarts.
5. **Health Check Endpoint:** Configure load-balancer / container health checks against `GET /health` (returns HTTP `200` with `{"status": "ok", ...}`).

---

## 4. Local Persistent Storage Layout

Runtime folders under `data/` are created automatically by [`config.py`](config.py) on startup and are excluded from Git via `.gitignore`:

- `data/chroma/` — Persistent local ChromaDB vector store (`course_chunks_bedrock_amazon_titan_embed_text_v2_0_1024` collection).
- `data/uploads/` — Validated uploaded course and target standards files (`.pdf`, `.docx`).
- `data/reports/` — Persisted synchronized `.json` and `.csv` gap analysis reports (populates **Load Previous Run** in the UI).
- `data/processed/` — Cached active standards JSON (`active_standards.json`).

---

## 5. Sample PDFs Included in `Inputs/`

Two curated sample pairs are included in `Inputs/` for immediate verification:

| Scenario | Recommended Course ID | Input A — Course Content PDF | Input B — Target Standards PDF |
| :--- | :--- | :--- | :--- |
| **Grade 5 Common Core ELA** | `Grade5-ELA` | `Inputs/Grade_5_ELA_Sample_Curriculum.pdf` | `Inputs/Grade_5_Common_Core_ELA_Target_Standards.pdf` |
| **Grade 5 Math (Maryland MCCRS)** | `Grade5-Math-U1` | `Inputs/Grade 5 CKMathU1_FindingVolume_M.pdf` | `Inputs/Grade 5 MCCRS_Target_Standards_M.pdf` |

---

## 6. Starting FastAPI & Accessing the Application

Start the FastAPI ASGI server with Uvicorn from the repository root (with your virtual environment activated):

**Local Development:**

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

**Production / Container:**

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open your browser to:

- **Web Application (HTML/CSS/JS Frontend):** http://127.0.0.1:8000/
- **Backend Health Check (`GET /health`):** http://127.0.0.1:8000/health
- **Interactive OpenAPI Docs (Swagger UI):** http://127.0.0.1:8000/docs

### Using the Web Interface

1. **Step 1 — Supply Course & Target Standards:** Enter a unique **Course ID** (e.g., `Grade5-ELA`), then select **PDF Upload**, **Word (`.docx`)**, or **Paste Text** independently for **Input A (Existing Course Content)** and **Input B (Target Educational Standards)**.
2. **Step 2 — Run Analysis:** Click **Run Curriculum Gap Analysis** (automatically indexes/parses any unsubmitted inputs first). Execution or retrieval failures appear in a separate failure panel rather than being counted as curriculum gaps.
3. **Step 3 — Review Results:** Inspect **Coverage Matrix**, **Prioritized Gaps**, **Recommendations**, and **Evidence & Provenance** (or reload any past run from **Load Previous Run**).
4. **Step 4 — Export Reports:** Download the synchronized **JSON** and **CSV** reports.

> **Legacy Fallback UI:** The original Streamlit interface remains available via `streamlit run app.py` if needed.

---

## 7. Running Automated Tests

All core verification suites run offline using deterministic mocks and sample PDFs/DOCX/pasted fixtures with **no live AWS or LLM API calls**:

```bash
pytest tests/test_docx_and_pasted_inputs.py tests/test_frontend_serving.py tests/test_fastapi_api.py tests/test_chromadb_migration.py tests/test_bedrock_embeddings.py tests/test_accuracy_remediation.py tests/test_dual_llm_provider.py tests/test_ela_standards_and_rendering.py tests/test_guardrails.py tests/test_phase1.py tests/test_phase4.py tests/test_phase5.py -v
```

Phase 6 remediation unit tests (excluding the local `data/uploads/std_Grade_5_MCCRS.pdf` fixture check when that file is not staged):

```bash
pytest tests/test_phase6_remediation.py -k "not test_maryland_three_page_pdf_evaluates_exactly_four_standards" -v
```

> **Note:** `tests/test_mcp.py` expects pre-seeded local runtime fixtures (`csta_multi_section_course` in `data/chroma` and `data/uploads/csta_grade5_standards.pdf`) and is not part of the clean-repo offline CI suite.

---

## 8. Project Structure

```text
.
├── api/                     # FastAPI application, Pydantic schemas, HTTP routes, static UI serving
├── frontend/                # Vanilla HTML/CSS/JS frontend (index.html, css/, js/)
├── agents/                  # Three-agent LangGraph nodes & Gemini/NVIDIA LLM client
├── rag/                     # PDF/DOCX/text extraction, chunking, Bedrock Titan embeddings, ChromaDB, hybrid retrieval
├── mcp_integration/         # Local STDIO MCP server, client, and read-only evidence tools
├── reporting/               # Synchronized JSON & CSV report exporters
├── services/                # Shared validation, ingestion, standards parsing, and workflow orchestration
├── tests/                   # Automated pytest suites
├── Inputs/                  # Sample course and standards PDFs
├── data/                    # Auto-created local runtime directories (chroma/, uploads/, reports/, processed/)
├── agents_graph.py          # LangGraph workflow definition
├── agent_state.py           # Shared Pydantic state and coverage schemas
├── app.py                   # Legacy Streamlit UI (kept for compatibility)
├── config.py                # Centralized environment, ChromaDB, embedding, and path configuration
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template (safe to commit)
└── .gitignore               # Excludes .env, virtualenvs, caches, data/chroma/, and runtime outputs
```

---

## 9. Troubleshooting Common Setup Errors

| Issue | Cause | Fix |
| :--- | :--- | :--- |
| **`Activate.ps1 cannot be loaded because running scripts is disabled`** (Windows) | PowerShell script execution policy | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, or run `.venv\Scripts\uvicorn.exe ...` directly. |
| **Missing API key / LLM error on analysis run** | `.env` not created or `GEMINI_API_KEY` missing | Copy `.env.example` to `.env`, confirm `LLM_PROVIDER=gemini`, and set `GEMINI_API_KEY`. |
| **Bedrock `NoCredentialsError` / authentication failure** | Missing AWS credentials or region | Set `AWS_DEFAULT_REGION` (e.g., `us-east-1`). Locally, also set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in `.env` (or attach an IAM role on AWS with `bedrock:InvokeModel`). |
| **HTTP 422 on file upload or pasted text** | Empty/whitespace text, corrupt PDF/DOCX, scanned image-only PDF, or unsupported extension | Supply a valid text-extractable `.pdf` or `.docx` file (or non-empty pasted text). |
| **Provider / dimension mismatch error during retrieval** | Querying a legacy or differently dimensioned ChromaDB collection | Re-upload/index the course content using the active Bedrock Titan V2 collection. |
| **Port `8000` already in use** | Another process bound to port `8000` | Start Uvicorn on another port, e.g. `uvicorn api.main:app --port 8080`, and open `http://127.0.0.1:8080/`. |
