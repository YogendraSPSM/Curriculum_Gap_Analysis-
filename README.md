# Atlas — Curriculum Gap Analysis Crew

An autonomous multi-agent curriculum gap analysis application that ingests course materials and educational standards, retrieves evidence using hybrid dense + sparse RAG (`BAAI/bge-m3` + local Qdrant), evaluates standard coverage via a three-agent LangGraph crew (`Content Mapper`, `Standards Comparator`, `Report Generator`) connected over Model Context Protocol (MCP), and produces interactive dashboards along with JSON and CSV reports.

---

## Prerequisites

- **Python:** Python **3.11 or higher** (developed and tested on **Python 3.13.14**; required by `PyMuPDF>=1.24.10`, `torch>=2.5.0`, `streamlit>=1.35.0`, and `google-genai>=3.3.0`)
- **Git** (to clone the repository)
- **Hardware:** 8 GB+ RAM recommended (16 GB preferred if running `BAAI/bge-m3` on CPU). A CUDA GPU is used automatically if available, otherwise CPU inference runs conservatively.
- **API Key:** Valid API key for either **NVIDIA NIM** or **Google Gemini**.
- **First-run Internet Access:** Required to download the `BAAI/bge-m3` embedding model from Hugging Face (cached locally under `~/.cache/huggingface/hub/`) and call your configured LLM API.

---

## Step-by-Step Setup on a New Laptop

### 1. Clone the Repository

```bash
git clone https://github.com/YogendraSPSM/Curriculum_Gap_Analysis-.git
cd Curriculum_Gap_Analysis-
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` first, or use Command Prompt (`.\.venv\Scripts\activate.bat`).

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

Upgrade `pip` and install all packages from `requirements.txt`:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** Installing `torch`, `transformers`, and `FlagEmbedding` downloads large deep-learning packages (~2+ GB depending on platform).

### 4. Configure Environment Variables (`.env`)

Copy `.env.example` to `.env` in the project root:

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Open `.env` and choose your active provider (`nvidia` or `gemini`) and fill in the matching API key:

```ini
# Active LLM provider: gemini or nvidia
LLM_PROVIDER=nvidia

# Option A: Google Gemini Configuration
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.8-flash
GEMINI_TEMPERATURE=0.1
GEMINI_MAX_OUTPUT_TOKENS=2048
# Optional rate limit (defaults to 10 requests/minute if omitted)
# GEMINI_REQUESTS_PER_MINUTE=10

# Option B: NVIDIA NIM / OpenAI-Compatible Endpoint Configuration
NVIDIA_API_KEY=your_nvidia_api_key_here
NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_TEMPERATURE=0.1
NVIDIA_MAX_TOKENS=2048
```

> Never commit your `.env` file. `.gitignore` already excludes `.env` while keeping `.env.example`.

### 5. Verify Runtime Directories

The repository includes the required runtime folder placeholders under `data/`:

- `data/uploads/` — Stores PDFs uploaded through the Streamlit UI
- `data/reports/` — Stores exported JSON and CSV gap analysis reports
- `data/processed/` — Stores parsed active standards cache (`active_standards.json`)
- `data/qdrant/` — Local Qdrant vector database storage

Even if deleted, `config.py` automatically creates all four directories (`mkdir(parents=True, exist_ok=True)`) whenever the application starts.

### 6. Start the Application

```bash
streamlit run app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) and open the web interface in your browser.

---

## Sample Input Files (`Inputs/`) & How to Run an Analysis

Curated sample PDFs are included in `Inputs/` so you can test the application immediately without external files:

| Sample Scenario | Course Identifier | Input A — Existing Course Content | Input B — Target Standards Framework |
| :--- | :--- | :--- | :--- |
| **Grade 5 Common Core ELA** | `Grade5-ELA` | `Inputs/Grade_5_ELA_Sample_Curriculum.pdf` | `Inputs/Grade_5_Common_Core_ELA_Target_Standards.pdf` |
| **Grade 5 Math (Maryland MCCRS)** | `Grade5-Math-U1` | `Inputs/Grade 5 CKMathU1_FindingVolume_M.pdf` | `Inputs/Grade 5 MCCRS_Target_Standards_M.pdf` |

### Running in the UI

1. Enter a **Course Identifier** (for example, `Grade5-ELA` or `Grade5-Math-U1`).
2. Under **1. Existing Course Content**, upload the Input A PDF (or switch to **Paste Course Content / Syllabus** and paste text).
3. Under **2. Target Standards Framework**, upload the Input B PDF (or switch to **Paste Standards Records** and paste text).
4. Click **Run Curriculum Gap Analysis**.
   - On the first run, loading `BAAI/bge-m3` into memory on CPU can take 1–3 minutes. Subsequent runs in the same Streamlit session reuse the cached model.
5. Explore the four result tabs (**Coverage Matrix**, **Prioritized Gaps**, **Recommendations**, **Evidence & Provenance**) and download the synchronized **JSON** or **CSV** reports (saved in `data/reports/`).

---

## Project Structure

```text
.
├── app.py                  # Streamlit frontend application
├── agents_graph.py         # LangGraph multi-agent orchestration graph
├── agent_state.py          # Shared Pydantic & TypedDict state schemas
├── config.py               # Central paths, Qdrant, BGE-M3, guardrail & LLM config
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── agents/                 # Three-agent crew & dual LLM client (Gemini / NVIDIA)
├── rag/                    # PDF extraction, chunking, BGE-M3 embeddings, Qdrant, parsers
├── mcp_integration/        # Local STDIO MCP server, client, and read-only tools
├── reporting/              # Synchronized JSON & CSV report exporter
├── tests/                  # Automated pytest suite
├── Inputs/                 # Curated sample course and standards PDFs
└── data/                   # Runtime folders (auto-created by config.py)
    ├── uploads/
    ├── reports/
    ├── processed/
    └── qdrant/
```

---

## Running Tests

Run the offline/unit verification suites (no live LLM API calls required):

```bash
pytest tests/test_dual_llm_provider.py tests/test_guardrails.py tests/test_phase4.py tests/test_phase5.py tests/test_phase1.py -v
```

> **Note:** A few integration tests (`test_mcp.py`, `test_maryland_three_page_pdf_evaluates_exactly_four_standards` in `test_phase6_remediation.py`, and `TestELAStandardsParsing` in `test_ela_standards_and_rendering.py`) expect specific PDFs in `data/uploads/` (such as `csta_grade5_standards.pdf`, `std_Grade_5_MCCRS.pdf`, or `std_Grade_5_Common_Core_ELA_Target_Standards.pdf`) and/or a pre-indexed Qdrant course collection. Those runtime files are intentionally excluded from Git; upload or copy the corresponding PDFs into `data/uploads/` if you wish to run those local integration checks.
