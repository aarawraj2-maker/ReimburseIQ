# ReimburseIQ — Cost-Governed RAG & Shadow FinOps Engine

**CODERED'26 — Track: GALENT / PS 01 — Team: SUPACODERS**

ReimburseIQ is a cost-governed, RAG-based AI HR assistant for employee reimbursements. Every employee query is routed to the cheapest execution tier that can answer it accurately, shadow compute costs are tracked per stage in SQLite in INR, and every response ships with an itemized **Cost Receipt** comparing actual spend against a Naive RAG Baseline.

---

## Architecture Overview

### 5-Tier Cost Cascade
1. **Tier 0 — Semantic Cache (~₹0):** Slot-gated cosine similarity cache (`SQLite` + `BAAI/bge-small-en-v1.5`). Reuses a cached answer only when similarity exceeds `CACHE_SIMILARITY_THRESHOLD` (`0.88`) **and** extracted slots (`grade`, `city`, `city_tier`, `trip_type`, `expense_type`) match.
2. **Tier 1 — JSON Rules Engine (~₹0):** Policy-as-data (`data/policy/policy_rules.json`). Computes deterministic limits, deadlines, and exclusions with zero LLM tokens, and asks only for missing slots in multi-turn conversations.
3. **Tier 2 — Small LLM + Lean Hybrid RAG (~₹0.02/query):** Reciprocal Rank Fusion (RRF) over `rank_bm25` + `ChromaDB` (`BAAI/bge-small-en-v1.5`, top-4 chunks) + compact structured slot memory.
4. **Tier 3 — Large LLM Escalation (~₹0.50/query):** Triggered only when Tier 2 3-signal confidence (`retrieval + citation + self-check`) falls below `TIER2_CONFIDENCE_THRESHOLD` (`0.72`).
5. **Tier 4 — Honest HR Fallback (₹0):** Safe decline + escalation to `hr-reimbursements@company.com` for out-of-scope queries or post-Tier-3 confidence below `TIER3_CONFIDENCE_THRESHOLD` (`0.50`).

### 8-Stage Pipeline
1. **User Query** (`conversation_id`, `cost_optimization_enabled`)
2. **PII Masker + Slot Extraction** (masks Aadhaar, PAN, Employee IDs, emails, phones; updates SQLite slot memory; fast scope check)
3. **Semantic Cache** (Tier 0 slot-gated lookup)
4. **JSON Rules Engine** (Tier 1 exact rule / clarification)
5. **Hybrid Retrieval** (`rank_bm25` + `ChromaDB` via RRF)
6. **Gated Rerank** (`FlashRank` `ms-marco-MiniLM-L-12-v2`, runs only when `top1 - top2 < RERANK_AMBIGUITY_MARGIN`)
7. **LLM Tier 2 → Tier 3 Escalation** (free-tier Gemini → Groq → OpenAI-compatible fallback via `tenacity`)
8. **Answer + Cost Receipt** (policy citations + itemized INR receipt + `"What it didn't cost"` + SQLite ledger write)

---

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Add your free-tier GEMINI_API_KEY and/or GROQ_API_KEY in .env
```

### 3. Verify Keys, Policy Consistency & Ingest Policy
```bash
python -m scripts.probe_keys
python -m scripts.check_consistency
python -m scripts.ingest_policy
```

### 4. Run Backend API & Streamlit Demo UI
```bash
# Terminal 1: FastAPI server
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: Streamlit UI
streamlit run ui/app.py
```

### 5. Run Evaluation Suite & Tests
```bash
pytest -v
python -m eval.run_benchmark          # or --mock-llm for offline dry-run
python -m eval.run_ablation           # or --mock-llm
python -m eval.run_ragas              # or --mock-llm
python -m eval.plot_results
```
