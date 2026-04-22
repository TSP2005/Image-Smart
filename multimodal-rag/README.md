# 🔍 Multimodal RAG System

A production-ready multimodal RAG (Retrieval-Augmented Generation) system with **3-layer compression + reasoning architecture** for accurate image analysis and retrieval, featuring automatic KNN-based image categorization into albums.

## ✨ Key Features

- **🔤 Advanced OCR** — Multi-angle (0°, 90°, 180°, 270°) + multi-channel (gray, red, blue, yellow) text extraction with timeout handling
- **👁️ Vision Understanding** — Groq LLaMA 4 Scout for detailed image descriptions
- **📝 Dual Summarization** — Structured JSON + compressed summaries for token efficiency
- **🎯 Intent-Based Retrieval** — Adaptive retrieval strategy based on query type (Count / Text / Contextual / Search)
- **� Semantic Search** — Confidence-filtered gallery view with similarity score badges
- **🗂️ KNN Auto-Categorization** — Images automatically classified into albums (Bills, IDs, Certificates, People, etc.) using K-Nearest Neighbours; results stored persistently in ChromaDB
- **📊 Database Gallery** — Visual gallery of all uploaded images with timestamps and management controls
- **💬 Chatbot** — Full conversation history with image-aware responses
- **💡 Token-Efficient Context** — Up to 4000 tokens for full-database count/aggregate queries

---

## 🏗️ Architecture Overview

```
Upload Image
    ↓
Multi-Angle + Multi-Channel OCR (Tesseract, timeout-safe)
    ↓
Groq Vision Description (LLaMA 4 Scout)
    ↓
LLM Structured Summary (JSON)  +  LLM Compressed Summary (150-250 tokens)
    ↓
Generate Embedding (all-MiniLM-L6-v2)
    ↓
Store in ChromaDB:
  - Raw OCR text          - Structured JSON
  - Raw description       - Compressed summary
  - Embedding vector      - Timestamp
  - KNN Category + Confidence (persisted immediately after upload)

User Query → Intent Classifier
    ↓
Hybrid Retrieval Strategy:
  - Count queries   → Retrieve ALL images (full dataset scan)
  - Text queries    → Raw OCR focus
  - Contextual      → Compressed summary
  - Semantic search → Top-K by embedding similarity
    ↓
Token-Efficient Context Builder → Groq LLM → Response
```

---

## 📦 Installation

### Prerequisites

- **Python 3.9+**
- **Tesseract OCR** (system binary)
- **Groq API Key** (free tier at [console.groq.com](https://console.groq.com))

### Step 1: Install Tesseract OCR


### Step 2: Set Up Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

Key packages: `streamlit`, `groq`, `chromadb`, `sentence-transformers`, `scikit-learn`, `pytesseract`, `opencv-python`, `pillow`, `tiktoken`

### Step 4: Configure Environment

Create `.env` with your Groq API key:
```
GROQ_API_KEY=your_api_key_here
```

---

## 🚀 Usage

### Start the Application

```bash
# Activate your venv first, then:
streamlit run app.py
```

Opens at `http://localhost:8501`

### Interface Pages

#### 📤 Upload Image
- Upload PNG, JPG, JPEG, WebP, or BMP files
- Runs 5-step pipeline: OCR → Vision → Summarize → Embed → Store
- **KNN category is assigned and saved immediately** (shown on upload confirmation)
- Processing: ~10–30 seconds per image

#### 🔎 Semantic Search
- Type any natural-language query
- **Confidence threshold slider** (0–100%) filters results by similarity
- Results shown in 3-column gallery with colour-coded confidence badges:
  - 🟢 High (≥70%) · 🟠 Medium · 🔴 Low
- Expandable details: Summary, OCR Text, Structured JSON

#### 💬 Chatbot
- Conversational interface with full message history
- Query-type-aware responses:

  | Query | Strategy |
  |---|---|
  | "How many people?" | Scans **all** images in DB |
  | "What text is visible?" | Uses raw OCR |
  | "Describe the scene" | Uses compressed summary |
  | "Find invoices" | Semantic embedding search |

#### 📊 Database
- Gallery view of all stored images sorted by upload time
- Relative timestamps ("2 min ago", "yesterday")
- Per-image: copy ID, view details, delete

#### 🗂️ Albums
- Images automatically grouped into categories using **KNN (k=3, cosine distance)**
- Categories:

  | Album | Examples |
  |---|---|
  | 🪪 ID Cards | Employee IDs, badges |
  | 📄 Bills & Receipts | Invoices, utility bills |
  | 📜 Certificates | Awards, diplomas |
  | 📝 Notes & Documents | Handwritten notes, forms |
  | 📊 Charts & Graphs | Data visualizations |
  | 👥 People | Portraits, group photos |
  | 🐾 Animals | Pets, wildlife |
  | 🌿 Nature & Outdoors | Landscapes, parks |
  | 🏢 Places & Buildings | Offices, streets |
  | 📱 Screenshots & UI | App screenshots |
  | 🖼️ Other | Everything else |

- **Persistent categories** — KNN runs once per image (on upload), result stored in ChromaDB metadata. Albums page loads instantly from stored metadata, no recompute on each visit.
- **🔄 Re-categorize** button — only reclassifies images missing a stored category
- Per-image confidence badges: 🟢 ≥70% · 🟡 40–70% · 🟠 <40%

---

## 🧠 How It Works

### 3-Layer Compression

| Layer | Content | Used For |
|---|---|---|
| Raw | OCR text + full vision description | Text-specific queries |
| Structured | JSON: key_objects, people_count, visible_text_summary, scene_context, important_numbers, important_entities | Count / factual queries |
| Compressed | 150–250 token summary | Semantic search + contextual queries |

### KNN Categorization

Uses **prototype-based KNN**:
1. 11 category text prototypes are embedded at startup using the same `all-MiniLM-L6-v2` model
2. A `KNeighborsClassifier` (k=3, cosine distance, distance-weighted) is fitted on these prototypes
3. Each uploaded image's embedding is classified against the prototypes
4. Category + confidence are **saved in ChromaDB metadata** — never recomputed on load

### Count / Aggregate Queries

When the chatbot detects count-type questions ("how many…", "total…"):
- Fetches **all** images from the database (not just top-K)
- Builds a compact context (ID + people count + key objects + short summary per image)
- Sends full dataset context to LLM for accurate counting (up to 4000 tokens)

---

## 📁 Project Structure

```
multimodal-rag/
│
├── src/
│   ├── __init__.py
│   ├── ocr.py                    # Multi-angle + multi-channel OCR with timeout
│   ├── vision.py                 # Groq Vision API (LLaMA 4 Scout)
│   ├── summarizer.py             # Dual summarization (structured + compressed)
│   ├── embeddings.py             # Sentence-transformers embeddings
│   ├── database.py               # ChromaDB operations + category persistence
│   ├── categorizer.py            # KNN image categorizer (11 categories)
│   ├── intent_classifier.py      # Query type detection
│   ├── retriever.py              # Hybrid retrieval (semantic + full-scan)
│   └── rag.py                    # Main pipeline orchestrator
│
├── config.py                     # Models, paths, prompts, token limits
├── app.py                        # Streamlit UI (5 pages)
├── requirements.txt              # Python dependencies
├── .env                          # API keys (not in git)
├── README.md                     # This file
│
└── data/                         # Auto-created at runtime
    ├── chromadb/                 # Vector + metadata store
    ├── images/                   # Uploaded image files
    └── logs/                     # Application logs
```

---

## 🔧 Configuration (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `GROQ_VISION_MODEL` | `meta-llama/llama-4-scout-17b-16e-instruct` | Vision model |
| `GROQ_CHAT_MODEL` | `llama-3.3-70b-versatile` | Chat + summarization model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local CPU embedding model |
| `MAX_CONTEXT_TOKENS` | `4000` | Max tokens sent to LLM per query |
| `CHROMA_DB_PATH` | `data/chromadb` | ChromaDB storage path |
| `COLLECTION_NAME` | `multimodal_images` | ChromaDB collection |
| `TESSERACT_CMD` | Windows path | Tesseract binary path |

---

## 📝 API Models

| Role | Model | Provider |
|---|---|---|
| Vision | `meta-llama/llama-4-scout-17b-16e-instruct` | Groq |
| Chat / Summarization | `llama-3.3-70b-versatile` | Groq |
| Embeddings | `all-MiniLM-L6-v2` (384-dim) | Local (sentence-transformers) |

---

## 🧪 Testing Components

```bash
python src/ocr.py              # OCR pipeline
python src/vision.py           # Groq Vision
python src/summarizer.py       # Dual summarization
python src/embeddings.py       # Embedding generation
python src/database.py         # ChromaDB operations
python src/categorizer.py      # KNN categorizer
python src/intent_classifier.py  # Query classification
```

---

## � Performance

| Operation | Typical Time |
|---|---|
| Image upload + processing | 10–30 seconds |
| KNN categorization (per image) | < 1 second |
| Albums page load (cached) | Instant |
| Semantic search query | 2–5 seconds |
| Count query (all images) | 3–8 seconds |
| Memory footprint | ~2–4 GB RAM |

---

## � Troubleshooting

**Database shows 0 images / Albums empty**
- Make sure Streamlit is launched from inside the correct virtual environment (the one with ChromaDB installed)
- Confirm `CHROMA_DB_PATH` in `config.py` matches the folder containing your ChromaDB data

**Tesseract not found**
- Windows: set the full path in `config.py` → `TESSERACT_CMD`
- macOS/Linux: install via package manager

**GROQ_API_KEY error**
- Create `.env` file with `GROQ_API_KEY=your_key`
- Get a free key from [console.groq.com](https://console.groq.com)

**ChromaDB error / collection corrupt**
- Delete `data/chromadb/` folder and restart — images will need to be re-uploaded

**First run is slow**
- `all-MiniLM-L6-v2` model downloads once (~90 MB); subsequent runs use the cache

---

## 🔒 Security

- Never commit `.env` to version control
- Images are stored locally — nothing is uploaded to the cloud
- Groq API key should be kept private

---

## 📄 License

Provided as-is for educational and production use.

---

**Built with ❤️ using Groq, ChromaDB, Streamlit, and scikit-learn**
