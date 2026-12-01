<div align="center">

# Review-to-Ranking Decision Engine

### Applied NLP & Multi-Criteria Decision Optimization: **LDA + TextRank Graph Mining + Word2Vec/SBERT + Sentiment-Aware SWARA–TOPSIS**

[![Live Demo](https://img.shields.io/badge/Live_Deployment-Render-46E3B7?style=flat&logo=render&logoColor=white)](https://review-ranking-frontend.onrender.com/)
[![Research Report](https://img.shields.io/badge/Research_Report-PDF_&_Docs-2B579A?style=flat&logo=googlescholar&logoColor=white)](./docs/Research_Report.pdf)
[![Project Resources](https://img.shields.io/badge/Google_Drive-Project_Resources-4285F4?style=flat&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1uRjvpvdad97Az9b_iSlJ3wZ6OCuDfDge)
[![Video Walkthrough](https://img.shields.io/badge/Demo-Watch_Walkthrough-FF0000?style=flat&logo=youtube&logoColor=white)](https://youtu.be/sRNtAIiSC5g?si=MHuQ6_-krCbF-xJ6)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![NetworkX](https://img.shields.io/badge/NetworkX-TextRank_Graph-4B8BBE?logo=python&logoColor=white)](https://networkx.org/)
[![Gensim](https://img.shields.io/badge/Gensim-LDA_&_Word2Vec-FF6F00?logo=python&logoColor=white)](https://radimrehurek.com/gensim/)
[![SBERT](https://img.shields.io/badge/Sentence_Transformers-SBERT-FFD21E?logo=huggingface&logoColor=black)](https://www.sbert.net/)
[![SciPy](https://img.shields.io/badge/SciPy-TOPSIS_&_Spearman-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**10,000+ Filtered E-Commerce Reviews -> LDA & TextRank Graph -> Word2Vec/SBERT + Sentiment Weighting -> SWARA–TOPSIS Ranker -> Deviation (D̄) & Spearman (ρ) Validation**

<h4>
  <a href="https://review-ranking-frontend.onrender.com/">View Live Deployment</a>
  <span> · </span>
  <a href="./docs/Research_Report.pdf">📄 Read Research Report</a>
  <span> · </span>
  <a href="https://drive.google.com/drive/folders/1uRjvpvdad97Az9b_iSlJ3wZ6OCuDfDge">📂 Project Resources (Drive)</a>
  <span> · </span>
  <a href="https://youtu.be/sRNtAIiSC5g?si=MHuQ6_-krCbF-xJ6">🎬 Watch Demo</a>
  <span> · </span>
  <a href="#quick-start-local">Quick Start</a>
  <span> · </span>
  <a href="#architecture">Architecture</a>
</h4>

</div>

---

An end-to-end **NLP and Multi-Criteria Decision-Making (MCDM)** platform reproducing and extending Zhang & Song (*Expert Systems With Applications*, 2024) to automate product improvement prioritization from unstructured consumer big data. It decouples a modular **Python (FastAPI) NLP & Optimization Engine** from an interactive **Streamlit Analytics Dashboard**, replacing static frequency heuristics with **graph-based TextRank**, **200d Word2Vec / SBERT semantic similarity**, **aspect-level sentiment polarity**, and **Euclidean TOPSIS ranking**.

## Table of Contents
1. [The Research Problem & Solution](#the-research-problem--solution)
2. [Features & Report Mapping](#features--report-mapping)
3. [Architecture](#architecture)
4. [Experiment & Pipeline Lifecycle](#experiment--pipeline-lifecycle)
5. [Experimental Benchmarks & Ablation Study](#experimental-benchmarks--ablation-study)
6. [Research Report & Documentation Artifacts](#research-report--documentation-artifacts)
7. [Tech Stack](#tech-stack)
8. [Project Structure](#project-structure)
9. [Quick Start (Local)](#quick-start-local)
10. [Key API Endpoints](#key-api-endpoints)
11. [Mathematical Formulation](#mathematical-formulation)
12. [Environment Variables](#environment-variables)
13. [Roadmap](#roadmap)
14. [Troubleshooting](#troubleshooting)
15. [Contributing & License](#contributing--license)

---

## The Research Problem & Solution

> **The Problem:** Traditional product improvement relies heavily on small expert panels (intuitive ranking or subjective SWARA weighting), which often over-index on technical specs while missing real end-user pain points. Conversely, standard review mining relies on TF-IDF word frequencies that ignore semantic context, suffer from dimensionality issues, and omit consumer sentiment polarity.

**The Hybrid NLP + MCDM Solution:**
1. **Noise Filtering & Topic Discovery (`LDA + TextRank`):** Cleans 10,000+ raw e-commerce reviews (removing default praise, single-word repetitions, and ultra-short comments), discovers latent criteria via **LDA**, and extracts context-aware key factor weights using a co-occurrence **TextRank** graph.
2. **Semantic & Sentiment Weighting (`Word2Vec / SBERT`):** Maps extracted key factors onto product evaluation criteria using **200d Word2Vec** and **Sentence-BERT (SBERT)** cosine similarity, extended with **aspect-level sentiment polarity** to amplify complaint-heavy criteria.
3. **Objective Ranking & Validation (`SWARA–TOPSIS`):** Ranks competing product alternatives via Euclidean closeness to Positive/Negative Ideal Solutions (**TOPSIS**) and quantifies ranking discrimination and stability using **Deviation Analysis** ($\bar{D}$) and **Spearman Rank Correlation** ($\rho$).

---

## Features & Report Mapping

| Feature | Description | Report Reference |
|---|---|---|
| **Review Ingestion & Cleaner** | Filters invalid, repetitive, and $< 5$-char reviews across 10,000+ e-commerce comments | [`Design_Doc.pdf §2`](./docs/Design_Doc.pdf) |
| **LDA Topic Modeling** | Unsupervised Dirichlet topic extraction grouping consumer vocabulary into evaluation criteria | [`Research_Report.pdf §3.1`](./docs/Research_Report.pdf) |
| **TextRank Co-occurrence Graph** | PageRank-based word network ($d = 0.85$) capturing contextual key-factor importance | [`Design_Doc.pdf §3.2`](./docs/Design_Doc.pdf) |
| **Word2Vec & SBERT Similarity** | Maps top $k$ key factors to criteria via 200d Word2Vec and contextual SBERT cosine similarity | [`Research_Report.pdf §3.3`](./docs/Research_Report.pdf) |
| **Sentiment Polarity Extension** | Modulates factor weights by aspect-level complaint polarity (resolving paper limitation) | [`Research_Report.pdf §4.2`](./docs/Research_Report.pdf) |
| **SWARA & TOPSIS Ranker** | Computes subjective expert weights (SWARA) vs. review-driven weights via Euclidean TOPSIS | [`Design_Doc.pdf §3.4`](./docs/Design_Doc.pdf) |
| **Statistical Validation** | Automated Deviation ($\bar{D}$) charts and Spearman rank correlation ($\rho$) heatmaps | [`Research_Report.pdf §5`](./docs/Research_Report.pdf) |
| **Streamlit Analytics UI** | Interactive dashboard to upload review CSVs, run ablations, and inspect rank flips | [`Work_Demo.mp4`](https://youtu.be/sRNtAIiSC5g?si=MHuQ6_-krCbF-xJ6) |

---

## Architecture

```mermaid
flowchart TD
    CSV["Raw E-Commerce Reviews<br/>(10,000+ Filtered Comments)"] --> CLEAN["Data Preprocessing<br/>Stopwords, Noise & Length Filter"]

    CLEAN --> LDA["LDA Topic Modeling<br/>Evaluation Criteria Extraction"]
    CLEAN --> TR["NetworkX TextRank Graph<br/>Top-K Key Factors & Weights"]

    LDA --> SIM["Semantic Similarity Engine<br/>200d Word2Vec / SBERT Cosine Sim"]
    TR --> SIM
    CLEAN --> SENT["Aspect Sentiment Module<br/>Polarity Weight Modulation"]
    SENT --> SIM

    SIM --> TOPSIS["TOPSIS Multi-Criteria Ranker<br/>PIS / NIS Euclidean Closeness"]
    SWARA["Expert Panel Baseline<br/>SWARA Subjective Weights"] --> TOPSIS

    TOPSIS --> EVAL["Statistical Validation<br/>Deviation (D̄) & Spearman (ρ)"]
    EVAL --> API["FastAPI Service (Python 3.11)<br/>REST Endpoints & Ablation Runner"]
    API <--> ST["Streamlit Dashboard (UI)<br/>Weight Sliders, Charts & Exports"]
```

<details>
<summary>ASCII version</summary>

```text
          ┌──────────────────────────────────────────────────────────┐
          │            Streamlit Analytics Dashboard (UI)            │
          │     CSV Upload · Baseline Comparison · Deviation Plots   │
          └────────────────────────────┬─────────────────────────────┘
                                       │ REST / JSON
          ┌────────────────────────────▼─────────────────────────────┐
          │              FastAPI NLP & Optimization API              │
          │         /analyze · /compare-baselines · /health          │
          └──────┬─────────────────────┬──────────────────────┬──────┘
                 │                     │                      │
         Text Mining Layer      Semantic Layer         Decision Layer
                 │                     │                      │
          ┌──────▼──────┐   ┌──────────▼───────────┐   ┌──────▼──────┐
          │ LDA Topics  │   │  200d Word2Vec /     │   │   SWARA &   │
          │  TextRank   ├──►│  SBERT Cosine Sim +  ├──►│   TOPSIS    │
          │   Graph     │   │  Aspect Sentiment    │   │   Ranker    │
          └─────────────┘   └──────────────────────┘   └──────┬──────┘
                                                              │
                                                       ┌──────▼──────┐
                                                       │ Deviation & │
                                                       │ Spearman ρ  │
                                                       └─────────────┘
```
</details>

---

## Experiment & Pipeline Lifecycle

```mermaid
sequenceDiagram
    autonumber
    actor U as User / Researcher
    participant ST as Streamlit Dashboard
    participant API as FastAPI NLP Engine
    participant NLP as TextRank + Word2Vec/SBERT
    participant MCDM as SWARA-TOPSIS & SciPy

    U->>ST: Upload review dataset & select baseline configuration
    ST->>API: POST /analyze (reviews, criteria_seeds, decision_matrix)
    API->>NLP: Clean text, build co-occurrence graph & compute TextRank weights
    NLP->>NLP: Compute Word2Vec / SBERT cosine similarity & sentiment multipliers
    NLP-->>API: Return normalized criterion weights w_j
    API->>MCDM: Run TOPSIS on Expert (SWARA) vs. Review-Driven weights
    MCDM->>MCDM: Compute Euclidean closeness c_i, Deviation (D̄), and Spearman (ρ)
    MCDM-->>API: Return rankings, closeness scores & correlation matrix
    API-->>ST: JSON Response {weights, topsis_ranks, validation_metrics}
    ST-->>U: Render interactive weight charts, rank comparisons & exportable report
```

<details>
<summary>Text version</summary>

```text
User / Researcher -> POST /analyze
  │
  ├─ 1. Preprocessing: Filters default reviews, repeated single words, and <5-char comments
  ├─ 2. Topic & Factor Extraction: Runs LDA + NetworkX TextRank (damping = 0.85)
  ├─ 3. Semantic Weighting: Computes cosine similarity (Word2Vec 200d / SBERT) × sentiment polarity
  ├─ 4. Multi-Criteria Ranking: Executes TOPSIS max-normalization, PIS/NIS Euclidean distances
  ├─ 5. Statistical Validation: Calculates Mean Deviation (D̄) and Spearman correlation (ρ)
  └─ 6. Dashboard Visualization: Displays side-by-side baseline shifts in Streamlit
```
</details>

---

## Experimental Benchmarks & Ablation Study

Comparative evaluation across four decision methodologies (replicating Experiments 1–3 from Zhang & Song, 2024, plus the proposed sentiment-aware contextual extension):

| Model Variant | Weighting Method | Embeddings | Sentiment Polarity | Mean Deviation ($\bar{D}$) | Spearman $\rho$ vs. Expert | Full Analysis |
|---|---|---|---|---|---|---|
| **Baseline 1 (Expert SWARA)** | Subjective Expert Panel | — | No | `0.2983` | `1.00` | [Report §4.1](./docs/Research_Report.pdf) |
| **Baseline 2 (Paper TF-IDF)** | TF-IDF + Cosine Sim | Word2Vec (200d) | No | `0.3041` | `0.74` | [Report §4.2](./docs/Research_Report.pdf) |
| **Baseline 3 (Paper Core)** | TextRank + Cosine Sim | Word2Vec (200d) | No | `0.3165` | `0.80` | [Report §4.3](./docs/Research_Report.pdf) |
| **Proposed Extension** | TextRank + Aspect Sentiment | SBERT (`all-MiniLM`) | **Yes (Neg-boosted)** | **`0.3620`** | **`0.68`** | [Report §4.4](./docs/Research_Report.pdf) |

> Higher Mean Deviation ($\bar{D}$) indicates stronger discrimination power between competing product alternatives, preventing clustered/ambiguous rankings.

---

## Research Report & Documentation Artifacts

The complete documentation for this project, including the motivational research paper, system design specification, architecture diagram, and demonstration video, is available in [`/docs`](./docs) and at the following link:

[Project Resources on Google Drive](https://drive.google.com/drive/folders/1uRjvpvdad97Az9b_iSlJ3wZ6OCuDfDge)

| Artifact | Format | Contents |
|---|---|---|
| [`Design_Doc.pdf`](./docs/Design_Doc.pdf) | PDF | Problem formulation, preprocessing filters, and step-by-step equations (Eqs. 1–14) |
| [`Research_Report.pdf`](./docs/Research_Report.pdf) | PDF | Full empirical study, baseline comparisons, deviation plots, and Spearman heatmaps |
| [`Architecture_Diagram.png`](./docs/Architecture_Diagram.png) | PNG | High-resolution end-to-end NLP & MCDM system pipeline diagram |
| [`Work_Demo.mp4`](https://youtu.be/sRNtAIiSC5g?si=MHuQ6_-krCbF-xJ6) | MP4 | Screen walkthrough running the Python pipeline and Streamlit comparison dashboard |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend & Compute API** | Python 3.11, FastAPI, Uvicorn, Pydantic v2 |
| **Graph & Topic Mining** | NetworkX (TextRank / PageRank), Gensim (LDA & 200d Word2Vec) |
| **Contextual Embeddings** | Sentence-Transformers (SBERT), Scikit-Learn (Cosine Similarity, TF-IDF) |
| **Optimization & Stats** | NumPy (Matrix Normalization & TOPSIS), SciPy (Spearman Rank Correlation) |
| **Frontend & Visualization** | Streamlit, Plotly, Pandas |
| **Infrastructure** | Docker, Docker Compose, Render Cloud Deployment |

---

## Project Structure

```text
Review_to_ranking_decision_engine/
├── data/
│   ├── sample_reviews.csv          # Filtered e-commerce product reviews dataset
│   └── expert_swara_weights.json   # Subjective expert baseline weights (Exp 2)
├── docs/                           # Complete Technical Report & Demo Artifacts
│   ├── Architecture_Diagram.png    # End-to-end pipeline diagram
│   ├── Design_Doc.pdf              # Mathematical & system design document
│   ├── Research_Report.pdf         # Empirical ablation report & plots
│   └── Work_Demo.mp4               # Video walkthrough of the live engine
├── nlp-engine-python/              # Python (FastAPI) NLP & MCDM Microservice
│   ├── Dockerfile
│   ├── main.py                     # FastAPI entry point & REST endpoints
│   ├── pipeline.py                 # LDA, TextRank, Word2Vec/SBERT, Sentiment, TOPSIS
│   └── requirements.txt
├── frontend/                       # Streamlit Interactive Analytics UI
│   ├── app.py                      # Upload CSV, compare baselines & view charts
│   ├── Dockerfile
│   └── requirements.txt
├── .env.example
├── .gitignore
├── docker-compose.yml              # Local multi-container orchestration
├── render.yaml                     # Render Blueprint deployment config
├── LICENSE
└── README.md
```

---

## Quick Start (Local)

### Option A: Docker Compose (Recommended)

```bash
# 1. Clone the repository
git clone [https://github.com/itsmeharshkumarsingh/Review_to_ranking_decision_engine.git](https://github.com/itsmeharshkumarsingh/Review_to_ranking_decision_engine.git)
cd Review_to_ranking_decision_engine

# 2. Configure environment variables
cp .env.example .env

# 3. Build and launch both services
docker-compose up --build
```

| Service | Local URL | Description |
|---|---|---|
| **Streamlit Dashboard** | `http://localhost:8501` | Interactive review uploader, weight charts & ablation UI |
| **FastAPI NLP Engine** | `http://localhost:8000/docs` | Swagger UI for TextRank, Word2Vec/SBERT & TOPSIS endpoints |

### Option B: Manual Service Execution

```bash
# 1. Start FastAPI NLP & Optimization Engine
cd nlp-engine-python
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 2. Launch Streamlit Dashboard (in a new terminal)
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

---

## Key API Endpoints

| Service | Method | Path | Description |
|---|---|---|---|
| **FastAPI** | `GET` | `/health` | Service health check and loaded embedding model status |
| **FastAPI** | `POST` | `/analyze` | Run TextRank + Word2Vec/SBERT weighting and TOPSIS ranking |
| **FastAPI** | `POST` | `/compare-baselines` | Execute 4-way ablation (SWARA, TF-IDF, TextRank+W2V, Sentiment-SBERT) |
| **FastAPI** | `POST` | `/evaluate/metrics` | Compute Deviation ($\bar{D}$) and Spearman rank correlation ($\rho$) |

---

## Mathematical Formulation

| Stage | Mathematical Basis | Role in Pipeline |
|---|---|---|
| **1. TextRank (Eq. 11)** | $TR(M_i) = (1-d) + d \sum_{M_j \in In(M_i)} \frac{w_{ji}}{\sum_{M_k \in Out(M_j)} w_{jk}} TR(M_j)$ | Ranks key consumer terms on a co-occurrence graph ($d=0.85$) |
| **2. Semantic Weight (Eq. 12)** | $w_j = \sum_{t=1}^{l} (w_t \cdot \alpha_t) \times s_{tj}$ | Aggregates factor weight $w_t$, sentiment multiplier $\alpha_t$, and cosine similarity $s_{tj}$ |
| **3. TOPSIS Closeness (Eq. 10)** | $c_i = \frac{d_i^-}{d_i^- + d_i^+}$ | Ranks alternatives by Euclidean distance to Positive ($d_i^+$) & Negative ($d_i^-$) Ideals |
| **4. Deviation (Eq. 13)** | $D_j = \frac{\max[\zeta(p_j)] - \zeta(p_j)}{\max[\zeta(p_j)]}$ | Measures discrimination gap between the top-ranked product and alternatives |

---

## Environment Variables

Create a `.env` file in the root directory before launching:

| Variable | Description |
|---|---|
| `API_URL` | Base URL for the FastAPI NLP engine (`http://nlp-engine:8000` in Docker or `http://localhost:8000` locally) |
| `EMBEDDING_MODEL` | Embedding backend (`word2vec` or `all-MiniLM-L6-v2` for SBERT) |
| `TEXTRANK_DAMPING` | Damping factor for NetworkX PageRank graph scoring (default `0.85`) |

---

## Roadmap

- [x] Review noise filtering pipeline (invalid, repetitive, and $< 5$-char comments)
- [x] NetworkX TextRank co-occurrence graph + Gensim LDA / 200d Word2Vec weighting
- [x] Aspect-level sentiment polarity & SBERT contextual embedding extension
- [x] SWARA–TOPSIS multi-criteria ranker with Deviation ($\bar{D}$) and Spearman ($\rho$) evaluation
- [ ] Add live e-commerce scraper worker with asynchronous job queues
- [ ] Support demographic cohort segmentation (price-sensitive vs. performance-focused buyers)
- [ ] Export automated LaTeX/PDF ablation reports directly from the Streamlit UI

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: sentence_transformers` | Run `pip install -r nlp-engine-python/requirements.txt` inside your virtual environment |
| Word2Vec `KeyError` on criterion seed words | Ensure seed words appear at least `min_count` times in the corpus or switch to SBERT mode |
| Streamlit cannot reach FastAPI in Docker | Verify `API_URL=http://nlp-engine:8000` in `docker-compose.yml` and both containers are up |
| SBERT fallback warning on Render live demo | Render's free tier enforces a 512 MB container RAM cap; the UI automatically falls back to `word2vec` in cloud mode—run locally via Docker Compose for full PyTorch SBERT inference |

---

## Contributing & License

Built as an applied NLP and decision-optimization research implementation. Issues, benchmark extensions, and pull requests are welcome:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/SentimentExtension`)
3. Commit your changes (`git commit -m 'Add aspect-level sentiment weighting'`)
4. Push to the branch (`git push origin feature/SentimentExtension`)
5. Open a Pull Request

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.

<div align="center">

### ⭐ If you find this NLP & MCDM framework useful, give the repository a star. ⭐

</div>