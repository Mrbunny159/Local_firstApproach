# 🧠 Local-First Neural Information Retrieval System (RAG)

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)
![Vector DB](https://img.shields.io/badge/ChromaDB-Local-purple.svg)
![Status](https://img.shields.io/badge/Status-Completed-success.svg)

> **A privacy-focused, offline-capable Search Engine built for Software Engineering (SE).**

---

## 📌 1. Project Overview
This project is a **Retrieval-Augmented Generation (RAG)** system designed to ingest, process, and search through unstructured technical documentation (PDFs).

Unlike traditional keyword search (Ctrl+F) which relies on exact text matching, this system uses **Semantic Search** (Vector Embeddings). It understands the *meaning* behind a query, allowing users to find relevant answers even if they use different terminology than what is in the document.

### ✨ Key Features
* **🔒 100% Offline & Private:** Runs entirely on your local CPU. No data is sent to the cloud.
* **💸 Zero Cost:** Built using open-source models (`all-MiniLM-L6-v2`) and databases.
* **⚡ High Performance:** Uses FAISS/ChromaDB for sub-second retrieval times.
* **🛠️ Modular Architecture:** Distinct separation between Data Ingestion (ETL), API Backend, and Frontend UI.

---

## 🏗️ 2. System Architecture
The system follows a standard **ETL (Extract, Transform, Load)** pipeline:

1.  **Extract:** Text is extracted from PDFs using `PyPDF`.
2.  **Transform:** Text is split into chunks and converted into vectors using `Sentence-Transformers`.
3.  **Load:** Vectors are stored in `ChromaDB` (Local Vector Store).
4.  **Retrieve:** User queries are converted to vectors and matched using Cosine Similarity.

---

## 🛠️ 3. Tech Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Core logic and scripting |
| **API Framework** | FastAPI | High-performance Async I/O backend |
| **Vector DB** | ChromaDB | Local, file-based vector storage |
| **AI Model** | Sentence-Transformers | `all-MiniLM-L6-v2` (HuggingFace) |
| **Frontend** | HTML5 / CSS3 / JS | Single Page Application (SPA) |
| **Server** | Uvicorn | ASGI Web Server |

---

## 🚀 4. Installation & Setup Guide

### Prerequisites
* **Python 3.10** or higher (Python 3.11 recommended).
* **Git** installed on your system.

### Step 1: Clone the Repository
```bash
git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME
