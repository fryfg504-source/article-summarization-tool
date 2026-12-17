# Article Summarization Tool (NLP) — Route Academy AI/ML Final Project (3.10)

**Student:** Kareem Khaled  
**Domain:** News & OmniEgypt Historical / Tourism Article Summarization  
**Dataset:** `data/articles_benchmark.json` (Curated News + Egyptian Monuments & Smart Tourism benchmark with human reference summaries)

## Project Overview
An offline-first NLP Article Summarization application that runs without any paid LLM API key using a **Tuned Graph-Based TextRank + TF-IDF** engine (supporting both **English** and **Arabic**), plus optional **Hugging Face DistilBART (`sshleifer/distilbart-cnn-12-6`)** abstractive mode when `transformers` is installed.

## Observed Evaluation Results (ROUGE F1)
| Method | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| **Tuned TextRank + TF-IDF** (`damping=0.75, ngram_max=1, pos_weight=0.30`) | **0.3889** | **0.1471** | **0.3044** |
| **TextRank (Untuned)** | 0.3638 | 0.1345 | 0.2791 |
| **TF-IDF Sentence Sum** | 0.3401 | 0.1400 | 0.2500 |
| **Lead-2 Baseline** | 0.4152 | 0.1637 | 0.2875 |

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Or simply double-click `run_summarizer_app.bat`.
