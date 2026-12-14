# NewsSim: Document Similarity using Jaccard vs Cosine

Data Mining course project (Helwan National University). Compares **Jaccard similarity on word sets** with
**cosine similarity on TF-IDF vectors** on the BBC News dataset (2,126 articles after removing duplicates),
with a quantitative evaluation (score comparison and consistency) and an interactive web dashboard.

## Run

```bash
pip install -r requirements.txt
python scripts/run_evaluation.py     # recompute results/ (~95 s)
uvicorn server.app:app               # dashboard at http://127.0.0.1:8000, API docs at /docs
pytest                               # 19 tests
python report/build_report.py        # rebuild report/NewsSim_Report.pdf (needs Chrome)
```

## Layout

| Path | Contents |
|---|---|
| `newssim/` | preprocessing, representations, similarity measures, evaluation metrics |
| `server/` | FastAPI backend and the dashboard (`static/`) |
| `scripts/run_evaluation.py` | full evaluation → `results/evaluation.json`, `results/embedding.json` |
| `tests/` | formula, vectorisation and API tests |
| `report/` | PDF report and its generator |
| `notebooks/`, `legacy/`, `docs/` | original v1 notebook, Streamlit app and report |

Team: Mohammed Mokhtar Soliman, Karim Mohamed Helmy Mohamed, Eyad Ahmad Mohamed, Amr Khaled Metwally, Tarek Shereen Mohamed.
Supervised by Dr. Shahira · TA Eng. Karim Mokhtar.
