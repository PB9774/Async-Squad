# Async Squad

A local Streamlit workspace for comparing annual reports and asking questions using page-cited evidence. The dashboard opens with TCS, Infosys and HCLTech selected. Ask for a chart in the question box. For example, try “Show a pie chart of FY 2026 revenue”, “Plot Infosys revenue as a line graph”, or “Show a bar chart of revenue growth”. Bar, line and scatter charts show revenue or growth. Pie and donut charts show revenue shares within the selected companies for one fiscal year. Chart requests work without model credentials. Change any of the three selectors or upload a machine-readable PDF to replace the third selection. Clearing a selector narrows the question scope.

## Run on Windows

Use Python 3.11 or 3.12 for a new environment. Run these commands from this folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run dashboard/app.py
```

Open the local address printed by Streamlit. The charts work immediately. For Q&A, expand **Model settings** and choose a provider.

- **Groq** — enter a key in the password field or set `GROQ_API_KEY` before launching. The default is `llama-3.3-70b-versatile`. The model receives the question and selected excerpts, including verified chart records. Keys entered in the UI stay in session memory.
- **LM Studio** — start its local server, select **LM Studio** in Model settings, and load `qwen/qwen3-4b-2507`. The editable server URL defaults to `http://127.0.0.1:1234`. The app calls `/v1/chat/completions`. Optionally set `LM_STUDIO_URL` and `LM_STUDIO_MODEL` before launch. Both Groq and LM Studio stream responses. The UI shows live receive progress, then displays evidence after the grounding checks.


The first question indexes the selected PDFs. To prepare all registered reports ahead of the demo, run `.\.venv\Scripts\python ingest.py` **before starting Streamlit**. The first run downloads MiniLM. Subsequent runs reuse the local model and completed indexes. The machine can then run fully offline with LM Studio. Initial indexing time depends on CPU speed and PDF complexity.

## Code walkthrough

| File | Responsibility |
|---|---|
| dashboard/app.py | Report selection, uploads, cited answer history, PDF page previews and both charts |
| ingest.py | PDF validation, content-based identity, PyMuPDF extraction, page-aware splitting and Chroma indexing |
| rag.py | Vector retrieval per selected report, Groq/LM Studio streaming calls, quote matching and sufficiency checks |
| charts.py | Interprets chart requests and plots verified figures for the selected companies and periods |
| metrics.csv | Manually reviewed current and previous revenue, source page, fiscal year and exact PDF fingerprint |

Original documents stay in **Annual Reports**. Uploaded documents are kept in **uploads** by content hash. A duplicate upload reuses the original. A different document with the same name has a different identity. **.cache** contains the MiniLM model and Chroma index. New uploads are available for questions immediately after indexing. For their charts, review the source page and enter both annual consolidated revenue figures in crore. No separate exports of raw page text or embeddings are created.

Prose is split on each individual PDF page with LangChain's recursive splitter (200 MiniLM tokens, target overlap 30). Detected table rows retain available headers and the nearby caption. PyMuPDF's table and reading-order detection can struggle with two-page spreads, irregular headers and multi-column layouts. Answers therefore link to the actual PDF page. Chroma uses dense cosine similarity with local all-MiniLM-L6-v2 embeddings via its ONNX implementation. The top four passages from **each** selected report go to the model, along with applicable verified revenue records.

For Q&A the model selects evidence. Python rejects quotes that do not occur in the retrieved evidence, then a separate model call checks whether the quotations answer the entire question. The UI shows quotations or verified financial records with a source-page control. Missing evidence produces an explicit refusal. A provider error produces an operational error. Retrieval can miss evidence, and a model can misjudge relevance; check the cited page for consequential answers.

## Source register

The PDFs were already in the supplied folder. Their original download dates and exact download URLs were unavailable. The links below identify the official publication sources. PDF page numbers refer to the supplied filing copies, including cover sheets. Reviewed 30 November 2026.

| Report | FY | Official source | Comparison PDF page |
|---|---|---|---|
| Tata Consultancy Services Integrated Annual Report | 2025–26 | [TCS](https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/ar/annual-report-2025-2026.pdf) | 36 |
| Infosys Integrated Annual Report | 2025–26 | [Infosys](https://www.infosys.com/investors/reports-filings/annual-report/annual-reports/ar-2025-26.html) | 288 |
| HCL Technologies Annual Report | 2025–26 | [HCLTech](https://www.hcltech.com/investor-relations/annual-report) | 138 |


## Demo questions

Select TCS, Infosys, and HCLTech in the dashboard. Use a configured answer provider for report Q&A and follow-ups.

### Report Q&A

| Question | Expected evidence or outcome |
|---|---|
| What was TCS’s consolidated revenue from operations in FY 2025–26? Cite the PDF page. | ₹267,021 crore, TCS PDF p. 36 |
| What was Infosys’s consolidated revenue from operations in FY 2025–26? Cite the PDF page. | ₹178,650 crore, Infosys PDF p. 288 |
| What was HCLTech’s consolidated revenue from operations in FY 2025–26? Cite the PDF page. | ₹130,144 crore, HCLTECH PDF p. 138 |

### Charts

- Show a bar chart comparing consolidated revenue for all three companies in FY 2026.
- Show a pie chart of FY 2026 revenue for the selected companies.
- Plot Infosys revenue as a line chart for FY 2025 and FY 2026.
- Show a bar chart of year-on-year revenue growth for FY 2026.

### Follow-up questions

Paste these in order in the same chat.

1. What was Infosys’s consolidated revenue from operations in FY 2025–26?
2. What about the previous fiscal year?
3. What was TCS’s for that same year?

### Refusal checks

These should return “Not found in the reports.”

- What did the Infosys CEO say in a private conversation yesterday about next year’s hiring plans?
- What exact closing share price will TCS have on 31 March 2035?

## Team contributions

- **Chatenya** worked with Piyush on AI integration in the RAG pipeline. Their shared work connected report retrieval to the language model. It supported answers grounded in the annual reports.
- **Piyush** worked with Chatenya on AI integration in the RAG pipeline. Their shared work integrated model responses into the report question-answering flow. It supported answers with report citations.
- **Aman** handled frontend development. He implemented the company comparison features. He also handled AI analytics.
- **Mohit** supplied the project data. He provided the companies’ annual reports. These reports served as the source material for comparison and question answering.
- **Anshul** handled the bonus features. He also took care of deployment. His deployment work covered hosting the app on Vercel.

## Development record

The initial package installation could not resolve the dependency source in the restricted environment. Installation succeeded using PyPI. The local reports include filing cover pages and two-page layouts, so the comparison records use physical PDF pages. Codex implemented the app and checked the source figures, UI and local retrieval.
Run the regression checks with `.\.venv\Scripts\python -m unittest -v test_app`. The provider interface tests use mocked responses and do not require a key.

## Deploy on Vercel

Import PB9774/Async-Squad, select main, and use the repository root. Vercel's Container runtime uses Dockerfile.vercel to launch the Streamlit server. Clear any old Python framework or build overrides on the Vercel project. Set GROQ_API_KEY in Vercel's environment settings and redeploy. The image builds the default report index in advance. Uploaded files and chat sessions are temporary on Vercel. Local LM Studio is available when running the app on your computer.
