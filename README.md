# NLP Resume Intelligence

An NLP-based Resume–Job Matching system that combines deterministic NLP with an LLM API to extract skills, calculate transparent matching signals, identify skill gaps, and generate evidence-grounded recommendations.

## Problem
Traditional resume screening often relies on simple keyword matching. This project combines multiple NLP signals and an LLM reasoning layer so that a candidate can understand not only a match score, but also why the score was obtained and what gaps matter.

## Architecture
Resume PDF/DOCX/TXT + Job Description
→ text extraction
→ NLP preprocessing
→ skill extraction
→ TF-IDF similarity + keyword overlap
→ skill-gap analysis
→ transparent hybrid baseline score
→ LLM API
→ evidence-grounded explanation and recommendations
→ Streamlit dashboard

## Key Features
- PDF, DOCX and TXT resume extraction
- Rule-based NLP skill extraction
- TF-IDF cosine similarity
- Keyword overlap baseline
- Skill coverage calculation
- Transparent hybrid score
- LLM-based explanation and recommendations
- External prompt file
- Configuration file
- API key stored in environment variables
- Semantic similarity using Sentence Transformers (all-MiniLM-L6-v2)

## Setup

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Install:
```bash
pip install -r requirements.txt
```

Create `.env` from `.env.example` and add your API key.

Run:
```bash
streamlit run app/main.py
```

## Academic contribution
The system deliberately separates deterministic NLP from LLM reasoning. The matching metrics are calculated by code, while the LLM is used for interpretation, gap explanation, interview focus, and evidence-grounded recommendations. This makes the system more reproducible than an LLM-only chatbot.

## Limitations
- The skill vocabulary is finite and can miss synonyms.
- TF-IDF is lexical and does not fully capture semantic similarity.
- The hybrid score is a baseline indicator, not a validated hiring probability.
- LLM output depends on model quality and API availability.

## Future Work

- Expand the skill ontology and synonym mapping to improve skill extraction.
- Evaluate matching and ranking performance using manually labelled resume–job description pairs.
- Add explainable section-level matching to provide more detailed insights into candidate-job relevance.
- Add multilingual resume support.
