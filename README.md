
# NLP Resume Intelligence

An NLP-based resume–job description matching application that combines deterministic NLP techniques, semantic similarity, and an LLM API to identify relevant skills, calculate matching signals, highlight skill gaps, and generate recommendations.

## Problem

Traditional resume screening often relies heavily on keyword matching. This project explores a more explainable approach by combining multiple text-matching signals with an LLM-based interpretation layer.

The goal is to help users understand how their resume aligns with a job description, which relevant skills are missing, and which areas may need improvement.

## Features

- Extract text from PDF, DOCX, and TXT resumes
- Rule-based skill extraction using a predefined skill vocabulary
- TF-IDF-based text similarity
- Keyword overlap analysis
- Semantic similarity using Sentence Transformers (`all-MiniLM-L6-v2`)
- Skill coverage and requirement-level matching signals
- Hybrid matching score combining multiple signals
- Skill-gap analysis
- Google Gemini API integration for explanations and recommendations
- External prompt template
- Streamlit-based user interface

## Architecture

Resume (PDF/DOCX/TXT) + Job Description  
↓  
Text Extraction  
↓  
Text Preprocessing and Skill Extraction  
↓  
Matching Signals:
- TF-IDF similarity
- Keyword overlap
- Semantic similarity
- Skill coverage
- Requirement-level similarity  
↓  
Hybrid Matching Score  
↓  
Google Gemini API  
↓  
Explanation and Recommendations  
↓  
Streamlit Interface

The matching signals and score are calculated by the application. The LLM is used as an interpretation and recommendation layer rather than as the sole source of the matching result.

## Technology Stack

- **Language:** Python
- **Interface:** Streamlit
- **NLP and ML:** Scikit-learn, Sentence Transformers
- **Semantic Model:** all-MiniLM-L6-v2
- **LLM Integration:** Google Gemini API
- **Document Processing:** PyMuPDF, python-docx
- **Configuration:** YAML
- **Environment Management:** python-dotenv

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/AvniSingh12/NLP-Resume-Intelligence-System.git
cd NLP-Resume-Intelligence-System
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a reference and provide your Gemini API key.

Keep API credentials out of source control.

### 5. Run the application

```bash
streamlit run app/main.py
```

## Matching Approach

The application combines multiple matching signals, including semantic similarity, TF-IDF similarity, keyword overlap, skill coverage, and requirement-level similarity.

The current hybrid score is a baseline matching indicator. It is not a trained hiring model and should not be interpreted as a probability of getting selected.

## Limitations

- Skill extraction depends on a predefined vocabulary and may miss unfamiliar skills or synonyms.
- TF-IDF is based on lexical similarity and may not capture every contextual relationship.
- Semantic similarity improves contextual comparison but does not guarantee that two skills or requirements are interchangeable.
- The hybrid scoring approach has not yet been validated against a manually labelled benchmark dataset.
- LLM-generated recommendations depend on model output and API availability.
- The YAML configuration file is included in the repository, but its settings are not yet loaded by the current application code.

## Future Improvements

- Load scoring weights and application limits directly from the YAML configuration file.
- Expand the skill vocabulary and synonym mapping.
- Evaluate matching performance using manually labelled resume–job description pairs.
- Improve requirement-level ranking and explainability.
- Explore vector-based retrieval and more advanced ranking methods.
- Add multilingual resume support.
