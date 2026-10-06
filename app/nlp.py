from __future__ import annotations
import re
from typing import List, Dict, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILL_VOCAB = [
    "python","r","sql","java","c++","c","javascript","typescript","html","css",
    "pandas","numpy","scikit-learn","tensorflow","pytorch","keras",
    "machine learning","deep learning","natural language processing","nlp",
    "data analysis","data visualization","statistics","hypothesis testing",
    "feature engineering","classification","regression","clustering",
    "computer vision","llm","generative ai","rag","retrieval augmented generation",
    "embeddings","vector database","faiss","pinecone","prompt engineering",
    "streamlit","flask","fastapi","docker","kubernetes","aws","azure","gcp",
    "git","github","tableau","power bi","excel","spark","hadoop",
    "rest api","api","mongodb","postgresql","mysql","data cleaning",
    "business analysis","communication","leadership","project management"
]

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())

def extract_skills(text: str) -> List[str]:
    t = normalize(text)
    found = []
    for skill in SKILL_VOCAB:
        # flexible punctuation for terms such as C++ / scikit-learn
        pattern = re.escape(skill.lower())
        if re.search(r"(?<!\w)" + pattern + r"(?!\w)", t):
            found.append(skill)
    return sorted(set(found))

def tfidf_similarity(resume: str, jd: str) -> float:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=5000)
    X = vec.fit_transform([resume, jd])
    return float(cosine_similarity(X[0:1], X[1:2])[0][0])

def skill_gap(resume_skills: List[str], jd_skills: List[str]) -> Dict[str, List[str]]:
    r = set(resume_skills)
    j = set(jd_skills)
    matched = sorted(r & j)
    missing = sorted(j - r)
    extra = sorted(r - j)
    return {"matched": matched, "missing": missing, "extra": extra}

def keyword_overlap(resume: str, jd: str) -> float:
    r = set(re.findall(r"[a-zA-Z][a-zA-Z+#.-]{2,}", normalize(resume)))
    j = set(re.findall(r"[a-zA-Z][a-zA-Z+#.-]{2,}", normalize(jd)))
    if not j:
        return 0.0
    return len(r & j) / len(j)

def extract_requirements(jd: str) -> List[str]:
    """
    Extract meaningful requirement statements from a job description.
    Uses sentence/line boundaries rather than relying only on a fixed skill vocabulary.
    """
    parts = re.split(r"[\n.!?;]+", jd)

    requirements = []

    for part in parts:
        text = re.sub(r"\s+", " ", part).strip()

        # Ignore very short fragments and headings
        if len(text.split()) >= 5:
            requirements.append(text)

    return requirements

def requirement_similarity(
    resume: str,
    requirements: List[str]
) -> Tuple[float, List[Dict[str, float]]]:

    if not requirements:
        return 0.0, []

    resume_embedding = _embedding_model.encode(
        resume,
        normalize_embeddings=True
    )

    requirement_embeddings = _embedding_model.encode(
        requirements,
        normalize_embeddings=True
    )

    scores = requirement_embeddings @ resume_embedding

    results = [
        {
            "requirement": requirement,
            "similarity": float(score)
        }
        for requirement, score in zip(requirements, scores)
    ]

    average_score = float(sum(scores) / len(scores))

    return average_score, results

from sentence_transformers import SentenceTransformer

_embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def semantic_similarity(resume: str, jd: str) -> float:
    embeddings = _embedding_model.encode(
        [resume, jd],
        normalize_embeddings=True
    )
    return float(embeddings[0] @ embeddings[1])