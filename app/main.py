import os
import streamlit as st
from dotenv import load_dotenv

from app.extraction import extract_text_from_file, clean_text
from app.nlp import (
    extract_skills,
    tfidf_similarity,
    skill_gap,
    keyword_overlap,
    semantic_similarity,
    extract_requirements,
    requirement_similarity,
)
from app.llm import analyze_with_llm
from app.config import load_config


load_dotenv()
settings = load_config()
weights = settings["matching"]

st.set_page_config(
    page_title="NLP Resume Intelligence",
    page_icon="📄",
    layout="wide",
)

st.title("📄 NLP Resume Intelligence")
st.caption(
    "Resume–Job Matching • Skill Extraction • Skill-Gap Analysis • LLM Explanation"
)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.header("How it works")

    st.markdown(
        """
        1. Upload a resume.
        2. Paste or upload a job description.
        3. NLP extracts skills and requirements.
        4. Multiple similarity signals are calculated.
        5. An LLM explains strengths, gaps, and recommendations.
        """
    )

    


# ---------------- INPUTS ----------------

col1, col2 = st.columns(2)

with col1:
    resume_file = st.file_uploader(
        "Upload Resume",
        type=["pdf", "docx", "txt"],
    )

with col2:
    jd_file = st.file_uploader(
        "Upload Job Description (optional)",
        type=["pdf", "docx", "txt"],
    )


jd_text = st.text_area(
    "Or paste the Job Description here",
    height=260,
)


# ---------------- ANALYSIS ----------------

if st.button(
    "Analyze Resume",
    type="primary",
    use_container_width=True,
):

    # Validate resume
    if not resume_file:
        st.error("Please upload a resume.")
        st.stop()

    # Get job description
    if jd_file:
        raw_jd = extract_text_from_file(jd_file)
    else:
        raw_jd = jd_text

    if not raw_jd.strip():
        st.error("Please paste or upload a job description.")
        st.stop()

    # Extract and clean text
    resume = clean_text(
        extract_text_from_file(resume_file)
    )

    jd = clean_text(raw_jd)

    # ---------------- NLP PROCESSING ----------------

    # Skill extraction
    resume_skills = extract_skills(resume)
    jd_skills = extract_skills(jd)

    # Skill gap analysis
    gaps = skill_gap(
        resume_skills,
        jd_skills,
    )

    # Traditional lexical similarity
    tfidf = tfidf_similarity(
        resume,
        jd,
    )

    # Semantic similarity using sentence embeddings
    semantic = semantic_similarity(
        resume,
        jd,
    )

    # Keyword overlap
    overlap = keyword_overlap(
        resume,
        jd,
    )

    # ---------------- REQUIREMENT ANALYSIS ----------------

    # Extract individual requirements from the JD
    requirements = extract_requirements(raw_jd)

    # Compare the resume against each requirement
    requirement_score, requirement_results = requirement_similarity(
        resume,
        requirements,
    )

    # Keep score safely inside 0–1
    requirement_score = max(
        0.0,
        min(1.0, requirement_score),
    )

    # ---------------- SKILL COVERAGE ----------------

    if jd_skills:
        skill_score = (
            len(gaps["matched"])
            / len(jd_skills)
        )
    else:
        skill_score = 0.0

    # Keep score safely inside 0–1
    skill_score = max(
        0.0,
        min(1.0, skill_score),
    )

    # ---------------- HYBRID MATCH SCORE ----------------


    final_score = round(
        100
        * (
            weights["semantic_weight"] * semantic
            + weights["tfidf_weight"] * tfidf
            + weights["keyword_weight"] * overlap
            + weights["skill_weight"] * skill_score
            + weights["requirement_weight"] * requirement_score
        ),
        1,
    )


    # ---------------- METRICS ----------------

    metrics = {
        "Semantic similarity": round(
            semantic,
            3,
        ),
        "TF-IDF cosine similarity": round(
            tfidf,
            3,
        ),
        "Keyword overlap": round(
            overlap,
            3,
        ),
        "Skill coverage": round(
            skill_score,
            3,
        ),
        "Requirement similarity": round(
            requirement_score,
            3,
        ),
        "Hybrid match score": final_score,
    }

    # ---------------- MATCH OVERVIEW ----------------

    st.subheader("Match Overview")

    a, b, c, d = st.columns(4)

    a.metric(
        "Hybrid Match",
        f"{final_score}%",
    )

    b.metric(
        "Semantic Match",
        f"{semantic:.2f}",
    )

    c.metric(
        "TF-IDF",
        f"{tfidf:.2f}",
    )

    d.metric(
        "Skill Coverage",
        f"{skill_score:.0%}",
    )

    # ---------------- SKILL ANALYSIS ----------------

    st.subheader("Skill Analysis")

    x, y, z = st.columns(3)

    with x:
        st.markdown("**Matched**")

        st.write(
            ", ".join(gaps["matched"])
            if gaps["matched"]
            else "None detected"
        )

    with y:
        st.markdown("**Missing / Gap**")

        st.write(
            ", ".join(gaps["missing"])
            if gaps["missing"]
            else "None detected"
        )

    with z:
        st.markdown("**Additional Resume Skills**")

        st.write(
            ", ".join(gaps["extra"])
            if gaps["extra"]
            else "None detected"
        )

    # ---------------- REQUIREMENT ANALYSIS ----------------

    st.subheader("Requirement-Level Analysis")

    if requirement_results:

        for item in requirement_results:

            similarity = item["similarity"]

            if similarity >= 0.55:
                label = "Strong semantic match"

            elif similarity >= 0.40:
                label = "Moderate semantic match"

            elif similarity >= 0.25:
                label = "Weak semantic match"

            else:
                label = "Low semantic match"

            st.markdown(
                f"**{label} — {similarity:.2f}**"
            )

            st.write(
                item["requirement"]
            )

            st.progress(
                max(
                    0.0,
                    min(1.0, similarity),
                )
            )

    else:
        st.info(
            "No sufficiently long requirements were detected."
        )

    # ---------------- NLP RESULTS ----------------

    st.subheader("NLP Results")

    st.json(metrics)

    # ---------------- LLM ANALYSIS ----------------

    st.subheader("LLM-Powered Analysis")

    deterministic = {
        "resume_skills": resume_skills,
        "job_skills": jd_skills,
        "matched_skills": gaps["matched"],
        "missing_skills": gaps["missing"],
        "extra_skills": gaps["extra"],
        "metrics": metrics,
        "requirement_analysis": requirement_results,
    }

    with st.spinner(
        "Generating evidence-grounded analysis..."
    ):

        try:

            llm_result = analyze_with_llm(
                resume,
                jd,
                deterministic,
            )

            st.markdown(
                llm_result
            )

        except Exception as e:

            st.error(
                f"LLM analysis failed: {e}"
            )

            st.info(
                "The deterministic NLP analysis above "
                "still works without the API."
            )

    # ---------------- FOOTER ----------------

    st.divider()

    st.caption(
        "Project design: deterministic NLP + semantic "
        "matching + requirement-level analysis + LLM "
        "reasoning layer. The LLM does not directly "
        "calculate the core match score."
    )
