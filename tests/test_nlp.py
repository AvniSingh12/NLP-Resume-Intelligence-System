from app.nlp import extract_skills, skill_gap, tfidf_similarity

def test_skill_extraction():
    text = "Python, SQL, machine learning and RAG experience."
    skills = extract_skills(text)
    assert "python" in skills
    assert "sql" in skills
    assert "machine learning" in skills
    assert "rag" in skills

def test_gap():
    result = skill_gap(["python", "sql"], ["python", "sql", "docker"])
    assert result["matched"] == ["python", "sql"]
    assert result["missing"] == ["docker"]

def test_similarity():
    assert tfidf_similarity("python machine learning", "python machine learning") > 0.9
