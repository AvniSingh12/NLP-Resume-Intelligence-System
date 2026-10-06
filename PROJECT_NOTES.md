# Submission Notes

## What to demonstrate
1. Upload a resume.
2. Paste the sample JD or your chosen JD.
3. Click Analyze Resume.
4. Show deterministic metrics.
5. Show matched/missing skills.
6. Show the LLM explanation.
7. Open the repository and point out:
   - app/
   - prompts/resume_analysis_prompt.txt
   - config/config.yaml
   - requirements.txt
   - .env.example
   - README.md

## Viva explanation
"I designed the project as a hybrid NLP pipeline. Deterministic NLP handles extraction and measurable matching signals, while the LLM is used where generative reasoning is useful: explaining matches, identifying evidence-based gaps and generating tailored recommendations. The prompt is kept separately so it can be versioned and evaluated independently."

## Important
Do not commit `.env` or your API key.
