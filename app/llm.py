import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from app.config import load_config

# Load .env from the project root
load_dotenv(
    Path(__file__).resolve().parent.parent / ".env",
    override=True,
)

PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "resume_analysis_prompt.txt"
)


def load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def analyze_with_llm(resume: str, jd: str, deterministic: dict) -> str:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to the .env file."
        )

    settings = load_config()
    limits = settings["limits"]

    client = genai.Client(api_key=api_key)

    prompt_template = load_prompt()

     prompt = prompt_template.replace(
        "{{RESUME}}",
        resume[:limits["max_resume_chars"]]
    )

    prompt = prompt.replace(
        "{{JOB_DESCRIPTION}}",
        jd[:limits["max_jd_chars"]]
    )

    prompt = prompt.replace(
        "{{DETERMINISTIC_RESULTS}}",
        str(deterministic)
    )

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        contents=prompt,
    )

    return response.text
