from pathlib import Path
import re

def extract_text_from_file(uploaded_file) -> str:
    """Extract text from PDF or DOCX Streamlit UploadedFile."""
    suffix = Path(uploaded_file.name).suffix.lower()
    data = uploaded_file.getvalue()

    if suffix == ".pdf":
        import fitz
        doc = fitz.open(stream=data, filetype="pdf")
        return "\n".join(page.get_text() for page in doc)

    if suffix == ".docx":
        from docx import Document
        import io
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)

    if suffix == ".txt":
        return data.decode("utf-8", errors="ignore")

    raise ValueError("Unsupported file type. Upload PDF, DOCX, or TXT.")

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()
