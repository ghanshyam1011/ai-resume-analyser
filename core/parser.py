import os

def _extract_pdf(path):
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return ""
    text = []
    try:
        doc = fitz.open(path)
        for page in doc:
            text.append(page.get_text())
        doc.close()
    except Exception:
        return ""
    return "\n".join(text)

def _extract_docx(path):
    try:
        import docx
    except ImportError:
        return ""
    try:
        doc = docx.Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception:
        return ""

def _extract_txt(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        try:
            with open(path, "r", encoding="latin-1") as f:
                return f.read()
        except Exception:
            return ""

def extract_text_from_file(path, filename=None):
    name = (filename or path).lower()
    if name.endswith(".pdf"):
        return _extract_pdf(path)
    if name.endswith(".docx"):
        return _extract_docx(path)
    if name.endswith(".txt"):
        return _extract_txt(path)
    # Fallback: try reading as text
    return _extract_txt(path)
