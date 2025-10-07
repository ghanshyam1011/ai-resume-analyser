import re

SECTION_HEADERS = [
    "summary", "objective", "education", "experience", "work experience",
    "projects", "skills", "certifications", "achievements", "publications",
    "internship", "internships", "hobbies", "interests"
]

def extract_sections(text: str):
    lines = (text or "").splitlines()
    # Build a regex pattern that matches a line that's mostly a header
    pattern = re.compile(r"^\s*(" + "|".join([re.escape(h) for h in SECTION_HEADERS]) + r")\s*:?\s*$", re.IGNORECASE)

    sections = {}
    current = None
    buf = []
    for line in lines:
        if pattern.match(line.strip()):
            # flush previous
            if current and buf:
                sections[current] = "\n".join(buf).strip()
                buf = []
            current = line.strip().lower().rstrip(":")
        else:
            buf.append(line)
    if current and buf:
        sections[current] = "\n".join(buf).strip()
    return sections
