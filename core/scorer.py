def compute_score_and_feedback(similarity, coverage, sections, missing_skills):
    # Section bonus: +0.05 each for these, up to 0.15
    keys = set(k.lower() for k in sections.keys())
    sec_bonus = 0.0
    for k in ["projects", "experience", "skills"]:
        if k in keys:
            sec_bonus += 0.05
    if sec_bonus > 0.15:
        sec_bonus = 0.15

    score = 100 * (0.5 * coverage + 0.35 * similarity + 0.15 * sec_bonus)
    score = max(0, min(100, round(score)))

    details = {
        "weights": {"coverage": 0.5, "similarity": 0.35, "sections": 0.15},
        "similarity": similarity,
        "coverage": coverage,
        "section_bonus": sec_bonus
    }

    recs = []
    if missing_skills:
        # Convert set to list and take first 8 items
        missing_skills_list = list(missing_skills)[:8]
        mshow = ", ".join(missing_skills_list)
        recs.append(f"Add or demonstrate skills: {mshow}.")
    if "projects" not in keys:
        recs.append("Include a Projects section with 2–3 bullet points per project highlighting your role, stack, and outcomes.")
    if "experience" not in keys and "work experience" not in keys and "internship" not in keys and "internships" not in keys:
        recs.append("Add Experience/Internship details: responsibilities, tools used, and measurable impact.")
    if "skills" not in keys:
        recs.append("Add a Skills section grouped by categories (Languages, Libraries, Tools).")

    if similarity < 0.2:
        recs.append("Tailor your resume closer to the target role using role-related keywords in context.")
    if coverage < 0.4:
        recs.append("Improve skill coverage with relevant courses, projects, or certifications.")

    return score, details, recs
