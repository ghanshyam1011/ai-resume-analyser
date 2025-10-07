def _normalize(s: str) -> str:
    return s.strip().lower()

class SkillMatcher:
    def __init__(self, role_skills: dict):
        # role_skills: role -> [skills...]
        self.role_skills = {_normalize(r): sorted({_normalize(s) for s in skills}) 
                            for r, skills in role_skills.items()}

    def match(self, tokens, role: str):
        role_n = _normalize(role)
        skills = self.role_skills.get(role_n, [])
        token_set = {_normalize(t) for t in tokens}
        matched = sorted([s for s in skills if s in token_set])
        missing = sorted([s for s in skills if s not in token_set])
        coverage = (len(matched) / len(skills)) if skills else 0.0
        return matched, missing, coverage
