from typing import Dict, List, Set, Tuple, Optional
from difflib import get_close_matches
import re
from collections import defaultdict

# Skill synonyms mapping - maps variations to a canonical form
SKILL_SYNONYMS = {
    'js': 'javascript',
    'reactjs': 'react',
    'react.js': 'react',
    'nodejs': 'node.js',
    'expressjs': 'express',
    'mongodb': 'mongo',
    'postgresql': 'postgres',
    'aws': 'amazon web services',
    'gcp': 'google cloud platform',
    'ai': 'artificial intelligence',
    'ml': 'machine learning',
    'dl': 'deep learning',
    'nlp': 'natural language processing',
    'cv': 'computer vision',
}

def _normalize(s: str) -> str:
    """Normalize skill name for case-insensitive comparison."""
    if not s or not isinstance(s, str):
        return ''
        
    # Convert to lowercase and clean up
    s = s.strip().lower()
    
    # Handle special cases like C++, .NET first
    if any(c in s for c in '+.#'):
        return s
        
    # Remove version numbers (e.g., 'python 3' -> 'python')
    s = re.sub(r'\s*\d+(\.\d+)*\b', '', s)
    
    # Replace common abbreviations and synonyms
    s = SKILL_SYNONYMS.get(s, s)
    
    # Remove any remaining non-alphanumeric characters except basic ones
    s = re.sub(r'[^a-z0-9.#+\- ]', '', s)
    
    return s.strip()

class SkillMatcher:
    def __init__(self, role_skills: Dict[str, List[str]]):
        """
        Initialize with role to skills mapping.
        
        Args:
            role_skills: Dictionary mapping role names to lists of required skills
        """
        self.role_skills = {}
        self.skill_to_roles = defaultdict(set)
        
        # Normalize all skills and build reverse mapping
        for role, skills in role_skills.items():
            norm_role = _normalize(role)
            norm_skills = set()
            
            for skill in skills:
                norm_skill = _normalize(skill)
                norm_skills.add(norm_skill)
                self.skill_to_roles[norm_skill].add(norm_role)
            
            self.role_skills[norm_role] = norm_skills
        
        # Build skill vocabulary for fuzzy matching
        self.all_skills = set(self.skill_to_roles.keys())
    
    def _fuzzy_match_skill(self, token: str, threshold: float = 0.8) -> Optional[str]:
        """Find the best matching skill using fuzzy matching."""
        matches = get_close_matches(token, self.all_skills, n=1, cutoff=threshold)
        return matches[0] if matches else None
    
    def match(self, tokens: List[str], role: str) -> Tuple[Set[str], Set[str], float]:
        """
        Match tokens against required skills for a role with case-insensitive comparison.
        
        Args:
            tokens: List of preprocessed tokens from the resume
            role: The role to match skills against
            
        Returns:
            Tuple of (matched_skills, missing_skills, coverage)
        """
        if not tokens or not role:
            return set(), set(), 0.0
            
        norm_role = _normalize(role)
        required_skills = self.role_skills.get(norm_role, set())
        
        if not required_skills:
            return set(), set(), 0.0
        
        # Create a normalized version of all tokens for case-insensitive matching
        normalized_tokens = {_normalize(t) for t in tokens}
        
        # Also create a mapping from normalized to original form for display
        token_mapping = {_normalize(t): t for t in tokens}
        
        matched = set()
        
        for skill in required_skills:
            # Check direct match first (case-insensitive)
            if skill in normalized_tokens:
                matched.add(skill)
                continue
                
            # Try fuzzy matching for close matches
            matches = get_close_matches(
                skill, 
                normalized_tokens, 
                n=1, 
                cutoff=0.85  # Slightly lower threshold for better matching
            )
            
            if matches:
                matched.add(skill)
                
        missing = required_skills - matched
        coverage = len(matched) / len(required_skills) if required_skills else 0.0
        
        # Convert back to original case for display using the first occurrence
        display_matched = set()
        for skill in matched:
            # Try to find the best matching original token
            original = next((t for t in tokens if _normalize(t) == skill), skill)
            display_matched.add(original)
            
        display_missing = set()
        for skill in missing:
            # For missing skills, just use the canonical form
            display_missing.add(skill)
        
        return display_matched, display_missing, coverage
    
    def suggest_roles(self, tokens: List[str], top_n: int = 3) -> List[Tuple[str, float]]:
        """
        Suggest the most relevant roles based on skills in the tokens.
        
        Args:
            tokens: List of preprocessed tokens from the resume
            top_n: Number of top roles to return
            
        Returns:
            List of (role, match_score) tuples, sorted by score descending
        """
        token_set = {_normalize(t) for t in tokens}
        role_scores = defaultdict(float)
        
        # Score each role based on skill matches
        for role, skills in self.role_skills.items():
            matched = 0
            for skill in skills:
                if skill in token_set or self._fuzzy_match_skill(skill) in token_set:
                    matched += 1
            if skills:  # Avoid division by zero
                role_scores[role] = matched / len(skills)
        
        # Return top N roles
        return sorted(role_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
