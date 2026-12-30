"""Dual resume screening engine: Gemini structured output with local TF-IDF fallback."""

from collections import Counter
import logging
import math
import os
import re
from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.parser import clean_text
from app.schemas import ScreeningResult

logger = logging.getLogger(__name__)

_MIN_INPUT_LENGTH = 20

# Boilerplate resume/JD words ignored when supplementing with TF-IDF terms.
_GENERIC_TERMS: set[str] = {
    "skills",
    "skill",
    "experience",
    "required",
    "requirements",
    "preferred",
    "looking",
    "familiarity",
    "strong",
    "knowledge",
    "ability",
    "work",
    "working",
    "role",
    "candidate",
    "team",
    "using",
    "years",
    "year",
    "including",
    "build",
    "built",
    "intern",
    "junior",
    "senior",
}

# Compact English stop-word list for pure-Python TF-IDF (no scikit-learn bloat).
_STOP_WORDS: set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves", "also", "etc", "using", "via",
}

# Canonical skill names mapped to lowercase matching aliases.
SKILL_TAXONOMY: dict[str, list[str]] = {
    "Python": ["python", "py"],
    "FastAPI": ["fastapi"],
    "Flask": ["flask"],
    "Django": ["django"],
    "SQL": ["sql", "mysql", "sqlite"],
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Docker": ["docker", "dockerfile", "docker-compose", "containers"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services", "ec2", "s3", "lambda"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Azure": ["azure", "microsoft azure"],
    "Git": ["git", "github", "gitlab"],
    "REST APIs": ["rest api", "rest apis", "restful", "restful api", "restful apis"],
    "GraphQL": ["graphql"],
    "LangChain": ["langchain", "langgraph"],
    "LLM APIs": ["llm", "llms", "openai", "gemini", "google-genai", "anthropic", "claude", "gpt-4", "gpt"],
    "NLP": ["nlp", "natural language processing", "spacy", "nltk", "huggingface", "transformers"],
    "TF-IDF": ["tf-idf", "tfidf"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "keras"],
    "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "React": ["react", "reactjs", "react.js", "next.js", "nextjs"],
    "TypeScript": ["typescript", "ts"],
    "JavaScript": ["javascript", "js", "es6"],
    "Node.js": ["node.js", "nodejs", "express.js", "express"],
    "HTML/CSS": ["html", "css", "tailwind"],
    "Java": ["java", "spring boot"],
    "C++": ["c++", "cpp"],
    "CI/CD": ["ci/cd", "cicd", "github actions", "jenkins", "gitlab ci"],
    "Linux": ["linux", "ubuntu", "bash", "shell scripting"],
    "Machine Learning": ["machine learning", "ml", "supervised learning", "xgboost"],
    "Deep Learning": ["deep learning", "neural networks", "cnn", "rnn", "transformer"],
    "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "Prompt Engineering": ["prompt engineering", "prompt design", "structured outputs", "structured output"],
    "Vector Databases": ["vector database", "vector databases", "vector db", "chroma", "chromadb", "pinecone", "faiss", "qdrant", "pgvector", "weaviate"],
    "Pytest": ["pytest", "unit testing", "automated testing", "tdd"],
    "Pydantic": ["pydantic"],
    "Data Analysis": ["data analysis", "data visualization", "matplotlib", "seaborn", "tableau", "power bi"],
}


def _compile_alias_pattern(alias: str) -> re.Pattern[str]:
    """Build a boundary-safe regex handling C++, Node.js, CI/CD without matching .js inside Node.js."""
    escaped = re.escape(alias)
    return re.compile(rf"(?<![A-Za-z0-9_.]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)


_COMPILED_SKILLS: dict[str, list[re.Pattern[str]]] = {
    skill: [_compile_alias_pattern(alias) for alias in aliases]
    for skill, aliases in SKILL_TAXONOMY.items()
}


class _GeminiScreeningOutput(BaseModel):
    """Internal schema passed to Gemini structured output generation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    match_score: int = Field(..., ge=0, le=100)
    top_matching_skills: list[str] = Field(..., min_length=3, max_length=3)
    top_missing_skills: list[str] = Field(..., min_length=2, max_length=2)
    summary: str = Field(..., min_length=1)


def _extract_skills_in_order(text: str) -> list[str]:
    """Return canonical skills present in text, ordered by first appearance."""
    hits: list[tuple[int, str]] = []
    for skill, patterns in _COMPILED_SKILLS.items():
        first_pos: int | None = None
        for pattern in patterns:
            match = pattern.search(text)
            if match is not None and (first_pos is None or match.start() < first_pos):
                first_pos = match.start()
        if first_pos is not None:
            hits.append((first_pos, skill))
    hits.sort(key=lambda item: item[0])
    return [skill for _, skill in hits]


def _tokenize_ngrams(text: str) -> list[str]:
    """Tokenize text into lowercase unigrams and bigrams, removing stop words."""
    tokens = [
        tok
        for tok in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9+#./-]*", text.lower())
        if len(tok) >= 2 and tok not in _STOP_WORDS and not tok.isdigit()
    ]
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def _compute_tfidf(
    doc_a: str,
    doc_b: str,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Compute pure-Python smoothed TF-IDF vectors and cosine similarity."""
    counts_a = Counter(_tokenize_ngrams(doc_a))
    counts_b = Counter(_tokenize_ngrams(doc_b))
    vocab = set(counts_a) | set(counts_b)
    if not vocab:
        return {}, {}, 0.0

    def _vec(counts: Counter[str]) -> dict[str, float]:
        raw: dict[str, float] = {}
        for term, tf in counts.items():
            df = (1 if term in counts_a else 0) + (1 if term in counts_b else 0)
            idf = math.log((1 + 2) / (1 + df)) + 1.0
            raw[term] = tf * idf
        norm = math.sqrt(sum(v * v for v in raw.values()))
        if norm == 0.0:
            return {}
        return {term: val / norm for term, val in raw.items()}

    vec_a = _vec(counts_a)
    vec_b = _vec(counts_b)
    dot = sum(vec_a[term] * vec_b[term] for term in vec_a if term in vec_b)
    return vec_a, vec_b, float(dot)


def _top_tfidf_terms(
    vec: dict[str, float],
    other_vec: dict[str, float],
    shared: bool,
    exclude_lower: set[str],
    limit: int = 5,
) -> list[str]:
    """Extract top descriptive n-gram terms that are either shared or unique to `vec`."""
    scored: list[tuple[float, str]] = []
    for term, weight in vec.items():
        lower = term.lower()
        if (
            len(term) < 3
            or lower in exclude_lower
            or lower in _GENERIC_TERMS
            or term.isdigit()
        ):
            continue
        other_weight = other_vec.get(term, 0.0)
        if shared and weight > 0 and other_weight > 0:
            scored.append((weight * other_weight, term.title()))
        elif not shared and weight > 0 and other_weight == 0:
            scored.append((weight, term.title()))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [label for _, label in scored[:limit]]


def _build_gemini_prompt(job_description: str, resume_text: str) -> str:
    """Construct a calibrated recruiter prompt for structured screening."""
    return (
        "You are a practical technical recruiter evaluating a candidate resume "
        "against a job description.\n\n"
        "Instructions:\n"
        "- Assign a fair `match_score` from 0 to 100 based on skill match, "
        "relevant experience, and domain alignment.\n"
        "- Return EXACTLY 3 specific, concrete `top_matching_skills` found in both "
        "the job description and resume (concise names like 'Python', 'FastAPI', 'RAG').\n"
        "- Return EXACTLY 2 specific `top_missing_skills` required or preferred in the "
        "job description that are absent or weak in the resume.\n"
        "- Return a crisp 2-line `summary` containing EXACTLY 2 short sentences "
        "separated by a newline (\\n): line 1 = candidate strengths & fit, "
        "line 2 = key gaps & hiring recommendation.\n\n"
        f"JOB DESCRIPTION:\n{job_description}\n\n"
        f"CANDIDATE RESUME:\n{resume_text}\n"
    )


def _screen_with_gemini(
    job_description: str,
    resume_text: str,
    api_key: str,
    model_name: str,
) -> ScreeningResult:
    """Score a resume against a job description using Gemini structured outputs."""
    client = genai.Client(api_key=api_key)
    prompt = _build_gemini_prompt(job_description, resume_text)

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_GeminiScreeningOutput,
            temperature=0.2,
        ),
    )

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, _GeminiScreeningOutput):
        data = parsed
    else:
        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise ValueError("Gemini returned an empty response.")
        data = _GeminiScreeningOutput.model_validate_json(raw_text)

    return ScreeningResult(
        match_score=data.match_score,
        top_matching_skills=data.top_matching_skills,
        top_missing_skills=data.top_missing_skills,
        summary=data.summary,
        engine_used="gemini",
    )


def _screen_with_tfidf_fallback(job_description: str, resume_text: str) -> ScreeningResult:
    """Score a resume locally by blending curated skill overlap with TF-IDF similarity."""
    jd_skills = _extract_skills_in_order(job_description)
    resume_skills_set = set(_extract_skills_in_order(resume_text))

    matched_skills = [skill for skill in jd_skills if skill in resume_skills_set]
    missing_skills = [skill for skill in jd_skills if skill not in resume_skills_set]

    jd_vec, resume_vec, raw_similarity = _compute_tfidf(job_description, resume_text)
    scaled_similarity = min(1.0, raw_similarity * 2.0)

    if jd_skills:
        skill_coverage = len(matched_skills) / len(jd_skills)
        blended_score = (0.70 * skill_coverage) + (0.30 * scaled_similarity)
    else:
        blended_score = scaled_similarity

    match_score = max(0, min(100, round(blended_score * 100)))

    # Supplement top_matching_skills to exact length 3.
    top_matching = list(matched_skills[:3])
    used_lower = {skill.lower() for skill in top_matching}
    if len(top_matching) < 3 and jd_vec and resume_vec:
        shared_terms = _top_tfidf_terms(
            jd_vec, resume_vec, shared=True, exclude_lower=used_lower, limit=6
        )
        for term in shared_terms:
            if term.lower() not in used_lower:
                top_matching.append(term)
                used_lower.add(term.lower())
            if len(top_matching) == 3:
                break
    while len(top_matching) < 3:
        fallback_label = (
            "General Domain Alignment" if len(top_matching) == 0 else "Foundational Technical Skills"
        )
        if fallback_label.lower() in used_lower:
            fallback_label = "Relevant Work Experience"
        top_matching.append(fallback_label)
        used_lower.add(fallback_label.lower())

    # Supplement top_missing_skills to exact length 2.
    top_missing = list(missing_skills[:2])
    missing_exclude = used_lower | {skill.lower() for skill in top_missing}
    if len(top_missing) < 2 and jd_vec and resume_vec:
        jd_unique_terms = _top_tfidf_terms(
            jd_vec, resume_vec, shared=False, exclude_lower=missing_exclude, limit=6
        )
        for term in jd_unique_terms:
            if term.lower() not in missing_exclude:
                top_missing.append(term)
                missing_exclude.add(term.lower())
            if len(top_missing) == 2:
                break
    while len(top_missing) < 2:
        fallback_gap = (
            "No Major Skill Gaps Identified"
            if not any("no major skill gaps" in s.lower() for s in top_missing)
            else "Domain-Specific Depth"
        )
        top_missing.append(fallback_gap)

    # Generate concise 2-line recruiter summary based on score band.
    if match_score >= 75:
        fit_label = "Strong fit"
        recommendation = "Recommended to advance to a technical interview."
    elif match_score >= 45:
        fit_label = "Moderate fit"
        recommendation = "Consider for screening with targeted questions on the missing areas."
    elif match_score >= 20:
        fit_label = "Partial fit"
        recommendation = "Significant skill gaps relative to the role; likely lower priority."
    else:
        fit_label = "Low fit"
        recommendation = "Major skill gaps relative to the role; not recommended for this position."

    if matched_skills:
        line_1 = (
            f"{fit_label} ({match_score}/100) with demonstrated alignment in "
            f"{top_matching[0]}, {top_matching[1]}, and {top_matching[2]}."
        )
    else:
        line_1 = (
            f"{fit_label} ({match_score}/100) with minimal direct skill overlap "
            "against the job requirements."
        )
    line_2 = f"Key gaps include {top_missing[0]} and {top_missing[1]}. {recommendation}"
    summary = f"{line_1}\n{line_2}"

    return ScreeningResult(
        match_score=match_score,
        top_matching_skills=top_matching,
        top_missing_skills=top_missing,
        summary=summary,
        engine_used="tfidf_fallback",
    )


def screen_resume(
    job_description: str,
    resume_text: str,
    force_fallback: bool = False,
) -> ScreeningResult:
    """Screen a candidate resume against a job description.

    Uses Gemini structured output when `GEMINI_API_KEY` is configured and
    `force_fallback` is False; falls back automatically to local TF-IDF + skill
    extraction if the key is missing or the Gemini request fails.

    Raises:
        ValueError: If either input is empty or shorter than 20 characters after cleaning.
    """
    cleaned_jd = clean_text(job_description or "")
    cleaned_resume = clean_text(resume_text or "")

    if len(cleaned_jd) < _MIN_INPUT_LENGTH:
        raise ValueError(
            f"Job description must be at least {_MIN_INPUT_LENGTH} characters after cleaning."
        )
    if len(cleaned_resume) < _MIN_INPUT_LENGTH:
        raise ValueError(
            f"Resume text must be at least {_MIN_INPUT_LENGTH} characters after cleaning."
        )

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    model_name = (os.getenv("GEMINI_MODEL") or GEMINI_MODEL).strip()

    if api_key and not force_fallback:
        try:
            return _screen_with_gemini(cleaned_jd, cleaned_resume, api_key, model_name)
        except Exception as exc:
            logger.warning(
                "Gemini screening failed (%s); falling back to local TF-IDF engine.",
                exc,
            )

    return _screen_with_tfidf_fallback(cleaned_jd, cleaned_resume)
