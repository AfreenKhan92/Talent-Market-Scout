"""Deterministic skill extraction and synonym normalization.

The taxonomy below is intentionally explicit and readable. Deterministic
matching runs first; the LLM is only used to discover additional skills, and
its output is normalized with the same function. Every skill keeps the posting
ids that support it.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable, Iterator, TypeVar

from agent.schemas import SkillEvidence

T = TypeVar("T")

# canonical skill -> known aliases
SKILL_ALIASES: dict[str, list[str]] = {
    # Languages
    "Python": ["python", "python3", "python 3"],
    "JavaScript": ["javascript", "java script", "js", "ecmascript", "es6"],
    "TypeScript": ["typescript", "type script", "ts"],
    "Java": ["java"],
    "C#": ["c#", "c sharp", "csharp"],
    "C++": ["c++", "cpp", "c plus plus"],
    ".NET": [".net", "dotnet", "asp.net", "asp net"],
    "Go": ["golang", "go language"],
    "Rust": ["rust"],
    "PHP": ["php"],
    "Ruby": ["ruby", "ruby on rails", "rails"],
    "Scala": ["scala"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift"],
    "R": ["r programming", "r language"],
    "SQL": ["sql", "structured query language"],
    "Bash": ["bash", "shell scripting", "shell script"],
    # Frontend / mobile
    "React": ["react", "react.js", "reactjs"],
    "React Native": ["react native"],
    "Angular": ["angular", "angular.js", "angularjs"],
    "Vue.js": ["vue", "vue.js", "vuejs"],
    "Next.js": ["next.js", "nextjs"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3", "sass", "scss"],
    "Redux": ["redux"],
    "Tailwind CSS": ["tailwind", "tailwind css"],
    "Flutter": ["flutter"],
    "Android": ["android"],
    "iOS": ["ios"],
    "Figma": ["figma"],
    "UX Design": ["ux", "ux design", "user experience", "user experience design"],
    "UI Design": ["ui design", "user interface design"],
    # Backend / architecture
    "Node.js": ["node.js", "nodejs", "node js"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi", "fast api"],
    "Spring Boot": ["spring boot", "springboot", "spring"],
    "Express.js": ["express.js", "expressjs", "express"],
    "REST APIs": ["rest api", "rest apis", "restful api", "restful services", "rest"],
    "GraphQL": ["graphql"],
    "gRPC": ["grpc"],
    "Microservices": ["microservices", "micro services"],
    "API Design": ["api design", "api development"],
    "System Design": ["system design", "distributed systems"],
    # Data stores
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "MySQL": ["mysql"],
    "SQL Server": ["sql server", "mssql"],
    "Oracle": ["oracle database", "oracle db"],
    "MongoDB": ["mongodb", "mongo db", "mongo"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "elastic search", "opensearch"],
    "Cassandra": ["cassandra"],
    "DynamoDB": ["dynamodb", "dynamo db"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "big query"],
    "Redshift": ["redshift"],
    # Cloud / DevOps
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Google Cloud": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker", "containers"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "Ansible": ["ansible"],
    "Jenkins": ["jenkins"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration", "continuous delivery", "continuous deployment"],
    "Git": ["git", "github", "gitlab", "version control"],
    "Linux": ["linux", "unix"],
    "Monitoring": ["monitoring", "observability", "prometheus", "grafana", "datadog"],
    "Serverless": ["serverless", "aws lambda", "lambda functions"],
    # Data engineering / analytics
    "Apache Kafka": ["kafka", "apache kafka"],
    "Apache Spark": ["spark", "apache spark", "pyspark"],
    "Hadoop": ["hadoop"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt", "data build tool"],
    "Databricks": ["databricks"],
    "ETL": ["etl", "elt", "extract transform load"],
    "Data Warehousing": ["data warehouse", "data warehousing"],
    "Data Modeling": ["data modeling", "data modelling"],
    "Data Pipelines": ["data pipeline", "data pipelines"],
    "Data Analysis": ["data analysis", "data analytics", "analytics"],
    "Data Visualization": ["data visualization", "data visualisation", "dashboards", "dashboarding"],
    "Statistics": ["statistics", "statistical analysis", "statistical modeling", "statistical modelling"],
    "Excel": ["excel", "microsoft excel", "advanced excel"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Looker": ["looker", "looker studio"],
    "Google Analytics": ["google analytics", "ga4"],
    "A/B Testing": ["a/b testing", "ab testing", "split testing", "experimentation"],
    "Machine Learning": ["machine learning", "ml", "predictive modeling", "predictive modelling"],
    "Deep Learning": ["deep learning", "neural networks"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision", "opencv"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch", "torch"],
    "scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "LLMs": ["llm", "llms", "large language models", "generative ai", "genai"],
    "MLOps": ["mlops", "model deployment"],
    # Product / delivery
    "Agile": ["agile", "agile methodology", "agile methodologies"],
    "Scrum": ["scrum"],
    "Kanban": ["kanban"],
    "Jira": ["jira"],
    "Project Management": ["project management", "program management"],
    "Product Management": ["product management", "product owner"],
    "Stakeholder Management": ["stakeholder management", "stakeholder engagement"],
    "Business Analysis": ["business analysis", "business analyst"],
    "Requirements Gathering": ["requirements gathering", "requirements analysis"],
    "Change Management": ["change management"],
    "Process Improvement": ["process improvement", "process optimization", "process optimisation"],
    "Quality Assurance": ["quality assurance", "qa", "testing", "test automation"],
    "Selenium": ["selenium"],
    "Cypress": ["cypress"],
    "Playwright": ["playwright"],
    "Unit Testing": ["unit testing", "pytest", "junit", "jest"],
    # Professional / soft skills
    "Communication": ["communication", "communication skills", "verbal communication", "written communication"],
    "Leadership": ["leadership", "team leadership", "people management"],
    "Collaboration": ["collaboration", "teamwork", "team player", "cross-functional"],
    "Problem Solving": ["problem solving", "problem-solving", "analytical skills", "critical thinking"],
    "Mentoring": ["mentoring", "coaching"],
    "Presentation Skills": ["presentation skills", "presentations", "public speaking"],
    "Customer Service": ["customer service", "customer support", "client support"],
    "Negotiation": ["negotiation", "negotiating"],
    "Time Management": ["time management", "prioritization", "prioritisation"],
    "Attention to Detail": ["attention to detail", "detail-oriented", "detail oriented"],
    # Business / marketing
    "Sales": ["sales", "business development"],
    "Digital Marketing": ["digital marketing", "performance marketing"],
    "SEO": ["seo", "search engine optimization", "search engine optimisation"],
    "Content Marketing": ["content marketing", "content strategy"],
    "CRM": ["crm", "salesforce", "hubspot"],
    "Accounting": ["accounting", "bookkeeping"],
    "Financial Analysis": ["financial analysis", "financial modeling", "financial modelling"],
    "Recruiting": ["recruiting", "recruitment", "talent acquisition"],
    "HR Operations": ["hr operations", "human resources"],
    "Supply Chain": ["supply chain", "logistics"],
    "Healthcare": ["healthcare", "clinical"],
}

# Remove accidental duplicate whitespace if this file is edited by hand.
SKILL_ALIASES["Quality Assurance"] = [
    alias.strip() for alias in SKILL_ALIASES["Quality Assurance"]
]

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for canonical, aliases in SKILL_ALIASES.items():
    for alias in aliases:
        _ALIAS_TO_CANONICAL[alias.lower().strip()] = canonical

# Precompile one regex per skill for efficient, boundary-safe matching.
_SKILL_PATTERNS: list[tuple[str, re.Pattern[str]]] = []
for canonical, aliases in SKILL_ALIASES.items():
    ordered = sorted(set(alias.lower() for alias in aliases), key=len, reverse=True)
    joined = "|".join(re.escape(alias) for alias in ordered)
    _SKILL_PATTERNS.append(
        (canonical, re.compile(rf"(?<!\w)(?:{joined})(?!\w)", flags=re.IGNORECASE))
    )
_SKILL_PATTERNS.sort(key=lambda item: item[0])


def clean_skill_text(value: str) -> str:
    """Normalize a raw skill label without changing its meaning."""
    text = value.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9+#./ -]+", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .,-")


def normalize_skill(raw: str) -> str | None:
    """Map a skill/alias to its canonical name.

    Returns None when the text is empty. Unknown skills are returned in a
    readable title case so LLM-discovered skills are preserved.
    """
    cleaned = clean_skill_text(raw)
    if not cleaned:
        return None
    if cleaned in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[cleaned]
    # Handle simple plurals and punctuation variants ("APIs", "React.js").
    singular = cleaned.rstrip("s")
    if singular in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[singular]
    without_suffix = re.sub(r"\s+(skills?|experience|knowledge)$", "", cleaned)
    if without_suffix in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[without_suffix]
    if len(cleaned) <= 2:
        return cleaned.upper()
    return " ".join(word.capitalize() for word in cleaned.split())


def extract_skills_deterministic(text: str | None) -> set[str]:
    """Find known skills in a job description using the alias taxonomy."""
    if not text:
        return set()
    found: set[str] = set()
    for canonical, pattern in _SKILL_PATTERNS:
        if pattern.search(text):
            found.add(canonical)
    return found


def chunked(items: list[T], size: int) -> Iterator[list[T]]:
    """Yield fixed-size batches. Used to keep LLM prompts manageable."""
    if size <= 0:
        raise ValueError("Batch size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def merge_skill_evidence(per_posting: dict[str, set[str]]) -> list[SkillEvidence]:
    """Count each skill once per posting and attach supporting posting ids."""
    counts: dict[str, set[str]] = defaultdict(set)
    for posting_id, skills in per_posting.items():
        for skill in skills:
            canonical = normalize_skill(skill)
            if canonical:
                counts[canonical].add(posting_id)

    total = len(per_posting)
    evidence = [
        SkillEvidence(
            skill=skill,
            posting_count=len(posting_ids),
            share=round(len(posting_ids) / total, 4) if total else 0.0,
            posting_ids=sorted(posting_ids),
        )
        for skill, posting_ids in counts.items()
    ]
    return sorted(evidence, key=lambda item: (-item.posting_count, item.skill))


def skills_from_flat_list(skills: Iterable[str]) -> set[str]:
    """Normalize an iterable of skill labels (used for tests and LLM output)."""
    normalized: set[str] = set()
    for raw in skills:
        canonical = normalize_skill(raw)
        if canonical:
            normalized.add(canonical)
    return normalized
