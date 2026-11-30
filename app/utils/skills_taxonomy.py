"""Curated technical skills taxonomy with canonical names and alias mappings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SkillDefinition:
    """Represents a canonical skill, its category, and matching aliases."""

    canonical: str
    category: str
    aliases: tuple[str, ...]
    case_sensitive_aliases: tuple[str, ...] = ()


SKILLS_TAXONOMY: tuple[SkillDefinition, ...] = (
    # Programming Languages
    SkillDefinition("Python", "programming", ("python", "python3")),
    SkillDefinition("Java", "programming", ("java",)),
    SkillDefinition("C", "programming", (), case_sensitive_aliases=("C",)),
    SkillDefinition("C++", "programming", ("c++", "cpp")),
    SkillDefinition("C#", "programming", ("c#", "c sharp", "csharp")),
    SkillDefinition("JavaScript", "programming", ("javascript", "js", "ecmascript")),
    SkillDefinition("TypeScript", "programming", ("typescript", "ts")),
    SkillDefinition("Go", "programming", ("golang",), case_sensitive_aliases=("Go",)),
    SkillDefinition("R", "programming", (), case_sensitive_aliases=("R",)),
    SkillDefinition("SQL", "programming", ("sql",)),
    # Backend & APIs
    SkillDefinition("FastAPI", "backend", ("fastapi", "fast api")),
    SkillDefinition("Django", "backend", ("django", "django rest framework", "drf")),
    SkillDefinition("Flask", "backend", ("flask",)),
    SkillDefinition("Spring Boot", "backend", ("spring boot", "springboot")),
    SkillDefinition("Node.js", "backend", ("node.js", "nodejs", "node js")),
    SkillDefinition("Express.js", "backend", ("express.js", "expressjs", "express js")),
    SkillDefinition(
        "REST API",
        "backend",
        ("rest api", "rest apis", "restful api", "restful apis", "restful services", "restful web services"),
    ),
    SkillDefinition("GraphQL", "backend", ("graphql",)),
    SkillDefinition("Microservices", "backend", ("microservices", "microservice architecture")),
    SkillDefinition("Pydantic", "backend", ("pydantic",)),
    # Frontend
    SkillDefinition("Angular", "frontend", ("angular", "angularjs")),
    SkillDefinition("React", "frontend", ("react", "reactjs", "react.js")),
    SkillDefinition("HTML", "frontend", ("html", "html5")),
    SkillDefinition("CSS", "frontend", ("css", "css3")),
    SkillDefinition("Tailwind CSS", "frontend", ("tailwind", "tailwind css", "tailwindcss")),
    # Databases & ORM
    SkillDefinition("PostgreSQL", "database", ("postgresql", "postgres")),
    SkillDefinition("MySQL", "database", ("mysql",)),
    SkillDefinition("SQLite", "database", ("sqlite", "sqlite3")),
    SkillDefinition("MongoDB", "database", ("mongodb", "mongo")),
    SkillDefinition("Redis", "database", ("redis",)),
    SkillDefinition("Oracle", "database", ("oracle db", "oracle database", "pl/sql"), case_sensitive_aliases=("Oracle",)),
    SkillDefinition("SQLAlchemy", "database", ("sqlalchemy",)),
    # Cloud & DevOps
    SkillDefinition("AWS", "cloud", ("aws", "amazon web services")),
    SkillDefinition("Azure", "cloud", ("azure", "microsoft azure")),
    SkillDefinition("Google Cloud", "cloud", ("google cloud", "gcp", "google cloud platform")),
    SkillDefinition("Docker", "devops", ("docker", "dockerfile", "docker compose", "docker-compose")),
    SkillDefinition("Kubernetes", "devops", ("kubernetes", "k8s")),
    SkillDefinition(
        "CI/CD",
        "devops",
        ("ci/cd", "ci cd", "continuous integration", "continuous deployment", "continuous delivery"),
    ),
    SkillDefinition("GitHub Actions", "devops", ("github actions",)),
    SkillDefinition("Linux", "devops", ("linux", "ubuntu")),
    SkillDefinition("Terraform", "devops", ("terraform",)),
    SkillDefinition("Nginx", "devops", ("nginx",)),
    # AI, ML & NLP
    SkillDefinition("Machine Learning", "ai_ml", ("machine learning",), case_sensitive_aliases=("ML",)),
    SkillDefinition("Deep Learning", "ai_ml", ("deep learning",)),
    SkillDefinition("NLP", "ai_ml", ("nlp", "natural language processing")),
    SkillDefinition("Generative AI", "ai_ml", ("generative ai", "genai", "gen ai")),
    SkillDefinition("LLMs", "ai_ml", ("llm", "llms", "large language model", "large language models")),
    SkillDefinition("Prompt Engineering", "ai_ml", ("prompt engineering",)),
    SkillDefinition("RAG", "ai_ml", ("retrieval augmented generation", "retrieval-augmented generation"), case_sensitive_aliases=("RAG",)),
    SkillDefinition("PyTorch", "ai_ml", ("pytorch",)),
    SkillDefinition("TensorFlow", "ai_ml", ("tensorflow",)),
    SkillDefinition("Scikit-learn", "ai_ml", ("scikit-learn", "sklearn")),
    SkillDefinition("Pandas", "ai_ml", ("pandas",)),
    SkillDefinition("NumPy", "ai_ml", ("numpy",)),
    SkillDefinition("LangChain", "ai_ml", ("langchain",)),
    SkillDefinition("Gemini API", "ai_ml", ("gemini api", "google gemini", "google-genai")),
    SkillDefinition("OpenAI API", "ai_ml", ("openai", "openai api")),
    # Testing & Developer Tools
    SkillDefinition("Git", "tools", ("git", "github", "gitlab")),
    SkillDefinition("pytest", "testing", ("pytest",)),
    SkillDefinition("Unit Testing", "testing", ("unit testing", "unit tests", "automated testing")),
    SkillDefinition("Postman", "tools", ("postman",)),
    SkillDefinition("OpenAPI / Swagger", "tools", ("swagger", "openapi")),
    SkillDefinition("Agile / Scrum", "tools", ("agile", "scrum")),
)


def build_technical_skills_dict() -> dict[str, list[str]]:
    """Return canonical skills grouped by category."""
    grouped: dict[str, list[str]] = {}
    for entry in SKILLS_TAXONOMY:
        grouped.setdefault(entry.category, []).append(entry.canonical)
    return grouped


TECHNICAL_SKILLS: dict[str, list[str]] = build_technical_skills_dict()
SKILL_CATEGORY_MAP: dict[str, str] = {entry.canonical: entry.category for entry in SKILLS_TAXONOMY}
