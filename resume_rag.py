"""Resume ingestion pipeline: load, section aware chunking, metadata extraction, vector store.

Run `python resume_rag.py build` to index data/resumes into ChromaDB.
"""

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent
RESUME_DIR = ROOT / "data" / "resumes"
STORE_DIR = ROOT / "store"
CHROMA_DIR = STORE_DIR / "chroma"
CORPUS_PATH = STORE_DIR / "corpus.json"

COLLECTION = "resume_chunks"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

MAX_CHUNK_CHARS = 900
OVERLAP_LINES = 1

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}

# Header text on the left, canonical section name on the right. Resumes in the wild use a
# dozen spellings for the same four or five sections.
SECTION_ALIASES = {
    "summary": "summary",
    "professional summary": "summary",
    "profile": "summary",
    "objective": "summary",
    "about": "summary",
    "skills": "skills",
    "technical skills": "skills",
    "core competencies": "skills",
    "technologies": "skills",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "employment history": "experience",
    "projects": "projects",
    "key projects": "projects",
    "selected projects": "projects",
    "education": "education",
    "academics": "education",
    "certifications": "certifications",
    "certificates": "certifications",
    "licenses and certifications": "certifications",
    "awards": "awards",
    "publications": "publications",
    "languages": "languages",
    "interests": "interests",
}

# Canonical skill on the left, surface forms we accept on the right.
SKILL_VOCAB = {
    "Python": ["python"],
    "Java": ["java", "jvm"],
    "JavaScript": ["javascript", "js", "es6"],
    "TypeScript": ["typescript", "ts"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift", "swiftui"],
    "SQL": ["sql", "postgresql", "postgres", "mysql", "t-sql"],
    "Bash": ["bash", "shell scripting"],
    "R": ["r language"],
    "Machine Learning": ["machine learning", "ml", "deep learning", "modelling", "modeling"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "keras"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "MLflow": ["mlflow"],
    "MLOps": ["mlops", "model serving", "drift monitoring", "feature store"],
    "LLM": ["llm", "rag", "embeddings", "sentence embeddings", "transformer"],
    "Statistics": ["statistics", "statistical", "bayesian", "causal inference"],
    "A/B Testing": ["a/b testing", "ab testing", "experimentation", "switchback"],
    "pandas": ["pandas"],
    "Spark": ["spark", "pyspark", "databricks"],
    "Airflow": ["airflow", "dag", "dags"],
    "dbt": ["dbt"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery"],
    "Redshift": ["redshift"],
    "Kafka": ["kafka", "debezium"],
    "Flink": ["flink"],
    "Delta Lake": ["delta lake", "iceberg", "lakehouse"],
    "Spring Boot": ["spring boot", "spring"],
    "Django": ["django"],
    "FastAPI": ["fastapi"],
    "Flask": ["flask"],
    "Celery": ["celery"],
    "REST APIs": ["rest api", "rest apis", "restful"],
    "GraphQL": ["graphql"],
    "gRPC": ["grpc"],
    "Microservices": ["microservice", "microservices"],
    "Redis": ["redis", "memcached"],
    "Elasticsearch": ["elasticsearch", "opensearch"],
    "Cassandra": ["cassandra", "dynamodb"],
    "MongoDB": ["mongodb", "mongo"],
    "React": ["react", "reactjs", "react.js"],
    "Next.js": ["next.js", "nextjs"],
    "Redux": ["redux", "zustand", "state management"],
    "CSS": ["css", "sass", "tailwind"],
    "HTML": ["html", "html5"],
    "Accessibility": ["accessibility", "wcag", "a11y", "axe"],
    "Web Performance": ["core web vitals", "largest contentful paint", "bundle size",
                        "web performance", "lighthouse"],
    "Storybook": ["storybook", "design system"],
    "Android": ["android", "jetpack compose", "compose"],
    "iOS": ["ios", "xcode"],
    "Flutter": ["flutter", "dart"],
    "Firebase": ["firebase"],
    "Kubernetes": ["kubernetes", "k8s", "eks", "helm"],
    "Docker": ["docker", "container", "containers", "containerisation", "containerization"],
    "Terraform": ["terraform", "infrastructure as code"],
    "AWS": ["aws", "sagemaker", "aws glue", "s3", "lambda"],
    "GCP": ["gcp", "google cloud"],
    "Azure": ["azure"],
    "CI/CD": ["ci/cd", "cicd", "jenkins", "github actions", "argocd", "gitops", "continuous integration"],
    "Prometheus": ["prometheus", "grafana", "loki"],
    "Linux": ["linux", "unix"],
    "Test Automation": ["test automation", "automation testing", "regression suite"],
    "Selenium": ["selenium"],
    "Cypress": ["cypress"],
    "Playwright": ["playwright"],
    "Jest": ["jest"],
    "JUnit": ["junit", "testng"],
    "pytest": ["pytest"],
    "API Testing": ["api testing", "postman", "contract test", "contract tests"],
    "Load Testing": ["load test", "load testing", "jmeter", "locust"],
    "Product Strategy": ["product strategy", "roadmap", "roadmapping"],
    "Analytics": ["analytics", "amplitude", "looker", "tableau"],
    "Stakeholder Management": ["stakeholder", "stakeholder management"],
    "User Research": ["user research", "user interviews"],
}

DEGREE_PATTERNS = [
    ("phd", r"\b(ph\.?\s?d|doctorate|doctoral)\b"),
    ("masters", r"\b(m\.?\s?tech|m\.?\s?s\.?|m\.?\s?sc|mca|mba|master'?s?)\b"),
    ("bachelors", r"\b(b\.?\s?tech|b\.?\s?e\.?|b\.?\s?sc|b\.?\s?s\.?|bca|bachelor'?s?)\b"),
]

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s-]?)?\d{10}")
YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years|yrs)", re.I)
MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)?"
# – is the en dash, which plenty of real resumes use for date ranges.
RANGE_RE = re.compile(
    MONTHS + r"\s*(\d{4})\s*[-–to]+\s*"
    r"(present|current|" + MONTHS + r"\s*\d{4})", re.I)


@dataclass
class Chunk:
    chunk_id: str
    resume_id: str
    section: str
    part: int
    text: str


@dataclass
class Resume:
    resume_id: str
    path: str
    name: str
    title: str
    email: str
    phone: str
    location: str
    years_experience: float
    education_level: str
    degrees: list = field(default_factory=list)
    skills: list = field(default_factory=list)
    sections: dict = field(default_factory=dict)
    raw_text: str = ""
    chunks: list = field(default_factory=list)


def read_pdf(path):
    import pdfplumber
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return "\n".join(pages)


def read_docx(path):
    from docx import Document
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def load_text(path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = read_pdf(path)
    elif suffix == ".docx":
        text = read_docx(path)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
    text = text.replace("\r\n", "\n").replace("•", "-")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iter_resumes(directory=RESUME_DIR):
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            yield path


def match_section_header(line):
    cleaned = re.sub(r"[^a-z& ]", "", line.strip().lower()).strip()
    if not cleaned or len(cleaned.split()) > 3:
        return None
    return SECTION_ALIASES.get(cleaned)


def split_sections(text):
    """Returns an ordered dict of canonical section name to its body text."""
    lines = text.split("\n")
    sections = {}
    current = "header"
    buffer = []
    for line in lines:
        header = match_section_header(line)
        if header:
            if buffer:
                sections.setdefault(current, []).extend(buffer)
            current = header
            buffer = []
            continue
        buffer.append(line)
    if buffer:
        sections.setdefault(current, []).extend(buffer)
    return {name: "\n".join(body).strip()
            for name, body in sections.items() if "\n".join(body).strip()}


def is_entry_start(line):
    return bool(line) and not line.startswith("-") and not line.startswith("*")


def pack_section(section, body, resume_id):
    """Splits one section into chunks, keeping bullet groups with the job title above them."""
    lines = [ln.strip() for ln in body.split("\n") if ln.strip()]
    groups = []
    current = []
    for line in lines:
        # A new non bullet line after some bullets means a new job or project entry.
        if is_entry_start(line) and any(ln.startswith("-") for ln in current):
            groups.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        groups.append(current)

    chunks = []
    buffer = []
    for group in groups:
        candidate = buffer + group
        if buffer and len("\n".join(candidate)) > MAX_CHUNK_CHARS:
            chunks.append(buffer)
            buffer = (buffer[-OVERLAP_LINES:] if OVERLAP_LINES and len(buffer) > 1 else []) + group
        else:
            buffer = candidate
    if buffer:
        chunks.append(buffer)

    out = []
    for i, lines_in_chunk in enumerate(chunks):
        text = "\n".join(lines_in_chunk).strip()
        if not text:
            continue
        out.append(Chunk(
            chunk_id="{}::{}::{}".format(resume_id, section, i),
            resume_id=resume_id,
            section=section,
            part=i,
            # The section name goes into the embedded text so a chunk carries its own context.
            text="[{}] {}".format(section.upper(), text),
        ))
    return out


def chunk_resume(resume_id, sections):
    chunks = []
    for section, body in sections.items():
        if section == "header":
            continue
        chunks.extend(pack_section(section, body, resume_id))
    return chunks


def extract_skills(text):
    lowered = text.lower()
    found = []
    for canonical, aliases in SKILL_VOCAB.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9+#.]){}(?![a-z0-9+#])".format(re.escape(alias))
            if re.search(pattern, lowered):
                found.append(canonical)
                break
    return sorted(found)


def extract_years(text, sections):
    """Prefers an explicit claim in the summary, falls back to summing date ranges."""
    claimed = 0
    for source in (sections.get("summary", ""), sections.get("header", "")):
        for match in YEARS_RE.finditer(source):
            claimed = max(claimed, int(match.group(1)))

    spans = []
    for match in RANGE_RE.finditer(sections.get("experience", "") or text):
        start = int(match.group(1))
        end_raw = match.group(2).lower()
        end = 2026 if end_raw.startswith(("present", "current")) else int(re.search(r"\d{4}", end_raw).group())
        if 1980 < start <= end <= 2030:
            spans.append((start, end))

    merged = 0
    for start, end in sorted(spans):
        merged = max(merged, end) if merged else end
    computed = 0
    if spans:
        earliest = min(s for s, _ in spans)
        latest = max(e for _, e in spans)
        computed = latest - earliest

    if claimed:
        return float(claimed)
    return float(computed)


def extract_education(text):
    lowered = text.lower()
    degrees = []
    level = "unknown"
    for name, pattern in DEGREE_PATTERNS:
        if re.search(pattern, lowered):
            degrees.append(name)
            if level == "unknown":
                level = name
    for line in text.split("\n"):
        if re.search(r"(ph\.?\s?d|m\.?\s?tech|m\.?\s?s\.?|mca|mba|b\.?\s?tech|b\.?\s?e\.?|b\.?\s?sc)",
                     line, re.I) and len(line) < 120:
            degrees.append(line.strip())
    ordered = [d for d in ("phd", "masters", "bachelors") if d in degrees]
    return (ordered[0] if ordered else "unknown"), [d for d in degrees if d not in ("phd", "masters", "bachelors")]


def looks_like_name(line):
    words = line.split()
    if not 1 < len(words) <= 4:
        return False
    if "@" in line or any(ch.isdigit() for ch in line):
        return False
    return all(w[0].isupper() for w in words if w[:1].isalpha())


def extract_identity(text, sections, fallback):
    header = sections.get("header", "")
    lines = [ln.strip() for ln in (header or text).split("\n") if ln.strip()]
    name = fallback
    for line in lines[:4]:
        if looks_like_name(line):
            name = line
            break
    title, location = "", ""
    for line in lines[:5]:
        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            for part in parts:
                if "@" in part or part.startswith("+") or "linkedin" in part.lower():
                    continue
                if re.search(r"(,\s*[A-Z]{2}$)|India|Germany|Canada|Netherlands|Singapore|Remote", part):
                    location = location or part
                elif not title and part != name:
                    title = part
            break
    email = (EMAIL_RE.search(text) or [""])[0] if EMAIL_RE.search(text) else ""
    phone_match = PHONE_RE.search(text)
    return name, title, email, (phone_match.group() if phone_match else ""), location


def parse_resume(path):
    text = load_text(path)
    sections = split_sections(text)
    fallback_name = path.stem.replace("_", " ").title()
    name, title, email, phone, location = extract_identity(text, sections, fallback_name)
    level, degrees = extract_education(sections.get("education", "") or text)
    resume = Resume(
        resume_id=path.name,
        path=str(path.relative_to(ROOT)).replace("\\", "/"),
        name=name,
        title=title,
        email=email,
        phone=phone,
        location=location,
        years_experience=extract_years(text, sections),
        education_level=level,
        degrees=degrees,
        skills=extract_skills(text),
        sections=sections,
        raw_text=text,
    )
    resume.chunks = chunk_resume(resume.resume_id, sections)
    return resume


class Embedder:
    def __init__(self, model_name=EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def documents(self, texts, batch_size=32):
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()

    def queries(self, texts):
        prefixed = [QUERY_PREFIX + t for t in texts]
        return self.model.encode(prefixed, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()


_EMBEDDERS = {}


def get_embedder(model_name=EMBED_MODEL):
    """Cached so repeated builds and notebook cells do not reload the weights each time."""
    if model_name not in _EMBEDDERS:
        _EMBEDDERS[model_name] = Embedder(model_name)
    return _EMBEDDERS[model_name]


def chroma_client():
    import chromadb
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def build_index(resume_dir=RESUME_DIR, verbose=True):
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    resumes = []
    for path in iter_resumes(resume_dir):
        try:
            resumes.append(parse_resume(path))
        except Exception as exc:
            print("skipped {}: {}".format(path.name, exc), file=sys.stderr)
    parse_secs = time.perf_counter() - t0
    if not resumes:
        raise SystemExit("no resumes found in {}. run build_dataset.py first".format(resume_dir))

    chunks = [c for r in resumes for c in r.chunks]
    tm = time.perf_counter()
    embedder = get_embedder()
    model_secs = time.perf_counter() - tm
    t1 = time.perf_counter()
    vectors = embedder.documents([c.text for c in chunks])
    embed_secs = time.perf_counter() - t1

    by_id = {r.resume_id: r for r in resumes}
    metadatas = []
    for chunk in chunks:
        r = by_id[chunk.resume_id]
        metadatas.append({
            "resume_id": r.resume_id,
            "resume_path": r.path,
            "candidate_name": r.name,
            "current_title": r.title,
            "location": r.location,
            "section": chunk.section,
            "part": chunk.part,
            "years_experience": r.years_experience,
            "education_level": r.education_level,
            "skills": ", ".join(r.skills),
        })

    client = chroma_client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    t2 = time.perf_counter()
    step = 200
    for i in range(0, len(chunks), step):
        collection.add(
            ids=[c.chunk_id for c in chunks[i:i + step]],
            documents=[c.text for c in chunks[i:i + step]],
            embeddings=vectors[i:i + step],
            metadatas=metadatas[i:i + step],
        )
    store_secs = time.perf_counter() - t2

    corpus = {
        "model": embedder.model_name,
        "chunk_chars": MAX_CHUNK_CHARS,
        "resumes": [{k: v for k, v in asdict(r).items() if k != "chunks"} for r in resumes],
        "chunks": [asdict(c) for c in chunks],
        "timings": {
            "parse_seconds": round(parse_secs, 3),
            "model_load_seconds": round(model_secs, 3),
            "embed_seconds": round(embed_secs, 3),
            "store_seconds": round(store_secs, 3),
            "total_seconds": round(time.perf_counter() - t0, 3),
        },
    }
    CORPUS_PATH.write_text(json.dumps(corpus, indent=2), encoding="utf-8")

    if verbose:
        print("indexed {} resumes into {} chunks".format(len(resumes), len(chunks)))
        print("parse {:.2f}s | model load {:.2f}s | embed {:.2f}s | store {:.2f}s".format(
            parse_secs, model_secs, embed_secs, store_secs))
        print("chroma at {}".format(CHROMA_DIR))
    return corpus


def load_corpus():
    if not CORPUS_PATH.exists():
        raise SystemExit("index not built. run: python resume_rag.py build")
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def get_collection():
    return chroma_client().get_collection(COLLECTION)


def print_stats():
    corpus = load_corpus()
    resumes = corpus["resumes"]
    chunks = corpus["chunks"]
    per_section = {}
    for chunk in chunks:
        per_section[chunk["section"]] = per_section.get(chunk["section"], 0) + 1
    lengths = [len(c["text"]) for c in chunks]
    skill_counts = {}
    for r in resumes:
        for skill in r["skills"]:
            skill_counts[skill] = skill_counts.get(skill, 0) + 1

    print("resumes: {}".format(len(resumes)))
    print("chunks: {} (avg {} chars, max {})".format(
        len(chunks), sum(lengths) // len(lengths), max(lengths)))
    print("chunks per section: {}".format(
        ", ".join("{} {}".format(k, v) for k, v in sorted(per_section.items(), key=lambda x: -x[1]))))
    print("years of experience: min {:.0f}, median {:.0f}, max {:.0f}".format(
        min(r["years_experience"] for r in resumes),
        sorted(r["years_experience"] for r in resumes)[len(resumes) // 2],
        max(r["years_experience"] for r in resumes)))
    print("education: {}".format(", ".join(
        "{} {}".format(lvl, sum(1 for r in resumes if r["education_level"] == lvl))
        for lvl in ("phd", "masters", "bachelors", "unknown"))))
    top = sorted(skill_counts.items(), key=lambda x: -x[1])[:12]
    print("most common skills: {}".format(", ".join("{} ({})".format(k, v) for k, v in top)))


def show_resume(resume_id):
    corpus = load_corpus()
    match = next((r for r in corpus["resumes"] if resume_id.lower() in r["resume_id"].lower()), None)
    if not match:
        raise SystemExit("no resume matching {}".format(resume_id))
    print(json.dumps({k: v for k, v in match.items() if k not in ("raw_text", "sections")}, indent=2))
    print("\nsections: {}".format(", ".join(match["sections"].keys())))
    for chunk in corpus["chunks"]:
        if chunk["resume_id"] == match["resume_id"]:
            print("\n--- {} ---\n{}".format(chunk["chunk_id"], chunk["text"][:400]))


def quick_search(query, k=5):
    collection = get_collection()
    embedder = get_embedder()
    t0 = time.perf_counter()
    result = collection.query(query_embeddings=embedder.queries([query]), n_results=k)
    took = (time.perf_counter() - t0) * 1000
    print('query: "{}" ({} ms)\n'.format(query, round(took, 1)))
    for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        print("{:.3f}  {} [{}]".format(1 - dist, meta["candidate_name"], meta["section"]))
        print("       {}\n".format(doc[:180].replace("\n", " ")))


def main():
    parser = argparse.ArgumentParser(description="resume RAG index")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("build", help="parse, chunk, embed and store all resumes")
    sub.add_parser("stats", help="summarise the built index")
    show = sub.add_parser("show", help="dump one parsed resume with its chunks")
    show.add_argument("resume_id")
    search = sub.add_parser("search", help="quick vector search sanity check")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    if args.command == "build":
        build_index()
    elif args.command == "stats":
        print_stats()
    elif args.command == "show":
        show_resume(args.resume_id)
    elif args.command == "search":
        quick_search(args.query, args.k)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
