"""Generates the synthetic resume and job description dataset used by the RAG demo."""

import json
import random
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).parent
RESUME_DIR = ROOT / "data" / "resumes"
JOB_DIR = ROOT / "data" / "jobs"

CITIES = [
    "Bengaluru, India", "Pune, India", "Hyderabad, India", "Gurugram, India",
    "Chennai, India", "Berlin, Germany", "Austin, TX", "Toronto, Canada",
    "Amsterdam, Netherlands", "Singapore",
]

COMPANIES = [
    "Zeta Payments", "Northwind Analytics", "Cygnus Retail", "Helios Health",
    "Bluepeak Logistics", "Orbital Media", "Finlark", "Trailhead Mobility",
    "Vertex Insure", "Kalpataru Systems", "Nimbus Grid", "Sunbird Telecom",
]

DEGREES = {
    "phd": ["Ph.D. in Computer Science", "Ph.D. in Statistics"],
    "masters": [
        "M.Tech in Computer Science", "M.S. in Data Science", "MCA",
        "M.S. in Software Engineering",
    ],
    "bachelors": [
        "B.Tech in Computer Science", "B.E. in Information Technology",
        "B.Sc in Mathematics and Computing", "B.Tech in Electronics",
    ],
}

SCHOOLS = [
    "IIT Kanpur", "BITS Pilani", "NIT Trichy", "VIT Vellore",
    "Delhi Technological University", "TU Munich", "University of Waterloo",
    "Manipal Institute of Technology",
]

# Each role carries its own skill pool, bullet phrasing and project blurbs so the corpus
# is not one template with the nouns swapped out.
ROLES = {
    "ml_engineer": {
        "titles": ["Machine Learning Engineer", "Senior ML Engineer", "Applied Scientist"],
        "core": ["Python", "PyTorch", "scikit-learn", "Machine Learning", "MLflow", "SQL"],
        "extra": ["TensorFlow", "Airflow", "Docker", "AWS SageMaker", "Kubernetes", "Spark",
                  "Feature Store", "ONNX", "Weights and Biases", "Ray"],
        "bullets": [
            "Owned the churn propensity model that scores {n}M customers nightly, lifting campaign conversion by {p}%",
            "Cut model training time from {h} hours to under {m} minutes by moving the feature pipeline to Spark",
            "Built an offline to online feature parity check that caught {k} silent training serving skews in one quarter",
            "Shipped a gradient boosted ranker for search relevance, improving NDCG at 10 by {p}%",
            "Set up drift monitoring with population stability index alerts routed to PagerDuty",
            "Reduced inference p99 latency from {h}00ms to {m}ms with ONNX quantisation",
        ],
        "projects": [
            "Resume to role matcher using sentence embeddings and a FAISS index, served behind FastAPI",
            "Demand forecasting service for {c} SKUs combining Prophet baselines with a LightGBM residual model",
            "Image dedup pipeline over 40TB of catalogue photos using perceptual hashing and a Siamese network",
        ],
    },
    "data_scientist": {
        "titles": ["Data Scientist", "Senior Data Scientist", "Product Data Scientist"],
        "core": ["Python", "SQL", "Statistics", "pandas", "A/B Testing", "Machine Learning"],
        "extra": ["R", "Tableau", "Looker", "Causal Inference", "PySpark", "Bayesian Methods",
                  "dbt", "Snowflake", "Time Series"],
        "bullets": [
            "Designed and read out {k} experiments per quarter for the growth pod, including two pricing tests",
            "Built the north star metric tree that the leadership review has run on for {y} quarters",
            "Found a {p}% revenue leak in the checkout funnel through cohort and session level analysis",
            "Replaced a rules based fraud filter with a logistic model, dropping false positives by {p}%",
            "Wrote the switchback design used for all marketplace supply experiments",
        ],
        "projects": [
            "Uplift modelling study on {c} users to decide who should receive a retention voucher",
            "Bayesian hierarchical model for store level price elasticity across 14 regions",
            "Self serve cohort dashboard in Looker that cut ad hoc analyst requests by half",
        ],
    },
    "backend_java": {
        "titles": ["Backend Engineer", "Senior Backend Engineer", "Software Engineer II"],
        "core": ["Java", "Spring Boot", "Microservices", "PostgreSQL", "Kafka", "REST APIs"],
        "extra": ["Redis", "Hibernate", "gRPC", "Kubernetes", "Elasticsearch", "JUnit",
                  "Maven", "Cassandra", "RabbitMQ", "Docker"],
        "bullets": [
            "Broke a {y} year old payments monolith into {k} Spring Boot services with a zero downtime cutover",
            "Handled {n}k requests per second on the order service by adding Redis read through caching",
            "Moved cross service messaging to Kafka with exactly once semantics for settlement events",
            "Brought p99 latency on the catalogue API from {h}00ms down to {m}ms",
            "Raised unit test coverage on the ledger module from 4{p}% to 87%",
        ],
        "projects": [
            "Idempotent refund service that reconciles against the PSP ledger every 15 minutes",
            "Multi tenant rate limiter as a Spring filter backed by Redis token buckets",
            "Event sourced audit trail for regulatory reporting with {c} events per day",
        ],
    },
    "backend_python": {
        "titles": ["Backend Engineer", "Platform Engineer", "Senior Software Engineer"],
        "core": ["Python", "Django", "FastAPI", "PostgreSQL", "REST APIs", "Celery"],
        "extra": ["Redis", "Docker", "AWS", "GraphQL", "SQLAlchemy", "pytest",
                  "Terraform", "RabbitMQ", "Kubernetes", "gRPC"],
        "bullets": [
            "Led the FastAPI rewrite of the notification service, now sending {n}M messages a month",
            "Killed {k} N+1 query hotspots found through pg_stat_statements, halving median response time",
            "Introduced Celery based retry semantics that dropped webhook delivery failures by {p}%",
            "Wrote the async ingestion layer that handles {n}k concurrent websocket clients",
            "Owned the migration from Django 3 to Django 5 across {k} repositories",
        ],
        "projects": [
            "Internal feature flag service with a Postgres backed audit log and a small React console",
            "Document extraction API over invoices using pdfplumber with a rules first, model second fallback",
            "Job scheduler with cron expressions, backpressure and dead letter handling",
        ],
    },
    "frontend": {
        "titles": ["Frontend Engineer", "Senior Frontend Engineer", "UI Engineer"],
        "core": ["JavaScript", "TypeScript", "React", "CSS", "HTML", "Redux"],
        "extra": ["Next.js", "Webpack", "Jest", "Cypress", "GraphQL", "Tailwind CSS",
                  "Storybook", "Accessibility", "Vite", "React Native"],
        "bullets": [
            "Rebuilt the checkout flow in Next.js, moving Largest Contentful Paint from {h}.4s to 1.2s",
            "Set up the design system in Storybook, now used by {k} product teams",
            "Cut the main bundle by {p}% with route level code splitting and dependency pruning",
            "Took the booking funnel to WCAG 2.1 AA and wired axe checks into CI",
            "Added Cypress coverage for the top {k} user journeys, catching regressions before release",
        ],
        "projects": [
            "Offline first field survey app with IndexedDB sync and conflict resolution",
            "Realtime dashboard rendering {c} points per second on canvas without dropping frames",
            "Micro frontend shell using module federation for three independently deployed teams",
        ],
    },
    "data_engineer": {
        "titles": ["Data Engineer", "Senior Data Engineer", "Analytics Engineer"],
        "core": ["Python", "SQL", "Spark", "Airflow", "dbt", "Snowflake"],
        "extra": ["Kafka", "AWS Glue", "Databricks", "Delta Lake", "Redshift", "Terraform",
                  "BigQuery", "Flink", "Iceberg"],
        "bullets": [
            "Own {k} Airflow DAGs feeding the warehouse, holding SLA hit rate above 99.5%",
            "Cut Snowflake spend by {p}% through clustering keys and warehouse right sizing",
            "Built change data capture from {k} Postgres shards into Delta Lake using Debezium",
            "Standardised {n}00 dbt models with tests and exposures, ending the metric duplication problem",
            "Migrated batch ETL to structured streaming, dropping data freshness from 6 hours to 4 minutes",
        ],
        "projects": [
            "Lakehouse layout with bronze silver gold zones and Iceberg table maintenance jobs",
            "Data quality service running {c} assertions nightly with Slack routing per data owner",
            "Cost attribution pipeline that charges warehouse credits back to the requesting team",
        ],
    },
    "devops": {
        "titles": ["DevOps Engineer", "Site Reliability Engineer", "Platform SRE"],
        "core": ["Kubernetes", "Terraform", "AWS", "Docker", "CI/CD", "Linux"],
        "extra": ["Prometheus", "Grafana", "Ansible", "Jenkins", "ArgoCD", "Helm",
                  "GitHub Actions", "Istio", "Python", "Bash"],
        "bullets": [
            "Run {k} EKS clusters across three regions with GitOps delivery through ArgoCD",
            "Brought deploy frequency from weekly to {k} times a day with trunk based CI",
            "Cut the cloud bill by {p}% using spot node pools and right sized resource requests",
            "Wrote the Terraform modules every product team now uses to stand up an environment",
            "Reduced mean time to recovery from {h} hours to {m} minutes with runbooks and better alerts",
        ],
        "projects": [
            "Blue green deploy controller for stateful services with automated rollback on SLO burn",
            "Central observability stack with Prometheus, Loki and {c} recording rules",
            "Secret rotation pipeline using Vault dynamic credentials for all Postgres access",
        ],
    },
    "mobile": {
        "titles": ["Android Engineer", "Mobile Engineer", "Senior Mobile Engineer"],
        "core": ["Kotlin", "Android", "Jetpack Compose", "Coroutines", "REST APIs", "Room"],
        "extra": ["Java", "Swift", "SwiftUI", "Flutter", "Firebase", "Dagger",
                  "CI/CD", "Espresso", "Kotlin Multiplatform"],
        "bullets": [
            "Shipped the Compose rewrite of the home tab to {n}M monthly active users",
            "Brought cold start from {h}.2s to 1.4s by deferring non critical initialisation",
            "Dropped crash affected sessions by {p}% through a stricter lifecycle audit",
            "Set up the release train with staged rollouts and automated regression suites",
            "Cut app size by {p}% using dynamic feature modules",
        ],
        "projects": [
            "Offline wallet with encrypted Room storage and background sync on connectivity change",
            "In app video player with adaptive bitrate for low bandwidth markets",
            "Shared Kotlin Multiplatform networking layer used by both Android and iOS apps",
        ],
    },
    "qa": {
        "titles": ["QA Engineer", "SDET", "Automation Test Engineer"],
        "core": ["Selenium", "Python", "Test Automation", "API Testing", "Postman", "SQL"],
        "extra": ["Cypress", "JMeter", "Appium", "Playwright", "Jenkins", "TestNG",
                  "Java", "Docker", "Locust"],
        "bullets": [
            "Built a regression suite of {n}00 automated cases, cutting release testing from 5 days to {m} hours",
            "Set up contract tests between {k} services that catch breaking schema changes at PR time",
            "Ran load tests to {n}k concurrent users and found the connection pool ceiling before launch",
            "Cut the flaky test rate from 1{p}% to under 2% by fixing waits and test data isolation",
        ],
        "projects": [
            "Playwright based visual regression harness with per component screenshot baselines",
            "Test data factory service that seeds isolated tenants for every CI run",
        ],
    },
    "product": {
        "titles": ["Product Manager", "Senior Product Manager", "Technical Product Manager"],
        "core": ["Product Strategy", "Roadmapping", "SQL", "Stakeholder Management",
                 "A/B Testing", "Analytics"],
        "extra": ["Figma", "Jira", "User Research", "Pricing", "Go To Market", "Amplitude"],
        "bullets": [
            "Owned the payments roadmap for a {n}M user product across {k} squads",
            "Grew activation by {p}% by reordering the onboarding flow after {k} user interviews",
            "Ran the pricing rework that moved gross margin up 4 points",
            "Wrote the specs and metrics for the partner API that now carries {p}% of volume",
        ],
        "projects": [
            "Zero to one launch of a lending product with an embedded underwriting partner",
            "Merchant self serve dashboard that removed {c} support tickets a month",
        ],
    },
}

SUMMARIES = {
    "ml_engineer": "{t} with {y} years building and shipping production machine learning systems. Comfortable owning a model end to end, from feature pipeline to monitoring.",
    "data_scientist": "{t} with {y} years turning messy product data into decisions. Strongest in experimentation and causal questions where the answer changes a roadmap.",
    "backend_java": "{t} with {y} years on JVM services at scale. Enjoys the unglamorous parts, idempotency, retries and clean service boundaries.",
    "backend_python": "{t} with {y} years building Python services and the tooling around them. Bias towards small, well tested services over frameworks.",
    "frontend": "{t} with {y} years shipping user facing web products. Cares about performance budgets and accessibility as much as pixel accuracy.",
    "data_engineer": "{t} with {y} years building batch and streaming pipelines. Treats data contracts and cost as first class concerns.",
    "devops": "{t} with {y} years running production infrastructure. Prefers boring, reproducible platforms that product teams can self serve.",
    "mobile": "{t} with {y} years on native mobile apps used by millions. Focused on startup time, crash rates and release safety.",
    "qa": "{t} with {y} years in test automation. Believes a slow flaky suite is worse than no suite at all.",
    "product": "{t} with {y} years shipping fintech and marketplace products. Works close to engineering and writes the metrics before the spec.",
}

CERTS = [
    "AWS Certified Solutions Architect", "Google Professional Data Engineer",
    "Certified Kubernetes Administrator", "Deep Learning Specialization, Coursera",
    "Databricks Certified Data Engineer Associate", "ISTQB Advanced Test Analyst",
    "Certified Scrum Product Owner",
]

FIRST = ["Aarav", "Priya", "Rohan", "Meera", "Kabir", "Ananya", "Vikram", "Sneha", "Arjun",
         "Divya", "Nikhil", "Ishita", "Karthik", "Tanvi", "Siddharth", "Neha", "Rahul",
         "Aditi", "Manish", "Pooja", "Daniel", "Laura", "Chen", "Miguel", "Fatima",
         "Jonas", "Aisha", "Marcus", "Yuki", "Elena", "Omar", "Grace", "Ravi"]

LAST = ["Sharma", "Iyer", "Mehta", "Reddy", "Nair", "Kapoor", "Bose", "Rao", "Chatterjee",
        "Verma", "Joshi", "Gupta", "Menon", "Desai", "Krishnan", "Bhat", "Singh",
        "Pillai", "Kulkarni", "Shah", "Okafor", "Novak", "Wei", "Alvarez", "Haddad",
        "Fischer", "Bello", "Okonkwo", "Tanaka", "Petrova", "Farouk", "Adeyemi", "Lin"]


def fill(text, rng):
    swaps = {
        "{n}": rng.choice(["2", "3", "5", "8", "12"]),
        "{p}": rng.choice(["12", "18", "22", "27", "31", "40"]),
        "{h}": rng.choice(["2", "3", "4", "6"]),
        "{m}": rng.choice(["20", "35", "45", "90"]),
        "{k}": rng.choice(["3", "4", "6", "9", "14"]),
        "{y}": rng.choice(["2", "3", "5", "7"]),
        "{c}": rng.choice(["1.2M", "300k", "45k", "2M"]),
    }
    for token, value in swaps.items():
        text = text.replace(token, value)
    return text


def experience_block(role, years, rng):
    spec = ROLES[role]
    lines = []
    end_year = 2026
    remaining = years
    stints = 1 if years <= 3 else (2 if years <= 7 else 3)
    for i in range(stints):
        span = max(1, round(remaining / (stints - i)))
        start_year = end_year - span
        if i == 0:
            title = spec["titles"][min(1, len(spec["titles"]) - 1)] if years >= 6 else spec["titles"][0]
        else:
            title = rng.choice(spec["titles"])
        period = "{} {} - {}".format(
            rng.choice(["Jan", "Mar", "Jun", "Aug"]), start_year,
            "Present" if i == 0 else "{} {}".format(rng.choice(["Feb", "Apr", "Jul", "Nov"]), end_year))
        lines.append("{}, {} | {}".format(title, rng.choice(COMPANIES), period))
        for bullet in rng.sample(spec["bullets"], k=min(3, len(spec["bullets"]))):
            lines.append("- " + fill(bullet, rng))
        lines.append("")
        end_year = start_year
        remaining -= span
    return "\n".join(lines).strip()


def make_resume(idx, role, years, degree_level, rng):
    spec = ROLES[role]
    name = "{} {}".format(FIRST[idx % len(FIRST)], LAST[(idx * 7) % len(LAST)])
    handle = name.lower().replace(" ", ".")
    title = spec["titles"][0] if years < 6 else spec["titles"][min(1, len(spec["titles"]) - 1)]
    skills = spec["core"] + rng.sample(spec["extra"], k=rng.choice([3, 4, 5]))
    grad = 2026 - years - rng.choice([0, 1])

    parts = [
        name,
        "{} | {} | {}@example.com | +91 9{}".format(
            title, rng.choice(CITIES), handle, rng.randint(100000000, 899999999)),
        "linkedin.com/in/" + handle.replace(".", "-"),
        "",
        "SUMMARY",
        SUMMARIES[role].format(t=title, y=years),
        "",
        "SKILLS",
        ", ".join(skills),
        "",
        "EXPERIENCE",
        experience_block(role, years, rng),
        "",
        "PROJECTS",
    ]
    for project in rng.sample(spec["projects"], k=min(2, len(spec["projects"]))):
        parts.append("- " + fill(project, rng))
    parts += [
        "",
        "EDUCATION",
        "{}, {}, {}".format(rng.choice(DEGREES[degree_level]), rng.choice(SCHOOLS), grad),
    ]
    if degree_level != "bachelors":
        parts.append("{}, {}, {}".format(
            rng.choice(DEGREES["bachelors"]), rng.choice(SCHOOLS), grad - 2))
    if rng.random() < 0.55:
        parts += ["", "CERTIFICATIONS", "- " + rng.choice(CERTS)]

    return name, "\n".join(parts)


def write_txt(path, text):
    path.write_text(text, encoding="utf-8")


def write_docx(path, text):
    doc = Document()
    for line in text.split("\n"):
        if not line.strip():
            doc.add_paragraph("")
        elif line.isupper() and len(line.split()) <= 2:
            doc.add_heading(line.title(), level=2)
        else:
            doc.add_paragraph(line)
    doc.save(str(path))


def write_pdf(path, text):
    body = getSampleStyleSheet()["BodyText"]
    body.leading = 13
    story = []
    for line in text.split("\n"):
        if not line.strip():
            story.append(Spacer(1, 6))
        elif line.isupper() and len(line.split()) <= 2:
            story.append(Paragraph("<b>{}</b>".format(line), body))
        else:
            story.append(Paragraph(line.replace("&", "and"), body))
    SimpleDocTemplate(str(path), pagesize=LETTER, topMargin=40, bottomMargin=40).build(story)


# role, years of experience, highest degree. Deliberately uneven so the must-have filters
# in job_matcher have something to actually reject.
PLAN = [
    ("ml_engineer", 8, "masters"), ("ml_engineer", 6, "phd"), ("ml_engineer", 3, "bachelors"),
    ("ml_engineer", 11, "masters"), ("ml_engineer", 2, "masters"),
    ("data_scientist", 7, "phd"), ("data_scientist", 4, "masters"),
    ("data_scientist", 9, "masters"), ("data_scientist", 2, "bachelors"),
    ("backend_java", 9, "bachelors"), ("backend_java", 5, "bachelors"),
    ("backend_java", 12, "masters"), ("backend_java", 3, "bachelors"),
    ("backend_python", 7, "bachelors"), ("backend_python", 4, "masters"),
    ("backend_python", 10, "bachelors"), ("backend_python", 2, "bachelors"),
    ("frontend", 6, "bachelors"), ("frontend", 3, "bachelors"),
    ("frontend", 9, "masters"), ("frontend", 4, "bachelors"),
    ("data_engineer", 8, "masters"), ("data_engineer", 5, "bachelors"),
    ("data_engineer", 3, "bachelors"),
    ("devops", 10, "bachelors"), ("devops", 6, "bachelors"), ("devops", 4, "masters"),
    ("mobile", 7, "bachelors"), ("mobile", 4, "bachelors"),
    ("qa", 8, "bachelors"), ("qa", 3, "bachelors"),
    ("product", 9, "masters"), ("product", 5, "bachelors"),
]

JOBS = {
    "jd_ml_platform": {
        "title": "Senior Machine Learning Engineer",
        "relevant_roles": ["ml_engineer", "data_scientist"],
        "text": """Senior Machine Learning Engineer
Zeta Payments | Bengaluru, India (hybrid)

About the role
We are building the risk and personalisation models that sit in the transaction path for
millions of payments a day. You will own models end to end, which here means the feature
pipeline, the training job, the serving path and the monitoring that wakes you up.

What you will do
- Design and ship production models for fraud scoring and merchant recommendations
- Build reliable feature pipelines and keep offline and online features in parity
- Take models to production yourself using Docker and our Kubernetes based serving stack
- Set up drift and performance monitoring, and act on what it tells you

Must have
- 5+ years of Python in production, not just notebooks
- Strong machine learning fundamentals with PyTorch or TensorFlow
- Experience with SQL and large scale data processing such as Spark
- Comfort with MLOps tooling, for example MLflow, Airflow or an equivalent

Nice to have
- Recommendation or ranking systems
- AWS SageMaker, Ray, or low latency model serving
- A masters or PhD in a quantitative field
""",
    },
    "jd_backend_payments": {
        "title": "Backend Engineer, Payments Platform",
        "relevant_roles": ["backend_java", "backend_python"],
        "text": """Backend Engineer, Payments Platform
Finlark | Pune, India

The team owns settlement, refunds and the ledger. Correctness matters more than raw
throughput here, though we need both.

Responsibilities
- Build and operate microservices that move money, with strong idempotency guarantees
- Work with Kafka for event driven flows between services
- Model data carefully in PostgreSQL and keep migrations boring
- Own your services in production, including on call

Must have
- 4+ years building backend services with Java and Spring Boot, or a Python equivalent
- Solid grasp of REST API design and microservice boundaries
- PostgreSQL or another relational database at scale
- Experience with Docker and container orchestration

Nice to have
- Kafka, Redis, gRPC
- Payments, ledgers, or any domain where reconciliation is part of the job
""",
    },
    "jd_frontend_growth": {
        "title": "Senior Frontend Engineer, Growth",
        "relevant_roles": ["frontend"],
        "text": """Senior Frontend Engineer, Growth
Orbital Media | Remote (India or EU)

We want someone to own the acquisition and onboarding surfaces of our web product.
Performance and accessibility are requirements here, not polish.

What you will do
- Build and maintain conversion critical flows in React and Next.js
- Hold a performance budget and defend it in code review
- Extend our design system and its Storybook documentation
- Write Cypress and Jest coverage for the journeys that pay the bills

Must have
- 5+ years of frontend engineering with JavaScript and TypeScript
- Deep React experience including state management patterns
- Demonstrated work on web performance, Core Web Vitals or bundle size
- Familiarity with accessibility standards such as WCAG 2.1

Nice to have
- GraphQL, Tailwind CSS, micro frontends
- Running A/B tests on the frontend
""",
    },
    "jd_data_platform": {
        "title": "Senior Data Engineer",
        "relevant_roles": ["data_engineer", "backend_python"],
        "text": """Senior Data Engineer
Northwind Analytics | Hyderabad, India

You will own the pipelines behind every executive dashboard and every ML feature table in
the company.

What you will do
- Build batch and streaming pipelines with Spark and Airflow
- Model the warehouse in dbt on Snowflake, with tests and clear ownership
- Bring change data capture from operational Postgres into the lakehouse
- Keep warehouse cost per query going down while volume goes up

Must have
- 5+ years in data engineering with strong Python and SQL
- Production experience with Spark and a workflow orchestrator such as Airflow
- Dimensional modelling and dbt
- Cloud warehouse experience, Snowflake, BigQuery or Redshift

Nice to have
- Kafka or Debezium based CDC
- Delta Lake or Iceberg table maintenance
- Cost attribution and FinOps for data
""",
    },
    "jd_sre_platform": {
        "title": "Site Reliability Engineer",
        "relevant_roles": ["devops"],
        "text": """Site Reliability Engineer
Nimbus Grid | Gurugram, India

Our platform team gives product engineers a paved road to production. You will help build
and run it.

What you will do
- Operate multi region Kubernetes clusters and the GitOps delivery around them
- Write Terraform modules that teams can use without asking us questions
- Own SLOs, alerting and the incident process
- Push cloud spend down without making anything slower

Must have
- 4+ years in SRE, DevOps or platform engineering
- Strong Kubernetes and Terraform experience on AWS
- CI/CD pipeline ownership, for example GitHub Actions, Jenkins or ArgoCD
- Scripting in Python or Bash

Nice to have
- Prometheus and Grafana at scale
- Service mesh experience with Istio or Linkerd
- Cost optimisation work with spot capacity
""",
    },
    "jd_mobile_android": {
        "title": "Senior Android Engineer",
        "relevant_roles": ["mobile"],
        "text": """Senior Android Engineer
Trailhead Mobility | Bengaluru, India

Our Android app is how riders and drivers actually use the product. It has to be fast on
cheap phones and flaky networks.

What you will do
- Build features in Kotlin and Jetpack Compose
- Drive down cold start time, crash rate and app size
- Own the release train, staged rollouts and regression suites
- Work with the backend team on API design for low bandwidth conditions

Must have
- 4+ years of native Android development with Kotlin
- Jetpack Compose in production
- Strong grasp of Android lifecycle, memory and performance profiling
- REST API integration and offline first patterns

Nice to have
- Kotlin Multiplatform
- Firebase, Room, Coroutines
- iOS or Flutter exposure
""",
    },
}


def main():
    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(RESUME_DIR.glob("*")) + list(JOB_DIR.glob("*")):
        old.unlink()

    labels = {}
    for idx, (role, years, degree_level) in enumerate(PLAN):
        rng = random.Random(1000 + idx)
        name, text = make_resume(idx, role, years, degree_level, rng)
        slug = name.lower().replace(" ", "_")
        fmt = ["pdf", "docx", "txt"][idx % 3]
        path = RESUME_DIR / "{}.{}".format(slug, fmt)
        {"pdf": write_pdf, "docx": write_docx, "txt": write_txt}[fmt](path, text)
        labels[path.name] = {"name": name, "role": role, "years": years,
                             "education": degree_level}

    jobs = {}
    for job_id, job in JOBS.items():
        (JOB_DIR / (job_id + ".txt")).write_text(job["text"], encoding="utf-8")
        jobs[job_id] = {
            "title": job["title"],
            "relevant_roles": job["relevant_roles"],
            "relevant_resumes": sorted(f for f, meta in labels.items()
                                       if meta["role"] in job["relevant_roles"]),
        }

    (ROOT / "data" / "labels.json").write_text(
        json.dumps({"resumes": labels, "jobs": jobs}, indent=2), encoding="utf-8")

    print("wrote {} resumes to {}".format(len(PLAN), RESUME_DIR))
    print("wrote {} job descriptions to {}".format(len(JOBS), JOB_DIR))
    print("ground truth labels in data/labels.json")


if __name__ == "__main__":
    main()
