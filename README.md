# RAG based profile matching

A retrieval system that takes a job description and ranks resumes against it. Section aware
chunking, local embeddings in ChromaDB, hybrid retrieval (dense vectors plus BM25 over a
canonical skill vocabulary), must-have filtering on extracted metadata, and a 0 to 100 score
with the reasoning printed next to it.

Everything runs locally. No API keys, no network calls after the embedding model is cached.

## Setup

```bash
pip install -r requirements.txt

python build_dataset.py        # writes 33 resumes and 6 job descriptions into data/
python resume_rag.py build     # parse, chunk, embed, store in ChromaDB
```

First run downloads `BAAI/bge-small-en-v1.5` (about 130 MB) from Hugging Face.

## Using it

```bash
# rank the top 10 resumes for a job
python job_matcher.py --jd data/jobs/jd_ml_platform.txt --top-k 10

# see who got filtered out and why
python job_matcher.py --jd data/jobs/jd_ml_platform.txt --show-filtered

# override the must-have requirements parsed from the JD
python job_matcher.py --jd data/jobs/jd_backend_payments.txt \
    --min-years 6 --require "Java,Spring Boot,Kafka" --min-education masters

# write the JSON payload out
python job_matcher.py --jd data/jobs/jd_sre_platform.txt --out outputs/sre.json --quiet

# ad hoc job description, no file needed
python job_matcher.py --jd-text "Senior Python engineer, 5+ years, FastAPI and Postgres"
```

Inspecting the index:

```bash
python resume_rag.py stats               # corpus summary
python resume_rag.py show aarav          # one parsed resume with its chunks and metadata
python resume_rag.py search "Kubernetes and Terraform on AWS"   # raw vector search
python evaluate.py                       # metrics for all three retrieval modes
```

## Files

| file | what it does |
|---|---|
| `resume_rag.py` | loaders (PDF, DOCX, TXT), section aware chunker, metadata extraction, ChromaDB index |
| `job_matcher.py` | JD parsing, hybrid retrieval, must-have filters, scoring, reasoning, JSON output |
| `evaluate.py` | precision, recall, MRR, nDCG and latency against the labels in `data/labels.json` |
| `build_dataset.py` | generates the resume and job description corpus |
| `experiments.ipynb` | the analysis: chunking, ablations, weight sensitivity, error analysis |
| `data/` | 33 resumes (11 PDF, 11 DOCX, 11 TXT), 6 job descriptions, relevance labels |
| `outputs/` | one JSON payload per job description, plus `metrics.json` |
| `store/` | ChromaDB files and `corpus.json`, both rebuildable, not in git |

## How it works

**Chunking.** A resume is a set of labelled blocks, not free prose, so the pipeline splits on
section headers first (`SUMMARY`, `SKILLS`, `EXPERIENCE`, `PROJECTS`, `EDUCATION`,
`CERTIFICATIONS`, with about 25 header spellings mapped to those). Each section is then packed
into chunks of at most 900 characters, breaking on entry boundaries so a job title stays with
its bullets. The section name is prepended to the chunk text before embedding, so a retrieved
chunk carries its own context. 33 resumes become 194 chunks.

**Metadata.** Name, title, email, phone, location, skills, years of experience and education
level are extracted per resume and stored on every chunk so ChromaDB can filter on them. Years
come from an explicit claim in the summary when there is one, otherwise from the span of the
dated experience entries. Skills are matched against a vocabulary of 75 canonical skills
with alias lists, so `k8s`, `EKS` and `Helm` all land on Kubernetes.

**Retrieval.** Two queries per job, the full posting and the must-have block alone, max pooled
per chunk. Chunk scores roll up per candidate as `0.6 * best + 0.4 * mean of top 3`, with a
section weight so an experience hit counts more than an education hit.

**Keyword side.** BM25, but over the canonical skill space rather than raw words, so
multi word skills behave as single terms and aliases collapse. Query terms are the critical
skills parsed out of the JD's must-have block.

**Score.** `0.45 * semantic + 0.20 * keyword + 0.25 * skill coverage + 0.10 * experience fit`,
scaled to 0 to 100. Every component is in the output so a score can be taken apart.

**Filters.** Years floor, required skills and minimum education, all parsed from the JD and
overridable from the CLI. Filtered candidates are kept with the reason attached rather than
silently dropped.

## Output format

```bash
python job_matcher.py --jd data/jobs/jd_ml_platform.txt --top-k 10 --out outputs/ml.json
```

```json
{
  "job_description": "Senior Machine Learning Engineer ...",
  "job_title": "Senior Machine Learning Engineer",
  "retrieval": {
    "mode": "hybrid",
    "critical_skills": ["Python", "SQL", "Machine Learning", "PyTorch", "..."],
    "min_years": 5,
    "candidates_considered": 33,
    "candidates_filtered_out": 13,
    "latency_ms": 191.1
  },
  "top_matches": [
    {
      "candidate_name": "Aarav Sharma",
      "resume_path": "data/resumes/aarav_sharma.pdf",
      "match_score": 96.8,
      "matched_skills": ["Python", "SQL", "Machine Learning", "PyTorch", "TensorFlow"],
      "relevant_excerpts": ["[EXPERIENCE] Senior ML Engineer, Cygnus Retail | Aug 2023 ..."],
      "reasoning": "Strongest overlap in experience and skills. Covers 9 of 9 critical skills ...",
      "missing_skills": [],
      "years_experience": 8.0,
      "education_level": "masters",
      "score_components": {
        "semantic": 0.941, "keyword": 1.0, "skill_coverage": 1.0, "experience_fit": 0.94
      },
      "matched_sections": [{"section": "experience", "cosine": 0.792}]
    }
  ]
}
```

## Results

33 resumes, 6 job descriptions, macro averaged, filters off so every job ranks over the same
pool. Full numbers in `outputs/metrics.json`, workings in the notebook.

| mode | P@5 | P@R | P@10 | R@10 | MRR | nDCG@10 | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| hybrid | 0.733 | 0.847 | 0.450 | 0.868 | 1.000 | 0.904 | 31 ms | 44 ms |
| semantic only | 0.700 | 0.829 | 0.433 | 0.849 | 1.000 | 0.887 | 25 ms | 30 ms |
| keyword only | 0.700 | 0.826 | 0.450 | 0.868 | 1.000 | 0.899 | 26 ms | 31 ms |

Latency varies about 30% run to run on this machine, so treat the p50 column as an order of
magnitude rather than a benchmark.

P@5 is capped by the size of the relevant pool (the Android job has only 2 relevant resumes,
so its P@5 ceiling is 0.4), which is why P@R and nDCG are the more useful headline numbers.
MRR is 1.0, so the top ranked candidate is relevant for all 6 jobs.

Latency, CPU, model already loaded:

| stage | time |
|---|---|
| embedding model load, once per process | about 15 s |
| parse 33 resumes across 3 formats | 0.6 s |
| embed 194 chunks | 0.2 s |
| write to ChromaDB | 0.2 s |
| first query in a fresh process, includes collection warm up | about 190 ms |
| one job description matched against 33 resumes, steady state | 22 to 31 ms p50 across runs |

## What the analysis found

- Hybrid beats both single mode baselines, but only by single digits. Keyword only is much
  closer than expected, because the corpus is synthetic (consistent skill spelling) and
  because the keyword side is BM25 over a canonical skill space, which is a stronger baseline
  than raw token matching. The clearest win for hybrid is the ML job, where data scientists
  read as plausible ML engineers in prose but have no PyTorch or MLflow anywhere.
- Section aware versus fixed window chunking is a wash on these metrics. Section aware stays
  in because the excerpt it returns is a whole entry rather than a passage starting mid
  sentence, and that excerpt is the justification the user reads.
- One sentence prose queries are the real weak spot. Ask for "someone who can make our site
  load faster on cheap phones and work with a screen reader" and the two senior frontend
  engineers who literally list Largest Contentful Paint and WCAG 2.1 AA do not reach the top
  five in any mode. Every candidate's best chunk sits between 0.57 and 0.61 cosine, so the
  ordering inside that band is close to noise. A cross encoder reranker or query expansion is
  the fix, not weight tuning.
- Score weights barely change the ranking. A plain 0.60 / 0.40 semantic keyword split scores
  marginally better on nDCG than the shipped four part mix. The extra components are kept for
  a score a recruiter can act on, which is about one nDCG point traded for interpretability.

## Limitations

- The resumes are synthetic. Clean uppercase section headers, one name on the first line,
  single column PDFs. The section splitter and the metadata heuristics are what would break
  first on real files, and the 100% metadata accuracy in the notebook says nothing about that.
- Relevance labels are role family level, which is coarse enough to be the binding constraint
  on some of the ablations. `jd_data_platform` is labelled as hiring Python backend engineers
  as well as data engineers, and the retriever ranking every data engineer first is arguably
  more correct than the label.
- Nothing here audits score distribution by name origin, school or location, all of which are
  in the embedded text. That check belongs before any real hiring use.
