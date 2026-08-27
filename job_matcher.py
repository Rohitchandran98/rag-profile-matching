"""Job to resume matching: hybrid retrieval, must-have filtering, scoring and reasoning.

    python job_matcher.py --jd data/jobs/jd_ml_platform.txt --top-k 10
    python job_matcher.py --jd data/jobs/jd_ml_platform.txt --min-years 5 --require Python,Spark
"""

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from resume_rag import ROOT, SKILL_VOCAB, get_collection, get_embedder, load_corpus

# Score weights. Semantic carries the most because it is the only part that reads prose,
# but a resume that misses the critical skills should not win on vibes alone.
W_SEMANTIC = 0.45
W_KEYWORD = 0.20
W_COVERAGE = 0.25
W_EXPERIENCE = 0.10

# Cosine floor and ceiling used to rescale similarity into 0..1. Anything under the floor
# is noise for this model on this corpus, anything over the ceiling is a near duplicate.
COS_FLOOR = 0.30
COS_CEIL = 0.80

SECTION_WEIGHTS = {
    "experience": 1.0,
    "skills": 0.95,
    "projects": 0.9,
    "summary": 0.85,
    "certifications": 0.7,
    "education": 0.6,
}

EDU_RANK = {"unknown": 0, "bachelors": 1, "masters": 2, "phd": 3}


class SkillBM25:
    """BM25 over a skill vocabulary rather than raw words.

    Documents are represented by how often each canonical skill appears, so multi word
    skills such as "Spring Boot" behave as single terms and aliases collapse together.
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids = list(docs.keys())
        self.tf = {doc_id: self._skill_counts(text) for doc_id, text in docs.items()}
        self.lengths = {doc_id: sum(counts.values()) or 1 for doc_id, counts in self.tf.items()}
        self.avgdl = sum(self.lengths.values()) / max(1, len(self.lengths))
        self.df = Counter()
        for counts in self.tf.values():
            for term in counts:
                self.df[term] += 1
        self.n = len(self.doc_ids)

    @staticmethod
    def _skill_counts(text):
        lowered = text.lower()
        counts = Counter()
        for canonical, aliases in SKILL_VOCAB.items():
            hits = 0
            for alias in aliases:
                pattern = r"(?<![a-z0-9+#.]){}(?![a-z0-9+#])".format(re.escape(alias))
                hits += len(re.findall(pattern, lowered))
            if hits:
                counts[canonical] = hits
        return counts

    def idf(self, term):
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def score(self, doc_id, terms):
        counts = self.tf.get(doc_id, {})
        length = self.lengths.get(doc_id, 1)
        total = 0.0
        for term in terms:
            tf = counts.get(term, 0)
            if not tf:
                continue
            denom = tf + self.k1 * (1 - self.b + self.b * length / self.avgdl)
            total += self.idf(term) * tf * (self.k1 + 1) / denom
        return total


def find_skills(text):
    lowered = text.lower()
    found = []
    for canonical, aliases in SKILL_VOCAB.items():
        for alias in aliases:
            if re.search(r"(?<![a-z0-9+#.]){}(?![a-z0-9+#])".format(re.escape(alias)), lowered):
                found.append(canonical)
                break
    return found


def split_jd(text):
    """Pulls out the requirements block so it can be embedded and mined separately."""
    lines = text.split("\n")
    blocks = {"intro": [], "responsibilities": [], "must": [], "nice": []}
    current = "intro"
    for line in lines:
        head = line.strip().lower().rstrip(":")
        if head in ("must have", "must haves", "requirements", "what we need",
                    "what you need", "required", "qualifications"):
            current = "must"
            continue
        if head in ("nice to have", "nice to haves", "bonus", "preferred", "good to have"):
            current = "nice"
            continue
        if head in ("what you will do", "responsibilities", "the role", "about the role",
                    "what you'll do", "your work"):
            current = "responsibilities"
            continue
        blocks[current].append(line)
    return {k: "\n".join(v).strip() for k, v in blocks.items()}


def parse_requirements(text):
    """Extracts critical skills, nice to have skills and a minimum years figure from a JD."""
    blocks = split_jd(text)
    must_text = blocks["must"] or text
    critical = find_skills(must_text)
    nice = [s for s in find_skills(blocks["nice"]) if s not in critical]
    context = find_skills(blocks["intro"] + "\n" + blocks["responsibilities"])
    mentioned = list(dict.fromkeys(critical + context + nice))

    min_years = 0
    match = re.search(r"(\d{1,2})\s*\+\s*years", must_text, re.I) or \
        re.search(r"(\d{1,2})\s*\+\s*years", text, re.I)
    if match:
        min_years = int(match.group(1))

    min_education = 0
    if re.search(r"\bph\.?\s?d\b", must_text, re.I):
        min_education = EDU_RANK["phd"]
    elif re.search(r"\bmaster", must_text, re.I):
        min_education = EDU_RANK["masters"]
    elif re.search(r"\bbachelor|\bb\.?tech\b", must_text, re.I):
        min_education = EDU_RANK["bachelors"]

    return {
        "critical_skills": critical,
        "nice_to_have": nice,
        "all_skills": mentioned,
        "min_years": min_years,
        "min_education": min_education,
        "blocks": blocks,
        "title": next((ln.strip() for ln in text.split("\n") if ln.strip()), "Untitled role"),
    }


def clip01(x):
    return max(0.0, min(1.0, x))


def rescale_cosine(cos):
    return clip01((cos - COS_FLOOR) / (COS_CEIL - COS_FLOOR))


class JobMatcher:
    def __init__(self):
        self.corpus = load_corpus()
        self.collection = get_collection()
        self.embedder = get_embedder()
        self.resumes = {r["resume_id"]: r for r in self.corpus["resumes"]}
        self.bm25 = SkillBM25({r["resume_id"]: r["raw_text"] for r in self.corpus["resumes"]})
        self.n_chunks = len(self.corpus["chunks"])

    def _semantic(self, jd_text, requirements, pool):
        """Two queries, the whole posting and just the requirements, max pooled per chunk."""
        queries = [jd_text]
        if requirements["blocks"]["must"]:
            queries.append(requirements["blocks"]["must"])
        vectors = self.embedder.queries(queries)
        n_results = min(self.n_chunks, max(pool * 6, 60))

        best = {}
        for vector in vectors:
            result = self.collection.query(query_embeddings=[vector], n_results=n_results)
            for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0],
                                       result["distances"][0]):
                cos = 1.0 - dist
                key = (meta["resume_id"], meta["section"], meta["part"])
                if key not in best or cos > best[key][0]:
                    best[key] = (cos, doc, meta)

        per_resume = {}
        for (resume_id, section, _), (cos, doc, meta) in best.items():
            weighted = cos * SECTION_WEIGHTS.get(section, 0.8)
            entry = per_resume.setdefault(resume_id, {"hits": [], "meta": meta})
            entry["hits"].append({"section": section, "cosine": cos,
                                  "weighted": weighted, "text": doc})
        for entry in per_resume.values():
            entry["hits"].sort(key=lambda h: -h["weighted"])
            top = [h["weighted"] for h in entry["hits"][:3]]
            # Best chunk dominates, the next two stop a single lucky line from carrying a resume.
            entry["semantic"] = 0.6 * top[0] + 0.4 * (sum(top) / len(top))
        return per_resume

    def _reasoning(self, resume, hits, matched, missing, critical, min_years, components):
        sections = list(dict.fromkeys(h["section"] for h in hits[:3]))
        bits = []
        if sections:
            bits.append("Strongest overlap in {}".format(
                " and ".join(sections[:2]) if len(sections) > 1 else sections[0]))
        if matched:
            bits.append("covers {} of {} critical skills ({})".format(
                len(matched), len(critical) or len(matched), ", ".join(matched[:5])))
        years = resume["years_experience"]
        if min_years:
            if years >= min_years:
                bits.append("{:.0f} years of experience against the {}+ asked for".format(
                    years, min_years))
            else:
                bits.append("{:.0f} years, short of the {}+ asked for".format(years, min_years))
        else:
            bits.append("{:.0f} years of experience".format(years))
        if resume["education_level"] != "unknown":
            bits.append("{} level education".format(resume["education_level"]))
        if missing:
            bits.append("no evidence of {}".format(", ".join(missing[:3])))
        text = ". ".join(b[0].upper() + b[1:] for b in bits) + "."
        return text + " Semantic fit {:.2f}, keyword fit {:.2f}.".format(
            components["semantic"], components["keyword"])

    def match(self, jd_text, top_k=10, mode="hybrid", min_years=None, require=None,
              min_education=None, keep_rejected=False):
        t0 = time.perf_counter()
        requirements = parse_requirements(jd_text)
        critical = list(require) if require else requirements["critical_skills"]
        floor_years = requirements["min_years"] if min_years is None else min_years
        floor_edu = requirements["min_education"] if min_education is None else EDU_RANK.get(
            str(min_education).lower(), 0)

        semantic = self._semantic(jd_text, requirements, top_k)
        bm25_terms = critical or requirements["all_skills"]
        raw_bm25 = {rid: self.bm25.score(rid, bm25_terms) for rid in self.resumes}
        max_bm25 = max(raw_bm25.values()) or 1.0

        scored, rejected = [], []
        for resume_id, resume in self.resumes.items():
            entry = semantic.get(resume_id)
            hits = entry["hits"] if entry else []
            sem_raw = entry["semantic"] if entry else 0.0
            sem = rescale_cosine(sem_raw)
            kw = raw_bm25[resume_id] / max_bm25

            skills = set(resume["skills"])
            matched = [s for s in critical if s in skills]
            missing = [s for s in critical if s not in skills]
            coverage = len(matched) / len(critical) if critical else 1.0

            years = resume["years_experience"]
            if floor_years:
                exp_fit = clip01(years / floor_years) if years < floor_years else \
                    clip01(1.0 - 0.02 * (years - floor_years))
            else:
                exp_fit = clip01(years / 8.0)

            if mode == "semantic":
                score = 100 * sem
            elif mode == "keyword":
                score = 100 * kw
            else:
                score = 100 * (W_SEMANTIC * sem + W_KEYWORD * kw +
                               W_COVERAGE * coverage + W_EXPERIENCE * exp_fit)

            reasons_to_drop = []
            if floor_years and years < floor_years:
                reasons_to_drop.append("{:.0f} years experience, needs {}+".format(years, floor_years))
            if floor_edu and EDU_RANK.get(resume["education_level"], 0) < floor_edu:
                reasons_to_drop.append("education below required level")
            if require and missing:
                reasons_to_drop.append("missing required skills: " + ", ".join(missing))

            record = {
                "candidate_name": resume["name"],
                "resume_path": resume["path"],
                "match_score": round(score, 1),
                "matched_skills": matched or [s for s in requirements["all_skills"] if s in skills][:8],
                "relevant_excerpts": [h["text"].strip() for h in hits[:3]],
                "reasoning": "",
                "missing_skills": missing,
                "years_experience": years,
                "education_level": resume["education_level"],
                "current_title": resume.get("title", ""),
                "score_components": {
                    "semantic": round(sem, 3),
                    "keyword": round(kw, 3),
                    "skill_coverage": round(coverage, 3),
                    "experience_fit": round(exp_fit, 3),
                },
                "matched_sections": [
                    {"section": h["section"], "cosine": round(h["cosine"], 3)} for h in hits[:4]
                ],
                "_resume_id": resume_id,
            }
            record["reasoning"] = self._reasoning(
                resume, hits, record["matched_skills"], missing, critical, floor_years,
                record["score_components"])

            if reasons_to_drop:
                record["filtered_out_because"] = reasons_to_drop
                rejected.append(record)
            else:
                scored.append(record)

        scored.sort(key=lambda r: -r["match_score"])
        rejected.sort(key=lambda r: -r["match_score"])
        took_ms = round((time.perf_counter() - t0) * 1000, 1)

        payload = {
            "job_description": jd_text.strip(),
            "job_title": requirements["title"],
            "retrieval": {
                "mode": mode,
                "top_k": top_k,
                "embedding_model": self.corpus["model"],
                "critical_skills": critical,
                "min_years": floor_years,
                "candidates_considered": len(self.resumes),
                "candidates_filtered_out": len(rejected),
                "latency_ms": took_ms,
            },
            "top_matches": scored[:top_k],
        }
        if keep_rejected:
            payload["filtered_out"] = rejected[:10]
        return payload


def print_report(payload):
    meta = payload["retrieval"]
    print("\n{}".format(payload["job_title"]))
    print("mode {} | {} candidates | {} filtered out | {} ms".format(
        meta["mode"], meta["candidates_considered"], meta["candidates_filtered_out"],
        meta["latency_ms"]))
    if meta["critical_skills"]:
        print("critical skills: {}".format(", ".join(meta["critical_skills"])))
    print("-" * 78)
    for i, m in enumerate(payload["top_matches"], 1):
        print("{:>2}. {:<22} {:>5}  {:<28} {:.0f} yrs".format(
            i, m["candidate_name"], m["match_score"], m["current_title"][:28],
            m["years_experience"]))
        print("    {}".format(m["reasoning"]))
        if m["relevant_excerpts"]:
            excerpt = " ".join(m["relevant_excerpts"][0].split())
            print("    > {}".format(excerpt[:150]))
        print()
    for m in payload.get("filtered_out", [])[:5]:
        print("filtered: {:<22} {}".format(m["candidate_name"], "; ".join(m["filtered_out_because"])))


def main():
    parser = argparse.ArgumentParser(description="match resumes to a job description")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--jd", help="path to a job description file")
    source.add_argument("--jd-text", help="job description as a string")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    parser.add_argument("--min-years", type=int, default=None,
                        help="override the years floor parsed from the JD")
    parser.add_argument("--require", default=None,
                        help="comma separated skills a candidate must have")
    parser.add_argument("--min-education", default=None,
                        choices=["bachelors", "masters", "phd"])
    parser.add_argument("--show-filtered", action="store_true")
    parser.add_argument("--out", help="write the full JSON payload here")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    jd_text = Path(args.jd).read_text(encoding="utf-8") if args.jd else args.jd_text
    require = [s.strip() for s in args.require.split(",")] if args.require else None

    matcher = JobMatcher()
    payload = matcher.match(jd_text, top_k=args.top_k, mode=args.mode,
                            min_years=args.min_years, require=require,
                            min_education=args.min_education,
                            keep_rejected=args.show_filtered)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("wrote {}".format(out))
    if not args.quiet:
        print_report(payload)


if __name__ == "__main__":
    main()
