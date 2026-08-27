"""Retrieval quality and latency evaluation against the labels in data/labels.json.

    python evaluate.py            # all modes, writes outputs/metrics.json
    python evaluate.py --mode hybrid --k 10
"""

import argparse
import json
import statistics
import time
from math import log2
from pathlib import Path

from job_matcher import JobMatcher
from resume_rag import ROOT, load_corpus

LABELS_PATH = ROOT / "data" / "labels.json"
JOB_DIR = ROOT / "data" / "jobs"
OUT_DIR = ROOT / "outputs"


def load_labels():
    if not LABELS_PATH.exists():
        raise SystemExit("data/labels.json missing. run build_dataset.py")
    return json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def precision_at_k(ranked, relevant, k):
    top = ranked[:k]
    return sum(1 for r in top if r in relevant) / max(1, len(top))


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return sum(1 for r in ranked[:k] if r in relevant) / len(relevant)


def reciprocal_rank(ranked, relevant):
    for i, r in enumerate(ranked, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def precision_at_r(ranked, relevant):
    """Precision at the size of the relevant pool, so a job with only 2 good candidates
    is not punished for the other 3 slots in P@5."""
    r = min(len(relevant), len(ranked))
    if not r:
        return 0.0
    return sum(1 for x in ranked[:r] if x in relevant) / r


def ndcg_at_k(ranked, relevant, k):
    dcg = sum(1.0 / log2(i + 1) for i, r in enumerate(ranked[:k], 1) if r in relevant)
    ideal = sum(1.0 / log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_job(matcher, jd_text, relevant, k, mode, apply_filters):
    t0 = time.perf_counter()
    # Filters are turned off for the ranking metrics so that every job is scored over the
    # same 33 candidates, otherwise recall is measured against a shifting denominator.
    payload = matcher.match(jd_text, top_k=k, mode=mode,
                            min_years=None if apply_filters else 0)
    latency = (time.perf_counter() - t0) * 1000
    ranked = [m["_resume_id"] for m in payload["top_matches"]]
    return {
        "ranked": ranked,
        "latency_ms": round(latency, 1),
        "precision_at_5": round(precision_at_k(ranked, relevant, 5), 3),
        "precision_at_r": round(precision_at_r(ranked, relevant), 3),
        "precision_at_k": round(precision_at_k(ranked, relevant, k), 3),
        "recall_at_k": round(recall_at_k(ranked, relevant, k), 3),
        "mrr": round(reciprocal_rank(ranked, relevant), 3),
        "ndcg_at_k": round(ndcg_at_k(ranked, relevant, k), 3),
        "top_score": payload["top_matches"][0]["match_score"] if payload["top_matches"] else 0,
    }


def run(modes=("hybrid", "semantic", "keyword"), k=10, apply_filters=False, repeats=3):
    labels = load_labels()
    matcher = JobMatcher()
    corpus = load_corpus()

    results = {"k": k, "filters_applied": apply_filters,
               "embedding_model": corpus["model"],
               "index": {"resumes": len(corpus["resumes"]), "chunks": len(corpus["chunks"]),
                         "build_timings_seconds": corpus["timings"]},
               "per_mode": {}}

    for mode in modes:
        per_job = {}
        latencies = []
        for job_id, job in labels["jobs"].items():
            jd_text = (JOB_DIR / (job_id + ".txt")).read_text(encoding="utf-8")
            relevant = set(job["relevant_resumes"])
            scored = evaluate_job(matcher, jd_text, relevant, k, mode, apply_filters)
            for _ in range(repeats - 1):
                t0 = time.perf_counter()
                matcher.match(jd_text, top_k=k, mode=mode,
                              min_years=None if apply_filters else 0)
                latencies.append((time.perf_counter() - t0) * 1000)
            latencies.append(scored["latency_ms"])
            scored["title"] = job["title"]
            scored["relevant_pool"] = len(relevant)
            per_job[job_id] = scored

        def mean(field):
            return round(statistics.mean(j[field] for j in per_job.values()), 3)

        latencies.sort()
        results["per_mode"][mode] = {
            "per_job": per_job,
            "macro": {
                "precision_at_5": mean("precision_at_5"),
                "precision_at_r": mean("precision_at_r"),
                "precision_at_k": mean("precision_at_k"),
                "recall_at_k": mean("recall_at_k"),
                "mrr": mean("mrr"),
                "ndcg_at_k": mean("ndcg_at_k"),
            },
            "latency_ms": {
                "mean": round(statistics.mean(latencies), 1),
                "p50": round(statistics.median(latencies), 1),
                "p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
                "samples": len(latencies),
            },
        }
    return results


def markdown_table(results):
    rows = ["| mode | P@5 | P@R | P@{k} | R@{k} | MRR | nDCG@{k} | p50 ms | p95 ms |".format(k=results["k"]),
            "|---|---|---|---|---|---|---|---|---|"]
    for mode, data in results["per_mode"].items():
        m, lat = data["macro"], data["latency_ms"]
        rows.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {} | {} |".format(
            mode, m["precision_at_5"], m["precision_at_r"], m["precision_at_k"],
            m["recall_at_k"], m["mrr"], m["ndcg_at_k"], lat["p50"], lat["p95"]))
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description="evaluate retrieval quality and latency")
    parser.add_argument("--mode", default=None, choices=["hybrid", "semantic", "keyword"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--apply-filters", action="store_true",
                        help="keep the must-have filters on while scoring")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default=str(OUT_DIR / "metrics.json"))
    args = parser.parse_args()

    modes = (args.mode,) if args.mode else ("hybrid", "semantic", "keyword")
    results = run(modes=modes, k=args.k, apply_filters=args.apply_filters, repeats=args.repeats)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("{} resumes, {} chunks, model {}".format(
        results["index"]["resumes"], results["index"]["chunks"], results["embedding_model"]))
    print("index build {:.2f}s total\n".format(
        results["index"]["build_timings_seconds"]["total_seconds"]))
    print(markdown_table(results))
    print("\nper job, hybrid mode:")
    for job_id, job in results["per_mode"].get("hybrid", {}).get("per_job", {}).items():
        print("  {:<24} P@5 {:.2f}  P@R {:.2f}  R@{} {:.2f}  MRR {:.2f}  ({} relevant)".format(
            job_id, job["precision_at_5"], job["precision_at_r"], results["k"],
            job["recall_at_k"], job["mrr"], job["relevant_pool"]))
    print("\nwrote {}".format(out))


if __name__ == "__main__":
    main()
