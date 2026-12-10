"""Lightweight Semantic Router for Stage-0 clinical study-type filtering and cached indication plan routing.

Supports real dense embeddings via Ollama (`/api/embed`), Google Gemini (`batchEmbedContents`), or
OpenAI (`/v1/embeddings`), with a zero-dependency character+word n-gram cosine fallback when no
embedding model is configured or reachable.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter

import httpx
from pydantic import BaseModel

from app.config import Settings
from app.schemas import ExtractionPlan

logger = logging.getLogger("clinical_extract_api")

_PREFERRED_OLLAMA_EMBED_PREFIXES = (
    "nomic-embed-text",
    "mxbai-embed-large",
    "bge-m3",
    "bge-large",
    "snowflake-arctic-embed",
    "qwen3-embedding",
    "all-minilm",
)

# Curated multi-exemplar prototypes for Stage-0 clinical literature routing
STUDY_TYPE_ROUTES: dict[str, list[str]] = {
    "interventional_trial_readout": [
        "Randomized phase III double-blind placebo-controlled clinical trial evaluating progression-free survival overall survival hazard ratio and adverse events in patients with metastatic cancer",
        "Multicenter open-label phase II interventional study of targeted therapy plus chemotherapy reporting objective response rate median PFS median OS and grade 3-4 treatment-emergent adverse events",
        "Final overall survival analysis and updated efficacy and safety results from a pivotal phase 3 randomized clinical trial in previously untreated patients",
    ],
    "preclinical_or_animal": [
        "Evaluation of nanoencapsulated drug combined with paclitaxel in a mouse xenograft model measuring tumor volume inhibition in vivo",
        "Preclinical antitumor activity in murine models nude mice and cancer cell lines demonstrating apoptosis and cytotoxicity in vitro",
        "Nanoparticle formulation pharmacokinetics and biodistribution in tumor-bearing mice xenografts",
    ],
    "review_or_meta_analysis": [
        "Systematic review and network meta-analysis of published and ongoing randomized controlled trials following PRISMA guidelines",
        "Comprehensive narrative review of current therapeutic landscape clinical practice guidelines and emerging treatment strategies",
        "Umbrella review editorial commentary and pooled meta-analytic comparison of efficacy outcomes across published studies",
    ],
    "health_economics_or_cea": [
        "Cost-effectiveness analysis using a partitioned survival Markov model evaluating incremental cost-effectiveness ratio ICER and QALYs from a payer perspective",
        "Economic evaluation budget impact analysis and willingness-to-pay threshold modeling of novel targeted cancer therapy",
        "Healthcare resource utilization economic burden and cost-utility modeling in advanced cancer",
    ],
    "behavioral_or_non_drug": [
        "Physical activity aerobic exercise and resistance training intervention for improving fatigue and quality of life in women with cancer",
        "Mindfulness yoga psychosocial counseling and dietary lifestyle behavioral intervention trial in cancer survivors",
        "Nurse-led supportive care symptom management and walking program without systemic anticancer drug therapy",
    ],
    "protocol_only": [
        "Study protocol for a randomized controlled trial describing rationale design eligibility criteria and planned statistical endpoints before results",
        "Trial in progress protocol paper outlining ongoing phase III study methodology without efficacy or safety outcomes",
    ],
    "translational_or_correlative": [
        "Spatial molecular transcriptomics and single-cell RNA sequencing reveal tumor microenvironment features associated with response on paired tumor biopsies",
        "Exploratory genomic profiling circulating tumor DNA ctDNA dynamics and immunohistochemistry biomarker correlative sub-study on tissue samples",
        "Multi-omics immune repertoire and proteomic signatures predicting treatment resistance in a small biopsy cohort",
    ],
}

_OLLAMA_EMBED_CACHE: dict[str, str | None] = {}
_ROUTE_CENTROID_CACHE: dict[tuple[str, str], dict[str, list[float]]] = {}
_WORD_RE = re.compile(r"[a-z0-9]+(?:[+-][a-z0-9]+)*[+-]?")


class SemanticRouteDecision(BaseModel):
    route: str
    score: float
    trial_score: float
    margin: float
    should_reject: bool
    backend: str


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return vec
    return [x / norm for x in vec]


def _cosine_dense(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def _ngram_features(text: str) -> Counter[str]:
    """Extract word unigrams/bigrams + character 4-grams for zero-dependency morphological similarity."""
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    words = [w for w in _WORD_RE.findall(cleaned) if len(w) >= 2]
    feats: Counter[str] = Counter()
    for w in words:
        feats[f"w:{w}"] += 1
        if len(w) >= 5:
            for i in range(len(w) - 3):
                feats[f"c:{w[i : i + 4]}"] += 1
    for i in range(len(words) - 1):
        feats[f"b:{words[i]}_{words[i + 1]}"] += 1
    return feats


def _cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def _build_sparse_tfidf(texts: list[str]) -> list[dict[str, float]]:
    feat_counts = [_ngram_features(t) for t in texts]
    n_docs = len(feat_counts)
    df: Counter[str] = Counter()
    for fc in feat_counts:
        for term in fc:
            df[term] += 1
    vecs: list[dict[str, float]] = []
    for fc in feat_counts:
        vec: dict[str, float] = {}
        for term, cnt in fc.items():
            idf = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
            vec[term] = (1.0 + math.log(cnt)) * idf
        vecs.append(vec)
    return vecs


async def _detect_ollama_embed_model(ollama_url: str) -> str | None:
    if ollama_url in _OLLAMA_EMBED_CACHE:
        return _OLLAMA_EMBED_CACHE[ollama_url]
    found: str | None = None
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{ollama_url}/api/tags")
            if resp.status_code == 200:
                names = [str(m.get("name") or "") for m in (resp.json().get("models") or [])]
                for prefix in _PREFERRED_OLLAMA_EMBED_PREFIXES:
                    match = next((n for n in names if n.lower().startswith(prefix)), None)
                    if match:
                        found = match
                        break
    except httpx.HTTPError:
        found = None
    _OLLAMA_EMBED_CACHE[ollama_url] = found
    return found


async def embed_texts_dense(texts: list[str], settings: Settings) -> tuple[list[list[float]] | None, str]:
    """Attempt dense embeddings via Gemini, OpenAI, or Ollama; returns (None, 'lexical_ngram_fallback') if unavailable."""
    if not texts:
        return [], "none"

    pref = (settings.embedding_model or "auto").strip()
    if pref.lower() == "lexical":
        return None, "lexical_ngram_fallback"

    # 1. Gemini Embeddings
    use_gemini = pref.lower().startswith("gemini/") or (
        pref.lower() == "auto" and settings.llm_provider == "gemini" and bool(settings.gemini_api_key)
    )
    if use_gemini and settings.gemini_api_key:
        model = pref.split("/", 1)[1] if "/" in pref else "text-embedding-004"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
        requests_payload = [
            {"model": f"models/{model}", "content": {"parts": [{"text": t[:2000]}]}}
            for t in texts
        ]
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    url,
                    headers={"x-goog-api-key": settings.gemini_api_key.strip()},
                    json={"requests": requests_payload},
                )
                resp.raise_for_status()
                embs = [e["values"] for e in (resp.json().get("embeddings") or [])]
                if len(embs) == len(texts):
                    return [_l2_normalize(v) for v in embs], f"gemini:{model}"
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            logger.debug("Gemini embedding unavailable (%s), falling back", exc)

    # 2. OpenAI Embeddings
    use_openai = pref.lower().startswith("openai/") or (
        pref.lower() == "auto" and settings.llm_provider == "openai" and bool(settings.openai_api_key)
    )
    if use_openai and settings.openai_api_key:
        model = pref.split("/", 1)[1] if "/" in pref else "text-embedding-3-small"
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {settings.openai_api_key.strip()}"},
                    json={"model": model, "input": [t[:2000] for t in texts]},
                )
                resp.raise_for_status()
                items = sorted(resp.json().get("data") or [], key=lambda x: x["index"])
                embs = [item["embedding"] for item in items]
                if len(embs) == len(texts):
                    return [_l2_normalize(v) for v in embs], f"openai:{model}"
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            logger.debug("OpenAI embedding unavailable (%s), falling back", exc)

    # 3. Local Ollama Embeddings (only if user configured an embed model or one is installed)
    ollama_url = settings.llm_base_url.removesuffix("/v1").rstrip("/")
    ollama_model = (
        pref.split("/", 1)[1]
        if pref.lower().startswith("ollama/")
        else (None if pref.lower() == "auto" else pref)
    )
    if ollama_model is None and pref.lower() == "auto":
        ollama_model = await _detect_ollama_embed_model(ollama_url)

    if ollama_model:
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{ollama_url}/api/embed",
                    json={"model": ollama_model, "input": [t[:2000] for t in texts]},
                )
                resp.raise_for_status()
                embs = resp.json().get("embeddings") or []
                if len(embs) == len(texts):
                    return [_l2_normalize(v) for v in embs], f"ollama:{ollama_model}"
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            logger.debug("Ollama embedding unavailable (%s), falling back", exc)

    return None, "lexical_ngram_fallback"


async def route_study_types(
    texts: list[str],
    settings: Settings,
) -> tuple[list[SemanticRouteDecision], str]:
    """Classify each candidate text against clinical study-type exemplar routes in one fast batch."""
    if not texts:
        return [], "none"

    route_names = list(STUDY_TYPE_ROUTES.keys())
    flat_exemplars: list[str] = []
    route_slices: dict[str, tuple[int, int]] = {}
    for rname in route_names:
        start = len(flat_exemplars)
        flat_exemplars.extend(STUDY_TYPE_ROUTES[rname])
        route_slices[rname] = (start, len(flat_exemplars))

    # Try dense embeddings first (caching route centroids per backend)
    dense_vecs, backend = await embed_texts_dense(texts, settings)
    if dense_vecs is not None:
        cache_key = (backend, "study_types_v1")
        centroids = _ROUTE_CENTROID_CACHE.get(cache_key)
        if centroids is None:
            ex_vecs, _ = await embed_texts_dense(flat_exemplars, settings)
            if ex_vecs is not None:
                centroids = {}
                for rname, (s, e) in route_slices.items():
                    dim = len(ex_vecs[s])
                    avg = [sum(ex_vecs[i][d] for i in range(s, e)) / (e - s) for d in range(dim)]
                    centroids[rname] = _l2_normalize(avg)
                _ROUTE_CENTROID_CACHE[cache_key] = centroids

        if centroids is not None:
            decisions: list[SemanticRouteDecision] = []
            for vec in dense_vecs:
                scores = {rname: _cosine_dense(vec, cvec) for rname, cvec in centroids.items()}
                best_route, best_score = max(scores.items(), key=lambda kv: kv[1])
                trial_score = scores["interventional_trial_readout"]
                margin = round(best_score - trial_score, 4)
                should_reject = (
                    best_route != "interventional_trial_readout"
                    and best_score >= 0.62
                    and margin >= 0.06
                )
                decisions.append(
                    SemanticRouteDecision(
                        route=best_route,
                        score=round(best_score, 4),
                        trial_score=round(trial_score, 4),
                        margin=margin,
                        should_reject=should_reject,
                        backend=backend,
                    )
                )
            return decisions, backend

    # Zero-dependency fallback: character 4-gram + word n-gram TF-IDF similarity against concatenated route prototypes
    route_docs = [" ".join(STUDY_TYPE_ROUTES[r]) for r in route_names]
    all_sparse = _build_sparse_tfidf([*route_docs, *texts])
    route_vecs = {rname: all_sparse[i] for i, rname in enumerate(route_names)}
    cand_vecs = all_sparse[len(route_names) :]

    decisions = []
    for cvec in cand_vecs:
        scores = {rname: _cosine_sparse(cvec, rvec) for rname, rvec in route_vecs.items()}
        best_route, best_score = max(scores.items(), key=lambda kv: kv[1])
        trial_score = scores["interventional_trial_readout"]
        margin = round(best_score - trial_score, 4)
        should_reject = (
            best_route != "interventional_trial_readout"
            and best_score >= 0.16
            and margin >= 0.05
        )
        decisions.append(
            SemanticRouteDecision(
                route=best_route,
                score=round(best_score, 4),
                trial_score=round(trial_score, 4),
                margin=margin,
                should_reject=should_reject,
                backend="lexical_ngram_fallback",
            )
        )
    return decisions, "lexical_ngram_fallback"


async def route_indication_plan(
    abstract_text: str,
    cached_plans: dict[str, ExtractionPlan],
    settings: Settings,
) -> tuple[str | None, float, str]:
    """Match an incoming paper abstract to a cached IndicationPlan in ~20ms; returns (key_or_None, score, backend)."""
    if not cached_plans or not abstract_text.strip():
        return None, 0.0, "none"

    keys = list(cached_plans.keys())
    plan_docs: list[str] = []
    for k in keys:
        p = cached_plans[k]
        covs = " ".join(f"{f.label} {' '.join(f.synonyms)}" for f in p.custom_covariates)
        eps = " ".join(f"{f.label} {' '.join(f.synonyms)}" for f in p.custom_endpoints)
        aes = " ".join(p.aes_of_interest)
        plan_docs.append(f"{k.replace('_', ' ')} {p.indication_context or ''} {p.question} {covs} {eps} {aes}".strip())

    dense_vecs, backend = await embed_texts_dense([abstract_text[:2000], *plan_docs], settings)
    if dense_vecs is not None and len(dense_vecs) == len(plan_docs) + 1:
        q_vec = dense_vecs[0]
        scored = sorted(
            ((keys[i], _cosine_dense(q_vec, dense_vecs[i + 1])) for i in range(len(keys))),
            key=lambda kv: kv[1],
            reverse=True,
        )
        best_key, best_score = scored[0]
        runner_up = scored[1][1] if len(scored) > 1 else 0.0
        if best_score >= 0.72 and (len(scored) == 1 or best_score - runner_up >= 0.05):
            return best_key, round(best_score, 4), backend
        return None, round(best_score, 4), backend

    sparse_vecs = _build_sparse_tfidf([abstract_text[:2000], *plan_docs])
    q_sparse = sparse_vecs[0]
    scored = sorted(
        ((keys[i], _cosine_sparse(q_sparse, sparse_vecs[i + 1])) for i in range(len(keys))),
        key=lambda kv: kv[1],
        reverse=True,
    )
    best_key, best_score = scored[0]
    runner_up = scored[1][1] if len(scored) > 1 else 0.0
    if best_score >= 0.28 and (len(scored) == 1 or best_score - runner_up >= 0.06):
        return best_key, round(best_score, 4), "lexical_ngram_fallback"
    return None, round(best_score, 4), "lexical_ngram_fallback"
