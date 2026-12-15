from __future__ import annotations

import hashlib
import io
import logging
import re
import tarfile
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from app.exporter import normalize_date_sort_key
from app.watcher.models import _CandidateStudy, _extract_nct_id
from app.watcher.screening import (
    _EPMC_EXCLUSION_CLAUSE,
    _PUBMED_CLINICAL_TRIAL_FILTER,
    _scope_query_to_title_abs,
    _strip_pubmed_tags,
)

logger = logging.getLogger("clinical_extract_api")

PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPE_PMC_FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
NCBI_PMC_OA_URL = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
OPENALEX_DOI_URL = "https://api.openalex.org/works/https://doi.org/{doi}"
CTGOV_STUDIES_URL = "https://clinicaltrials.gov/api/v2/studies"



def _clean_xml_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return re.sub(r"\s+", " ", "".join(elem.itertext())).strip()


def _jats_table_to_markdown(table_elem: ET.Element) -> str:
    rows: list[list[str]] = []
    for tr in table_elem.findall(".//tr"):
        cells = [_clean_xml_text(cell).replace("|", "/") for cell in tr if cell.tag in {"th", "td"}]
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def jats_xml_to_markdown(xml_text: str) -> str:
    """Convert Europe PMC / PMC JATS full-text XML (including tables) into clean Markdown."""
    root = ET.fromstring(xml_text)
    parts: list[str] = []

    title_el = root.find(".//article-meta/title-group/article-title")
    if title_el is not None:
        title = _clean_xml_text(title_el)
        if title:
            parts.append(f"# {title}")

    abstract_el = root.find(".//article-meta/abstract")
    if abstract_el is not None:
        abs_text = _clean_xml_text(abstract_el)
        if abs_text:
            parts.append(f"## Abstract\n\n{abs_text}")

    body = root.find(".//body")
    if body is not None:
        for sec in body.findall("./sec"):
            sec_title = _clean_xml_text(sec.find("./title")) or "Section"
            sec_lines = [f"## {sec_title}"]
            for child in sec:
                if child.tag == "p":
                    txt = _clean_xml_text(child)
                    if txt:
                        sec_lines.append(txt)
                elif child.tag == "sec":
                    sub_title = _clean_xml_text(child.find("./title"))
                    if sub_title:
                        sec_lines.append(f"### {sub_title}")
                    for sub_p in child.findall(".//p"):
                        txt = _clean_xml_text(sub_p)
                        if txt:
                            sec_lines.append(txt)
                elif child.tag == "table-wrap":
                    label = _clean_xml_text(child.find("./label"))
                    caption = _clean_xml_text(child.find("./caption"))
                    if label or caption:
                        sec_lines.append(f"### {label}: {caption}".strip(": "))
                    tbl = child.find(".//table")
                    if tbl is not None:
                        md_tbl = _jats_table_to_markdown(tbl)
                        if md_tbl:
                            sec_lines.append(md_tbl)
            parts.append("\n\n".join(sec_lines))

    # Also catch standalone table-wraps (e.g., floats-group at end of JATS XML)
    floats = root.find(".//floats-group")
    if floats is not None:
        for tw in floats.findall(".//table-wrap"):
            label = _clean_xml_text(tw.find("./label")) or "Table"
            caption = _clean_xml_text(tw.find("./caption"))
            tbl = tw.find(".//table")
            if tbl is not None:
                md_tbl = _jats_table_to_markdown(tbl)
                if md_tbl:
                    header = f"## {label}: {caption}" if caption else f"## {label}"
                    parts.append(f"{header}\n\n{md_tbl}")

    return "\n\n".join(parts).strip()


def ctgov_study_to_markdown(study_json: dict[str, Any]) -> str | None:
    """Convert a ClinicalTrials.gov API v2 study JSON (with posted resultsSection) to Markdown."""
    protocol = study_json.get("protocolSection") or {}
    results = study_json.get("resultsSection")
    if not results:
        return None

    ident = protocol.get("identificationModule") or {}
    design = protocol.get("designModule") or {}
    status_mod = protocol.get("statusModule") or {}
    sponsor_mod = protocol.get("sponsorCollaboratorsModule") or {}
    conditions_mod = protocol.get("conditionsModule") or {}
    desc_mod = protocol.get("descriptionModule") or {}

    nct_id = ident.get("nctId", "")
    title = ident.get("officialTitle") or ident.get("briefTitle") or nct_id
    phases = ", ".join(design.get("phases") or [])
    conditions = ", ".join(conditions_mod.get("conditions") or [])
    sponsor = (sponsor_mod.get("leadSponsor") or {}).get("name")

    parts: list[str] = [
        (
            f"## Abstract\nTrial: {title}\nNCT ID: {nct_id}\nPhase: {phases}\nIndication: {conditions}\nSponsor: {sponsor or ''}\n"
            f"Start Date: {(status_mod.get('startDateStruct') or {}).get('date', '')}\n"
            f"Completion Date: {(status_mod.get('primaryCompletionDateStruct') or {}).get('date', '')}\n"
            f"\n{desc_mod.get('briefSummary', '')}"
        )
    ]

    # Baseline characteristics table
    baseline = results.get("baselineCharacteristicsModule") or {}
    b_groups = baseline.get("groups") or []
    group_ids = [g.get("id", "") for g in b_groups]
    group_titles = [g.get("title", g.get("id", "Arm")) for g in b_groups]
    b_measures = baseline.get("measures") or []
    if group_ids and b_measures:
        rows = [
            "| Characteristic | " + " | ".join(group_titles) + " |",
            "| --- | " + " | ".join(["---"] * len(group_titles)) + " |",
        ]
        # Add group denominator counts if present
        denoms = baseline.get("denoms") or []
        if denoms:
            counts_by_g = {c.get("groupId"): c.get("value", "") for c in (denoms[0].get("counts") or [])}
            rows.append("| Enrolled (N) | " + " | ".join(str(counts_by_g.get(gid, "")) for gid in group_ids) + " |")
        for m in b_measures:
            m_title = m.get("title", "")
            unit = m.get("unitOfMeasure", "")
            for cls in m.get("classes") or [{}]:
                cls_title = cls.get("title", "")
                for cat in cls.get("categories") or [{}]:
                    cat_title = cat.get("title", "")
                    label_parts = [p for p in (m_title, cls_title, cat_title) if p]
                    label = " - ".join(label_parts)
                    if unit:
                        label = f"{label} ({unit})"
                    vals_by_g: dict[str, str] = {}
                    for meas in cat.get("measurements") or []:
                        val = meas.get("value", "")
                        lo = meas.get("lowerLimit")
                        hi = meas.get("upperLimit")
                        spread = meas.get("spread")
                        if lo is not None and hi is not None:
                            val = f"{val} ({lo}-{hi})"
                        elif spread is not None:
                            val = f"{val} (+/-{spread})"
                        vals_by_g[meas.get("groupId", "")] = str(val)
                    rows.append(
                        f"| {label.replace('|', '/')} | "
                        + " | ".join(vals_by_g.get(gid, "") for gid in group_ids)
                        + " |"
                    )
        parts.append("## Table 1: Baseline Characteristics\n\n" + "\n".join(rows))

    # Outcome measures
    outcomes_mod = results.get("outcomeMeasuresModule") or {}
    outcome_measures = outcomes_mod.get("outcomeMeasures") or []
    if outcome_measures:
        out_lines = ["## Efficacy Outcome Measures"]
        for om in outcome_measures[:12]:
            om_title = om.get("title", "Outcome")
            om_type = om.get("type", "")
            om_unit = om.get("unitOfMeasure", "")
            om_groups = {g.get("id"): g.get("title", g.get("id")) for g in (om.get("groups") or [])}
            out_lines.append(f"### {om_type}: {om_title} ({om_unit})")
            for cls in om.get("classes") or [{}]:
                for cat in cls.get("categories") or [{}]:
                    for meas in cat.get("measurements") or []:
                        gname = om_groups.get(meas.get("groupId"), meas.get("groupId", ""))
                        val = meas.get("value", "")
                        lo = meas.get("lowerLimit")
                        hi = meas.get("upperLimit")
                        ci = f" (95% CI {lo} to {hi})" if lo is not None and hi is not None else ""
                        out_lines.append(f"- {gname}: {val} {om_unit}{ci}".strip())
            for an in om.get("analyses") or []:
                param = an.get("paramType", "")
                pval = an.get("paramValue", "")
                ci_lo = an.get("ciLowerLimit")
                ci_hi = an.get("ciUpperLimit")
                p_val = an.get("pValue")
                if param and pval:
                    ci_txt = f" (95% CI {ci_lo}-{ci_hi})" if ci_lo is not None and ci_hi is not None else ""
                    p_txt = f", P={p_val}" if p_val else ""
                    out_lines.append(f"- Comparative {param}: {pval}{ci_txt}{p_txt}")
        parts.append("\n".join(out_lines))

    # Adverse events
    ae_mod = results.get("adverseEventsModule") or {}
    ae_groups = ae_mod.get("eventGroups") or []
    if ae_groups:
        ae_g_ids = [g.get("id", "") for g in ae_groups]
        ae_g_titles = [g.get("title", g.get("id", "Arm")) for g in ae_groups]
        ae_lines = ["## Table 2: Adverse Events"]
        for g in ae_groups:
            ae_lines.append(
                f"- {g.get('title')}: Serious AEs {g.get('seriousNumAffected')}/{g.get('seriousNumAtRisk')}, "
                f"Other AEs {g.get('otherNumAffected')}/{g.get('otherNumAtRisk')}, "
                f"Deaths {g.get('deathsNumAffected')}/{g.get('deathsNumAtRisk')}"
            )
        ae_table = [
            "| Adverse Event | Category | " + " | ".join(ae_g_titles) + " |",
            "| --- | --- | " + " | ".join(["---"] * len(ae_g_titles)) + " |",
        ]
        for category, key in (("Serious", "seriousEvents"), ("Other", "otherEvents")):
            for ev in (ae_mod.get(key) or [])[:40]:
                term = (ev.get("term") or "").replace("|", "/")
                stats_by_g: dict[str, str] = {}
                for st in ev.get("stats") or []:
                    aff = st.get("numAffected")
                    risk = st.get("numAtRisk")
                    if aff is not None and risk:
                        pct = round(100.0 * float(aff) / float(risk), 1)
                        stats_by_g[st.get("groupId", "")] = f"{aff}/{risk} ({pct}%)"
                    elif aff is not None:
                        stats_by_g[st.get("groupId", "")] = str(aff)
                ae_table.append(
                    f"| {term} | {category} | "
                    + " | ".join(stats_by_g.get(gid, "") for gid in ae_g_ids)
                    + " |"
                )
        ae_lines.append("\n".join(ae_table))
        parts.append("\n\n".join(ae_lines))

    return "\n\n".join(parts)


def _resolve_date_bounds(
    start_date: str | None,
    end_date: str | None,
    lookback_days: int | None,
) -> tuple[str | None, str | None]:
    """Resolve effective (start_date, end_date) in YYYY-MM-DD; supports historical pulls up to end_date."""
    if start_date or end_date:
        return start_date, end_date
    if lookback_days is not None:
        today = date.today()
        return (today - timedelta(days=lookback_days)).isoformat(), today.isoformat()
    return None, None


def _build_pubmed_esearch_params(
    query: str,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    max_results: int = 10,
    clinical_trials_only: bool = True,
) -> dict[str, str]:
    term = query.strip()
    if clinical_trials_only and "[pt]" not in term.lower() and "[publication type]" not in term.lower():
        term = f"({term}) AND {_PUBMED_CLINICAL_TRIAL_FILTER}"
    params: dict[str, str] = {
        "db": "pubmed",
        "term": term,
        "retmode": "json",
        "sort": "pub date" if lookback_days is not None else "relevance",
        "retmax": str(max_results),
    }
    eff_start, eff_end = _resolve_date_bounds(start_date, end_date, lookback_days)
    if eff_start or eff_end:
        params["datetype"] = "pdat"
        params["mindate"] = (eff_start or "1900-01-01").replace("-", "/")
        params["maxdate"] = (eff_end or "2099-12-31").replace("-", "/")
    return params


def _parse_pubmed_efetch_xml(
    xml_text: str,
    nct_hints: dict[str, tuple[str | None, str | None]] | None = None,
) -> list[_CandidateStudy]:
    """Parse PubMed efetch XML into candidate studies, preserving optional CT.gov (nct_id, trial_name) hints."""
    root = ET.fromstring(xml_text)
    candidates: list[_CandidateStudy] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = _clean_xml_text(article.find(".//MedlineCitation/PMID"))
        if not pmid:
            continue
        title = _clean_xml_text(article.find(".//Article/ArticleTitle"))
        journal = _clean_xml_text(article.find(".//Article/Journal/Title"))
        year = _clean_xml_text(article.find(".//Article/Journal/JournalIssue/PubDate/Year"))
        month = _clean_xml_text(article.find(".//Article/Journal/JournalIssue/PubDate/Month"))
        day = _clean_xml_text(article.find(".//Article/Journal/JournalIssue/PubDate/Day"))
        pub_date = "-".join(p for p in (year, month, day) if p) or None
        abstract = " ".join(
            _clean_xml_text(el) for el in article.findall(".//Article/Abstract/AbstractText") if _clean_xml_text(el)
        ) or None

        doi = None
        pmcid = None
        for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = (aid.attrib.get("IdType") or "").lower()
            if id_type == "doi":
                doi = _clean_xml_text(aid)
            elif id_type == "pmc":
                pmcid = _clean_xml_text(aid)

        hint_nct, hint_trial = (nct_hints or {}).get(pmid, (None, None))
        nct_id = hint_nct
        if not nct_id:
            for acc in article.findall(".//DataBankList/DataBank/AccessionNumberList/AccessionNumber"):
                found = _extract_nct_id(_clean_xml_text(acc))
                if found:
                    nct_id = found
                    break
        if not nct_id:
            nct_id = _extract_nct_id(abstract) or _extract_nct_id(title)

        candidates.append(
            _CandidateStudy(
                dedup_key=f"pmid:{pmid}",
                source="pubmed",
                external_id=pmid,
                title=title or None,
                journal=journal or None,
                pub_date=pub_date,
                doi=doi,
                nct_id=nct_id,
                trial_name=hint_trial,
                pmcid=pmcid,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                abstract=abstract,
                is_open_access=bool(pmcid),
            )
        )
    return candidates


async def fetch_pubmed_candidates_by_pmids(
    pmids: list[str],
    nct_hints: dict[str, tuple[str | None, str | None]] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
) -> list[_CandidateStudy]:
    """Batch-fetch specific PubMed articles (e.g., ClinicalTrials.gov linked RESULT publications)."""
    clean_pmids = list(dict.fromkeys(p.strip() for p in pmids if p and p.strip().isdigit()))
    if not clean_pmids:
        return []
    async with httpx.AsyncClient(timeout=30.0) as client:
        efetch = await client.get(
            PUBMED_EFETCH_URL,
            params={"db": "pubmed", "id": ",".join(clean_pmids[:50]), "retmode": "xml"},
        )
        efetch.raise_for_status()
        candidates = _parse_pubmed_efetch_xml(efetch.text, nct_hints=nct_hints)

    eff_start, eff_end = _resolve_date_bounds(start_date, end_date, lookback_days)
    if not (eff_start or eff_end):
        return candidates

    lo = normalize_date_sort_key(eff_start) if eff_start else ""
    hi = normalize_date_sort_key(eff_end) if eff_end else ""
    filtered: list[_CandidateStudy] = []
    for cand in candidates:
        pnorm = normalize_date_sort_key(cand.pub_date)
        if not pnorm:
            filtered.append(cand)
            continue
        if lo and pnorm < lo:
            continue
        if hi and pnorm > hi:
            continue
        filtered.append(cand)
    return filtered


async def fetch_pubmed_candidates(
    query: str,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    max_results: int = 10,
    clinical_trials_only: bool = True,
    page_state: dict[str, Any] | None = None,
) -> list[_CandidateStudy]:
    """Query PubMed E-utilities for historical or recent studies matching `query` (supports pagination via `page_state`)."""
    esearch_params = _build_pubmed_esearch_params(
        query=query,
        start_date=start_date,
        end_date=end_date,
        lookback_days=lookback_days,
        max_results=max_results,
        clinical_trials_only=clinical_trials_only,
    )
    retstart = int(page_state.get("retstart", 0)) if page_state is not None else 0
    if retstart > 0:
        esearch_params["retstart"] = str(retstart)
    async with httpx.AsyncClient(timeout=30.0) as client:
        esearch = await client.get(PUBMED_ESEARCH_URL, params=esearch_params)
        esearch.raise_for_status()
        esearch_result = esearch.json().get("esearchresult") or {}
        id_list = esearch_result.get("idlist") or []
        if page_state is not None:
            total_count = int(esearch_result.get("count") or 0)
            next_start = retstart + len(id_list)
            page_state["retstart"] = next_start
            page_state["has_more"] = bool(id_list) and next_start < total_count
        if not id_list:
            return []

        efetch = await client.get(
            PUBMED_EFETCH_URL,
            params={"db": "pubmed", "id": ",".join(id_list), "retmode": "xml"},
        )
        efetch.raise_for_status()
        xml_text = efetch.text

    return _parse_pubmed_efetch_xml(xml_text)


def _extract_epmc_pdf_urls(item: dict[str, Any], pmcid: str | None) -> list[str]:
    """Extract open-access / free PDF URLs from Europe PMC fullTextUrlList (excluding 403 ?pdf=render)."""
    urls: list[str] = []
    ft_list = (item.get("fullTextUrlList") or {}).get("fullTextUrl") or []
    for entry in ft_list:
        style = str(entry.get("documentStyle") or "").lower()
        avail = str(entry.get("availabilityCode") or "").upper()
        url = entry.get("url")
        if (
            url
            and style == "pdf"
            and avail in {"OA", "F"}
            and "?pdf=render" not in url
            and url not in urls
        ):
            urls.append(url)
    return urls


def _build_epmc_query(
    query: str,
    open_access_only: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    clinical_trials_only: bool = True,
) -> str:
    scoped = _scope_query_to_title_abs(query) if clinical_trials_only else _strip_pubmed_tags(query)
    clauses = [f"({scoped})"]
    if clinical_trials_only:
        clauses.append(_EPMC_EXCLUSION_CLAUSE)
    if open_access_only:
        clauses.append("OPEN_ACCESS:Y")
    eff_start, eff_end = _resolve_date_bounds(start_date, end_date, lookback_days)
    if eff_start or eff_end:
        lo = eff_start or "1900-01-01"
        hi = eff_end or "2099-12-31"
        clauses.append(f"FIRST_PDATE:[{lo} TO {hi}]")
    return " AND ".join(clauses)


async def fetch_europe_pmc_candidates(
    query: str,
    max_results: int = 10,
    open_access_only: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    clinical_trials_only: bool = True,
    page_state: dict[str, Any] | None = None,
) -> list[_CandidateStudy]:
    """Query Europe PMC REST API for historical or recent articles (supports cursorMark pagination)."""
    effective_query = _build_epmc_query(
        query=query,
        open_access_only=open_access_only,
        start_date=start_date,
        end_date=end_date,
        lookback_days=lookback_days,
        clinical_trials_only=clinical_trials_only,
    )
    params: dict[str, str] = {
        "query": effective_query,
        "format": "json",
        "resultType": "core",
        "pageSize": str(max_results),
    }
    cursor = str(page_state.get("cursor_mark") or "*") if page_state is not None else None
    if cursor is not None:
        params["cursorMark"] = cursor
    # Use date sort for rolling watches; omit sort for historical pulls so Europe PMC uses fast native relevance ranking
    if lookback_days is not None:
        params["sort"] = "P_PDATE_D desc"
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.get(
            EUROPE_PMC_SEARCH_URL,
            params=params,
        )
        resp.raise_for_status()
        data = resp.json()

    results = (data.get("resultList") or {}).get("result") or []
    if page_state is not None:
        next_cursor = data.get("nextCursorMark")
        page_state["cursor_mark"] = next_cursor
        page_state["has_more"] = bool(results) and bool(next_cursor) and next_cursor != cursor
    candidates: list[_CandidateStudy] = []
    for item in results:
        pmid = item.get("pmid")
        pmcid = item.get("pmcid")
        doi = item.get("doi")
        ext_id = str(pmid or pmcid or item.get("id") or "")
        if not ext_id:
            continue
        dedup_key = f"pmid:{pmid}" if pmid else (f"pmcid:{pmcid}" if pmcid else f"epmc:{ext_id}")
        abstract = item.get("abstractText")
        title = item.get("title")
        pdf_urls = _extract_epmc_pdf_urls(item, pmcid)
        is_oa = (str(item.get("isOpenAccess", "")).upper() == "Y" and bool(pmcid)) or bool(pdf_urls)
        journal = (item.get("journalInfo") or {}).get("journal", {}).get("title") or item.get("journalTitle")
        nct_id = _extract_nct_id(abstract) or _extract_nct_id(title)
        url = (
            f"https://europepmc.org/article/PMC/{pmcid}"
            if pmcid
            else (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None)
        )
        candidates.append(
            _CandidateStudy(
                dedup_key=dedup_key,
                source="europe_pmc",
                external_id=ext_id,
                title=title,
                journal=journal,
                pub_date=item.get("firstPublicationDate") or item.get("pubYear"),
                doi=doi,
                nct_id=nct_id,
                pmcid=pmcid,
                url=url,
                pdf_urls=pdf_urls,
                abstract=abstract,
                is_open_access=is_oa,
            )
        )
    return candidates


async def lookup_openalex_pdf_url(doi: str) -> str | None:
    """Query OpenAlex (Unpaywall index) for a legal open-access PDF URL for the given DOI."""
    clean_doi = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    if not clean_doi:
        return None
    url = OPENALEX_DOI_URL.format(doi=clean_doi)
    headers = {"User-Agent": "clinical-extract-api/0.2 (open-access literature watcher)"}
    try:
        async with httpx.AsyncClient(timeout=15.0, headers=headers) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                return None
            data = resp.json()
    except (httpx.HTTPError, ValueError):
        return None

    best_oa = data.get("best_oa_location") or {}
    if best_oa.get("pdf_url"):
        return str(best_oa["pdf_url"])
    for loc in data.get("locations") or []:
        if loc.get("is_oa") and loc.get("pdf_url"):
            return str(loc["pdf_url"])
    return None


def _safe_pdf_filename(cand: _CandidateStudy) -> str:
    readout_tag = cand.readout_type if cand.readout_type and cand.readout_type != "unspecified" else None
    stem_parts = [cand.trial_name, cand.nct_id, readout_tag, cand.pmcid or cand.external_id, cand.title]
    raw = "_".join(p for p in stem_parts if p)
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_")[:120]
    if not cleaned:
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", cand.dedup_key)
    return f"{cleaned}.pdf"


def _parse_ncbi_oa_links(xml_text: str) -> tuple[str | None, str | None]:
    """Parse NCBI PMC OA API XML into HTTPS (pdf_url, tgz_url)."""
    root = ET.fromstring(xml_text)
    pdf_url: str | None = None
    tgz_url: str | None = None
    for link in root.findall(".//record/link"):
        fmt = (link.attrib.get("format") or "").lower()
        href = (link.attrib.get("href") or "").strip()
        if not href:
            continue
        if href.startswith("ftp://ftp.ncbi.nlm.nih.gov/"):
            href = "https://ftp.ncbi.nlm.nih.gov/" + href.removeprefix("ftp://ftp.ncbi.nlm.nih.gov/")
        if fmt == "pdf" and not pdf_url:
            pdf_url = href
        elif fmt == "tgz" and not tgz_url:
            tgz_url = href
    return pdf_url, tgz_url


async def lookup_ncbi_pmc_oa_links(pmcid: str) -> tuple[str | None, str | None]:
    """Query NCBI's official programmatic PMC OA API for direct HTTPS pdf / tgz package links."""
    headers = {"User-Agent": "clinical-extract-api/0.2 (open-access literature watcher)"}
    try:
        async with httpx.AsyncClient(timeout=15.0, headers=headers) as client:
            resp = await client.get(NCBI_PMC_OA_URL, params={"id": pmcid})
            if resp.status_code != 200 or not resp.text.strip():
                return None, None
            return _parse_ncbi_oa_links(resp.text)
    except (httpx.HTTPError, ET.ParseError):
        return None, None


def _extract_pdf_from_tgz(tgz_bytes: bytes) -> bytes | None:
    """Extract the first valid PDF file from an official NCBI PMC OA .tar.gz package."""
    try:
        with tarfile.open(fileobj=io.BytesIO(tgz_bytes), mode="r:gz") as tf:
            pdf_members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".pdf")]
            # Prefer the largest PDF (main article rather than tiny supplementary figure)
            pdf_members.sort(key=lambda m: m.size, reverse=True)
            for member in pdf_members:
                extracted = tf.extractfile(member)
                if not extracted:
                    continue
                data = extracted.read()
                if len(data) >= 1024 and data[:5].startswith(b"%PDF-"):
                    return data
    except (tarfile.TarError, OSError):
        return None
    return None


async def lookup_epmc_article_meta(pmid: str) -> tuple[str | None, str | None, list[str]]:
    """Look up (pmcid, doi, oa_pdf_urls) on Europe PMC for a PubMed ID."""
    if not pmid or not pmid.strip().isdigit():
        return None, None, []
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                EUROPE_PMC_SEARCH_URL,
                params={
                    "query": f"EXT_ID:{pmid.strip()} AND SRC:MED",
                    "format": "json",
                    "resultType": "core",
                    "pageSize": "1",
                },
            )
            if resp.status_code != 200:
                return None, None, []
            results = (resp.json().get("resultList") or {}).get("result") or []
            if not results:
                return None, None, []
            item = results[0]
            pmcid = item.get("pmcid")
            doi = item.get("doi")
            pdf_urls = _extract_epmc_pdf_urls(item, pmcid)
            return pmcid, doi, pdf_urls
    except (httpx.HTTPError, ValueError):
        return None, None, []


async def download_oa_pdf(
    cand: _CandidateStudy,
    dest_dir: Path,
) -> tuple[str | None, str | None]:
    """Attempt to download a valid open-access PDF for `cand`. Returns (saved_path, pdf_url)."""
    pdf_urls: list[str] = []
    tgz_url: str | None = None

    pmcid = cand.pmcid
    doi = cand.doi
    extra_epmc_urls = list(cand.pdf_urls)

    # Enrich bare PMID candidates (e.g., from PubMed or CT.gov linked PMIDs) with Europe PMC pmcid/pdf_urls
    if not pmcid and cand.external_id.isdigit():
        found_pmcid, found_doi, found_urls = await lookup_epmc_article_meta(cand.external_id)
        pmcid = pmcid or found_pmcid
        doi = doi or found_doi
        for u in found_urls:
            if u not in extra_epmc_urls:
                extra_epmc_urls.append(u)

    # 1. Official NCBI PMC Open Access programmatic endpoint (most reliable for PMC OA PDFs)
    if pmcid:
        ncbi_pdf, ncbi_tgz = await lookup_ncbi_pmc_oa_links(pmcid)
        if ncbi_pdf:
            pdf_urls.append(ncbi_pdf)
        tgz_url = ncbi_tgz

    # 2. Direct OA PDF links from Europe PMC metadata
    for u in extra_epmc_urls:
        if "?pdf=render" not in u and u not in pdf_urls:
            pdf_urls.append(u)

    # 3. OpenAlex / Unpaywall OA PDF lookup by DOI
    if doi:
        oa_pdf = await lookup_openalex_pdf_url(doi)
        if oa_pdf and oa_pdf not in pdf_urls:
            pdf_urls.append(oa_pdf)

    # 4. Official NCBI PMC direct PDF endpoint fallback (works for many NIH author manuscripts in PMC)
    if pmcid:
        pmc_direct = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/"
        if pmc_direct not in pdf_urls:
            pdf_urls.append(pmc_direct)

    headers = {
        "User-Agent": "clinical-extract-api/0.2 (open-access literature watcher)",
        "Accept": "application/pdf,*/*;q=0.8",
    }
    async with httpx.AsyncClient(timeout=45.0, follow_redirects=True, headers=headers) as client:
        for pdf_url in pdf_urls:
            try:
                resp = await client.get(pdf_url)
                if resp.status_code != 200:
                    continue
                content = resp.content
                if len(content) < 1024 or not content[:5].startswith(b"%PDF-"):
                    continue
                dest_dir.mkdir(parents=True, exist_ok=True)
                target = dest_dir / _safe_pdf_filename(cand)
                target.write_bytes(content)
                return str(target.resolve()), pdf_url
            except httpx.HTTPError:
                continue

        # Fallback: extract main PDF from NCBI OA .tar.gz bundle if no standalone PDF link succeeded
        if tgz_url:
            try:
                resp = await client.get(tgz_url)
                if resp.status_code == 200 and resp.content:
                    pdf_bytes = _extract_pdf_from_tgz(resp.content)
                    if pdf_bytes:
                        dest_dir.mkdir(parents=True, exist_ok=True)
                        target = dest_dir / _safe_pdf_filename(cand)
                        target.write_bytes(pdf_bytes)
                        return str(target.resolve()), tgz_url
            except httpx.HTTPError:
                pass
    return None, None


async def fetch_europe_pmc_fulltext_markdown(pmcid: str) -> str | None:
    """Download open-access JATS XML from Europe PMC and convert to Markdown."""
    url = EUROPE_PMC_FULLTEXT_URL.format(pmcid=pmcid)
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.get(url)
        if resp.status_code != 200 or not resp.text.strip():
            return None
        return jats_xml_to_markdown(resp.text)


def _extract_ctgov_result_pmids(study_json: dict[str, Any]) -> list[str]:
    """Extract linked RESULT/DERIVED publication PMIDs from ClinicalTrials.gov referencesModule."""
    refs = ((study_json.get("protocolSection") or {}).get("referencesModule") or {}).get("references") or []
    pmids: list[str] = []
    for ref in refs:
        ref_type = str(ref.get("type") or "").upper()
        pmid = str(ref.get("pmid") or "").strip()
        if ref_type in {"RESULT", "DERIVED"} and pmid.isdigit() and pmid not in pmids:
            pmids.append(pmid)
    return pmids


_CTGOV_SETTING_WORDS_RE = re.compile(
    r"\b(first-line|first line|1l|second-line|2l|previously untreated|metastatic|locally advanced|advanced|unresectable|stage\s*iv|relapsed|refractory)\b",
    re.IGNORECASE,
)


def _split_ctgov_condition_and_setting(
    condition: str | None,
    indication: str | None = None,
) -> tuple[str | None, str | None]:
    """Clean overly literal setting adjectives out of CT.gov query.cond and move stage keyword to query.term."""
    setting_terms: list[str] = []
    source_text = f"{condition or ''} {indication or ''}".lower()
    for term in ("metastatic", "advanced", "unresectable", "relapsed", "refractory"):
        if term in source_text and term not in setting_terms:
            setting_terms.append(term)
    setting_term = setting_terms[0] if setting_terms else None

    if not condition:
        return None, setting_term
    cleaned = _CTGOV_SETTING_WORDS_RE.sub("", condition)
    cleaned = re.sub(r"[,/]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (cleaned if len(cleaned) >= 4 else condition.strip()), setting_term


def _build_ctgov_params(
    query: str | None = None,
    condition: str | None = None,
    intervention: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    max_results: int = 10,
    clinical_trials_only: bool = True,
    setting_term: str | None = None,
) -> dict[str, str]:
    """Build valid ClinicalTrials.gov v2 query parameters (supporting historical date windows)."""
    params: dict[str, str] = {
        "pageSize": str(max_results),
        "sort": "LastUpdatePostDate:desc" if lookback_days is not None else "EnrollmentCount:desc",
    }
    if condition:
        params["query.cond"] = condition.strip()
    if intervention:
        params["query.intr"] = intervention.strip()
    if setting_term and condition:
        params["query.term"] = setting_term.strip()
    elif query and not (condition or intervention):
        params["query.term"] = _strip_pubmed_tags(query)

    adv_clauses: list[str] = []
    if clinical_trials_only:
        adv_clauses.append("AREA[StudyType]INTERVENTIONAL AND AREA[Phase](PHASE2 OR PHASE3 OR PHASE4)")
    eff_start, eff_end = _resolve_date_bounds(start_date, end_date, lookback_days)
    if eff_start or eff_end:
        lo = eff_start or "MIN"
        hi = eff_end or "MAX"
        adv_clauses.append(f"AREA[StudyFirstPostDate]RANGE[{lo},{hi}]")
    if adv_clauses:
        params["filter.advanced"] = " AND ".join(adv_clauses)
    return params


async def fetch_clinicaltrials_study_markdown(nct_id: str) -> str | None:
    """Fetch a single ClinicalTrials.gov v2 study by NCT ID and render its resultsSection to Markdown."""
    clean_nct = _extract_nct_id(nct_id)
    if not clean_nct:
        return None
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{CTGOV_STUDIES_URL}/{clean_nct}")
        if resp.status_code != 200:
            return None
        return ctgov_study_to_markdown(resp.json())


async def fetch_clinicaltrials_candidates(
    query: str | None = None,
    condition: str | None = None,
    intervention: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_days: int | None = None,
    max_results: int = 10,
    clinical_trials_only: bool = True,
    follow_result_publications: bool = True,
    indication: str | None = None,
    page_state: dict[str, Any] | None = None,
) -> list[_CandidateStudy]:
    """Query ClinicalTrials.gov v2 API for studies and optionally follow linked RESULT publication PMIDs."""
    clean_cond, setting_term = _split_ctgov_condition_and_setting(condition, indication)
    use_fallback_query = bool(page_state.get("use_fallback_query")) if page_state is not None else False
    params = _build_ctgov_params(
        query=query,
        condition=clean_cond or condition,
        intervention=intervention,
        start_date=start_date,
        end_date=end_date,
        lookback_days=lookback_days,
        max_results=max_results,
        clinical_trials_only=clinical_trials_only,
        setting_term=None if use_fallback_query else setting_term,
    )
    page_token = page_state.get("page_token") if page_state is not None else None
    if page_token:
        params["pageToken"] = str(page_token)

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(CTGOV_STUDIES_URL, params=params)
        resp.raise_for_status()
        payload_json = resp.json()
        studies = payload_json.get("studies") or []
        # Fallback: if setting_term was too restrictive on page 1, retry without query.term
        if not studies and not page_token and setting_term and (clean_cond or condition):
            fallback_params = _build_ctgov_params(
                query=query,
                condition=clean_cond or condition,
                intervention=intervention,
                start_date=start_date,
                end_date=end_date,
                lookback_days=lookback_days,
                max_results=max_results,
                clinical_trials_only=clinical_trials_only,
                setting_term=None,
            )
            resp2 = await client.get(CTGOV_STUDIES_URL, params=fallback_params)
            resp2.raise_for_status()
            payload_json = resp2.json()
            studies = payload_json.get("studies") or []
            if page_state is not None:
                page_state["use_fallback_query"] = True

    if page_state is not None:
        next_token = payload_json.get("nextPageToken")
        page_state["page_token"] = next_token
        page_state["has_more"] = bool(studies) and bool(next_token)

    candidates: list[_CandidateStudy] = []
    linked_pmids: list[str] = []
    nct_hints: dict[str, tuple[str | None, str | None]] = {}

    for st in studies:
        protocol = st.get("protocolSection") or {}
        ident = protocol.get("identificationModule") or {}
        status_mod = protocol.get("statusModule") or {}
        desc_mod = protocol.get("descriptionModule") or {}
        nct_id = ident.get("nctId")
        if not nct_id:
            continue
        acronym = ident.get("acronym") or None
        md = ctgov_study_to_markdown(st)
        has_results = md is not None
        candidates.append(
            _CandidateStudy(
                dedup_key=f"nct:{nct_id}",
                source="clinicaltrials",
                external_id=nct_id,
                title=ident.get("officialTitle") or ident.get("briefTitle"),
                journal="ClinicalTrials.gov",
                pub_date=(status_mod.get("resultsFirstPostDateStruct") or {}).get("date")
                or (status_mod.get("lastUpdatePostDateStruct") or {}).get("date"),
                nct_id=nct_id,
                trial_name=acronym,
                url=f"https://clinicaltrials.gov/study/{nct_id}",
                abstract=desc_mod.get("briefSummary"),
                is_open_access=has_results,
                markdown=md,
            )
        )
        if follow_result_publications:
            for pmid in _extract_ctgov_result_pmids(st):
                if pmid not in nct_hints:
                    nct_hints[pmid] = (nct_id, acronym)
                    linked_pmids.append(pmid)

    if follow_result_publications and linked_pmids:
        cap = max(20, max_results * 3)
        try:
            linked_pubs = await fetch_pubmed_candidates_by_pmids(
                linked_pmids[:cap],
                nct_hints=nct_hints,
                start_date=start_date,
                end_date=end_date,
                lookback_days=lookback_days,
            )
            candidates.extend(linked_pubs)
        except (httpx.HTTPError, ET.ParseError) as exc:
            logger.warning("Failed to fetch CT.gov linked RESULT PMIDs: %s", exc)

    return candidates


def scan_local_folder_candidates(folder: str) -> list[_CandidateStudy]:
    """Scan a local inbox directory for PDF files keyed by SHA-256 content hash."""
    root = Path(folder).expanduser()
    if not root.exists() or not root.is_dir():
        return []
    candidates: list[_CandidateStudy] = []
    for pdf in sorted(root.rglob("*.pdf")):
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        candidates.append(
            _CandidateStudy(
                dedup_key=f"file:{digest}",
                source="local_folder",
                external_id=pdf.name,
                title=pdf.stem.replace("_", " "),
                journal="Local PDF",
                pub_date=datetime.fromtimestamp(pdf.stat().st_mtime, tz=UTC).date().isoformat(),
                url=str(pdf.resolve()),
                is_open_access=True,
                pdf_path=str(pdf.resolve()),
            )
        )
    return candidates

