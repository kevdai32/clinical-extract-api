import asyncio
from typing import Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.config import Settings
from app.harmonizer import (
    AE_PROMPT,
    BASELINE_PROMPT,
    ENDPOINTS_PROMPT,
    _call_ollama_structured,
)
from app.ocr import chunk_markdown, select_chunks
from app.schemas import (
    BranchName,
    CohortRecord,
    HarmonizedStudy,
    StudyAEExtraction,
    StudyBaselineExtraction,
    StudyEndpointsExtraction,
)


class ExtractionState(TypedDict, total=False):
    source_id: str
    markdown: str
    query: str | None
    include_ae: bool
    max_chunks: int
    retry_targets: list[BranchName]
    user_feedback: str | None
    baseline_res: dict | None
    endpoints_res: dict | None
    ae_res: dict | None
    study: dict | None
    warnings: list[str]
    approved: bool


async def extract_node(state: ExtractionState, config: RunnableConfig) -> ExtractionState:
    settings: Settings = config["configurable"]["settings"]
    chunks = chunk_markdown(state["markdown"], max_chars=4500)
    max_chunks = state.get("max_chunks", 5)
    targets = set(state.get("retry_targets", ["baseline", "endpoints"]))
    if state.get("include_ae") and "ae_res" not in state:
        targets.add("ae")

    feedback_block = (
        f"\nUSER CORRECTION FEEDBACK (fix these issues): {state['user_feedback']}\n"
        if state.get("user_feedback")
        else ""
    )

    tasks: dict[str, asyncio.Task] = {}

    if "baseline" in targets:
        b_hits = select_chunks(
            chunks,
            query="baseline characteristics age male female white asian black ethnicity ECOG Ann Arbor stage bulky POD24 refractory previous lines",
            max_chunks=max(2, max_chunks - 2),
        )
        b_ctx = "\n\n---\n\n".join(c for c in chunks if c in {chunks[0], *b_hits})
        tasks["baseline"] = asyncio.create_task(
            _call_ollama_structured(
                BASELINE_PROMPT,
                f"{feedback_block}Extract study metadata and baseline covariates:\n\n{b_ctx}",
                StudyBaselineExtraction,
                settings,
            )
        )

    if "endpoints" in targets:
        e_hits = select_chunks(
            chunks,
            query=state.get("query")
            or "complete response objective response progression-free survival duration of response overall survival median follow-up",
            max_chunks=max(2, max_chunks - 2),
        )
        e_ctx = "\n\n---\n\n".join(c for c in chunks if c in {chunks[0], *e_hits})
        q_block = f"USER FOCUS QUERY: {state['query']}\n\n" if state.get("query") else ""
        tasks["endpoints"] = asyncio.create_task(
            _call_ollama_structured(
                ENDPOINTS_PROMPT,
                f"{q_block}{feedback_block}Extract efficacy endpoints:\n\n{e_ctx}",
                StudyEndpointsExtraction,
                settings,
            )
        )

    if "ae" in targets:
        ae_hits = select_chunks(
            chunks,
            query="adverse events grade 1-2 grade 3 grade 4 cytokine release syndrome neutropenia serious adverse events discontinuation table 3",
            max_chunks=max(2, max_chunks - 2),
        )
        ae_ctx = "\n\n---\n\n".join(c for c in chunks if c in {chunks[0], *ae_hits})
        tasks["ae"] = asyncio.create_task(
            _call_ollama_structured(
                AE_PROMPT,
                f"{feedback_block}Extract safety summary and adverse events:\n\n{ae_ctx}",
                StudyAEExtraction,
                settings,
            )
        )

    results = dict(zip(tasks.keys(), await asyncio.gather(*tasks.values())))

    updates: ExtractionState = {}
    if "baseline" in results:
        updates["baseline_res"] = results["baseline"].model_dump()
    if "endpoints" in results:
        updates["endpoints_res"] = results["endpoints"].model_dump()
    if "ae" in results:
        updates["ae_res"] = results["ae"].model_dump()
    return updates


def merge_and_verify_node(state: ExtractionState) -> ExtractionState:
    baseline = StudyBaselineExtraction.model_validate(state["baseline_res"])
    endpoints = StudyEndpointsExtraction.model_validate(state["endpoints_res"])
    ae = StudyAEExtraction.model_validate(state["ae_res"]) if state.get("ae_res") else None

    cohorts = endpoints.cohorts
    if cohorts:
        safety_attached = False
        for cohort in cohorts:
            if not cohort.is_subgroup and "historical" not in cohort.arm_name.lower():
                cohort.covariates = baseline.covariates
                if ae and not safety_attached:
                    cohort.safety = ae.safety
                    safety_attached = True
    else:
        cohorts = [
            CohortRecord(
                arm_name=baseline.arm_name,
                population=baseline.population,
                covariates=baseline.covariates,
                safety=ae.safety if ae else None,
            )
        ]

    study = HarmonizedStudy(
        drug_name=baseline.drug_name,
        indication=baseline.indication,
        phase=baseline.phase,
        cohorts=cohorts,
    )

    warnings: list[str] = []
    primary = cohorts[0]
    if primary.covariates.n_enrolled is None:
        warnings.append("Baseline n_enrolled is null.")
    if primary.endpoints.orr_pct is None and primary.endpoints.cr_pct is None:
        warnings.append("Both ORR and CR are null.")
    if state.get("include_ae") and (not primary.safety or not primary.safety.events):
        warnings.append("AE extraction was requested but no adverse events were extracted.")
    if state.get("query") and "appendix" in state["markdown"].lower() and not endpoints.cohorts:
        warnings.append("No cohorts matched query; data may be in the supplementary appendix.")

    return {"study": study.model_dump(), "warnings": warnings}


def human_review_node(state: ExtractionState) -> Command[Literal["extract", "__end__"]]:
    decision = interrupt(
        {
            "study": state["study"],
            "warnings": state.get("warnings", []),
        }
    )

    if decision.get("approved", False):
        return Command(goto=END, update={"approved": True})

    return Command(
        goto="extract",
        update={
            "approved": False,
            "user_feedback": decision.get("feedback"),
            "retry_targets": decision.get("retry_targets", ["baseline", "endpoints"]),
            "max_chunks": state.get("max_chunks", 5) + 2,
        },
    )


def build_extraction_graph():
    builder = StateGraph(ExtractionState)
    builder.add_node("extract", extract_node)
    builder.add_node("merge_and_verify", merge_and_verify_node)
    builder.add_node("human_review", human_review_node)

    builder.add_edge(START, "extract")
    builder.add_edge("extract", "merge_and_verify")
    builder.add_edge("merge_and_verify", "human_review")
    return builder.compile(checkpointer=MemorySaver())


extraction_graph = build_extraction_graph()