import asyncio
import textwrap

import langextract as lx

from app.config import Settings
from app.schemas import CharInterval, ChunkType, GroundedExtraction


def _get_prompt_and_examples(chunk_type: ChunkType) -> tuple[str, list[lx.data.ExampleData]]:
    """Select prompt instructions and few-shot examples based on the routed chunk type."""
    if chunk_type == "endpoints":
        prompt = textwrap.dedent("""\
            Extract primary and secondary clinical endpoints in order of appearance.
            Use exact verbatim text from the source. Do not paraphrase.
            Attach quantitative values, units, treatment arms, and confidence intervals as attributes.""")
        examples = [
            lx.data.ExampleData(
                text="Median progression-free survival was 28.8 months (95% CI, 22.4-37.9) with T-DXd versus 6.8 months with T-DM1.",
                extractions=[
                    lx.data.Extraction(
                        extraction_class="endpoint",
                        extraction_text="Median progression-free survival was 28.8 months (95% CI, 22.4-37.9) with T-DXd",
                        attributes={"metric": "mPFS", "value": 28.8, "unit": "months", "ci_95": "22.4-37.9", "arm": "T-DXd"},
                    ),
                    lx.data.Extraction(
                        extraction_class="endpoint",
                        extraction_text="6.8 months with T-DM1",
                        attributes={"metric": "mPFS", "value": 6.8, "unit": "months", "arm": "T-DM1"},
                    ),
                ],
            )
        ]
        return prompt, examples

    # Default / covariates / table
    prompt = textwrap.dedent("""\
        Extract baseline patient covariates, sample sizes, and clinical variables in order of appearance.
        Use exact verbatim text from the source. Do not paraphrase.
        Attach structured values, units, and treatment arm context as attributes.""")
    examples = [
        lx.data.ExampleData(
            text="A total of 524 patients were randomized (median age 54.3 years; ECOG PS 0 in 61.2%).",
            extractions=[
                lx.data.Extraction(
                    extraction_class="sample_size",
                    extraction_text="524 patients",
                    attributes={"n": 524},
                ),
                lx.data.Extraction(
                    extraction_class="covariate",
                    extraction_text="median age 54.3 years",
                    attributes={"variable": "age", "stat": "median", "value": 54.3, "unit": "years"},
                ),
                lx.data.Extraction(
                    extraction_class="covariate",
                    extraction_text="ECOG PS 0 in 61.2%",
                    attributes={"variable": "ECOG PS 0", "value": 61.2, "unit": "%"},
                ),
            ],
        )
    ]
    return prompt, examples


def _run_langextract_sync(
    text: str,
    chunk_type: ChunkType,
    settings: Settings,
) -> list[GroundedExtraction]:
    prompt, examples = _get_prompt_and_examples(chunk_type)
    ollama_url = settings.llm_base_url.removesuffix("/v1").rstrip("/")

    result = lx.extract(
        text_or_documents=text,
        prompt_description=prompt,
        examples=examples,
        model_id=settings.model_name,
        model_url=ollama_url,
        fence_output=False,
        use_schema_constraints=False,
    )

    grounded: list[GroundedExtraction] = []
    for ext in result.extractions or []:
        # Keep only extractions that LangExtract grounded back to the input text
        interval = None
        if ext.char_interval is not None:
            interval = CharInterval(
                start_pos=ext.char_interval.start_pos,
                end_pos=ext.char_interval.end_pos,
            )
        grounded.append(
            GroundedExtraction(
                extraction_class=ext.extraction_class,
                extraction_text=ext.extraction_text,
                attributes=ext.attributes or {},
                char_interval=interval,
            )
        )
    return grounded


async def extract_chunk(
    text: str,
    chunk_type: ChunkType,
    settings: Settings,
) -> list[GroundedExtraction]:
    return await asyncio.to_thread(_run_langextract_sync, text, chunk_type, settings)