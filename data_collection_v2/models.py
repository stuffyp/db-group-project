"""
Pydantic schemas and factory functions for the data_collection_v2 pipeline.

Schemas are passed as input_schema / output_schema when instantiating
LLMConvertBonded and LLMFilter. Each Field(description=...) string is
injected directly into the LLM prompt, so descriptions are precise instructions.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pydantic import BaseModel, Field, create_model

from palimpzest.core.elements.filters import Filter
from palimpzest.core.lib.schemas import union_schemas


# ── Input schema (shared across all operator calls) ───────────────────────────

class DocumentInput(BaseModel):
    title: str = Field(description="The title of the document")
    text: str = Field(description="The full text of the document")


# ── Output schema factory for LLMConvertBonded ────────────────────────────────

def make_answer_schema(question: str) -> type[BaseModel]:
    """
    Return a Pydantic BaseModel with a single 'answer' field whose description
    embeds the question string verbatim.

    The field description is what the LLM sees as its extraction instruction.
    """
    return create_model(
        "AnswerOutput",
        answer=(str | None, Field(default=None, description=f"Answer the following question with the provided document if possible (respond with only the answer, no preamble), otherwise respond with None type: {question}")),
    )


def make_convert_output_schema(question: str) -> type[BaseModel]:
    """
    Return the full output schema for LLMConvertBonded:
        union_schemas([DocumentInput, AnswerOutput])

    This gives generated_fields = ["answer"] since "answer" is not in DocumentInput.
    """
    return union_schemas([DocumentInput, make_answer_schema(question)])


# ── Filter factory for LLMFilter ──────────────────────────────────────────────

def make_filter(question: str) -> Filter:
    """
    Return a Filter object whose condition asks whether the question is
    answerable from the document.

    For LLMFilter, input_schema == output_schema == DocumentInput (no new fields).
    """
    return Filter(
        filter_condition=(
            f"It is possible to answer the following question with the provided document: {question}"
        )
    )
