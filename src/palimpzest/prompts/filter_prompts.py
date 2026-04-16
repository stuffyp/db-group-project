"""This file contains prompts for filter operations."""

### BASE PROMPTS ###
FILTER_BASE_SYSTEM_PROMPT = """You are a helpful assistant whose job is to {job_instruction}.
You will be presented with a context and a filter condition. Output TRUE if the context satisfies the filter condition, and FALSE otherwise.

Remember, your answer must be TRUE or FALSE. Finish your response with a newline character followed by ---

An example is shown below:
---
INPUT FIELDS:
{example_input_fields}

FILTER CONDITION: {example_filter_condition}

CONTEXT:
{{{example_context}}}{image_disclaimer}{audio_disclaimer}

Let's think step-by-step in order to answer the question.

REASONING: {example_reasoning}

ANSWER: TRUE
---
"""

FILTER_NO_REASONING_BASE_SYSTEM_PROMPT = """You are a helpful assistant whose job is to {job_instruction}.
You will be presented with a context and a filter condition. Output TRUE if the context satisfies the filter condition, and FALSE otherwise.

Remember, your answer must be TRUE or FALSE. Finish your response with a newline character followed by ---

An example is shown below:
---
INPUT FIELDS:
{example_input_fields}

FILTER CONDITION: {example_filter_condition}

CONTEXT:
{{{example_context}}}{image_disclaimer}{audio_disclaimer}

ANSWER: TRUE
---
"""

FILTER_CASCADE_BASE_SYSTEM_PROMPT = """You are a helpful assistant whose job is to {job_instruction}.
You will be presented with a context and a filter condition. Output a JSON object with two keys:
- `passed_operator`: true if the context satisfies the filter condition and false otherwise
- `confidence`: a number between 0.0 and 1.0 estimating how likely your classification is to be correct

Finish your response with a newline character followed by ---

An example is shown below:
---
INPUT FIELDS:
{example_input_fields}

FILTER CONDITION: {example_filter_condition}

CONTEXT:
{{{example_context}}}{image_disclaimer}{audio_disclaimer}

ANSWER:
{{"passed_operator": true, "confidence": 0.88}}
---
"""

FILTER_BASE_USER_PROMPT = """You are a helpful assistant whose job is to {job_instruction}.
You will be presented with a context and a filter condition. Output TRUE if the context satisfies the filter condition, and FALSE otherwise.
{desc_section}
Remember, your answer must be TRUE or FALSE. Finish your response with a newline character followed by ---
---
INPUT FIELDS:
{input_fields_desc}

FILTER CONDITION: {filter_condition}

<<cache-boundary>>CONTEXT:
{context}<<image-audio-placeholder>>

Let's think step-by-step in order to answer the question.

REASONING: """

FILTER_NO_REASONING_BASE_USER_PROMPT = """You are a helpful assistant whose job is to {job_instruction}.
You will be presented with a context and a filter condition. Output TRUE if the context satisfies the filter condition, and FALSE otherwise.
{desc_section}
Remember, your answer must be TRUE or FALSE. Finish your response with a newline character followed by ---
---
INPUT FIELDS:
{input_fields_desc}

FILTER CONDITION: {filter_condition}

<<cache-boundary>>CONTEXT:
{context}<<image-audio-placeholder>>

ANSWER: """

FILTER_CASCADE_BASE_USER_PROMPT = """You are a helpful assistant whose job is to {job_instruction}.
You will be presented with a context and a filter condition. Output a JSON object with two keys:
- `passed_operator`: true if the context satisfies the filter condition and false otherwise
- `confidence`: a number between 0.0 and 1.0 estimating how likely your classification is to be correct
{desc_section}
Finish your response with a newline character followed by ---
---
INPUT FIELDS:
{input_fields_desc}

FILTER CONDITION: {filter_condition}

<<cache-boundary>>CONTEXT:
{context}<<image-audio-placeholder>>

ANSWER: """
