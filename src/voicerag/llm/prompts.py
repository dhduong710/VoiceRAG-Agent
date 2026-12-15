"""Build single-turn General Q&A messages; no history or evidence in Step 2."""
from voicerag.llm.prompt_templates.general import BASELINE_V1, GENERAL_V2

DEFAULT_PROFILE = "baseline_v1"

PROMPTS = {"baseline_v1": BASELINE_V1, "general_v2": GENERAL_V2}


def build_general_prompt(query: str, profile: str = DEFAULT_PROFILE) -> list[dict[str, str]]:
    if profile not in PROMPTS:
        raise ValueError(f"Unknown prompt profile: {profile}")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Question must not be empty")
    # Keep user input separate from system instructions, unchanged.
    return [{"role": "system", "content": PROMPTS[profile]},
            {"role": "user", "content": query}]
