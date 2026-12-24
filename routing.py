"""Routing policy shared by graph execution and offline tests."""

from typing import Any, Literal, Mapping

import config


def should_continue(state: Mapping[str, Any]) -> Literal["end", "continue"]:
    """Stop on sufficient confidence or the configured round limit."""
    if state.get("debate_round", 0) >= config.MAX_DEBATE_ROUNDS:
        return "end"
    if state.get("confidence_score", 0) >= config.CONFIDENCE_THRESHOLD:
        return "end"
    return "continue"
