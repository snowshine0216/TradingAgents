"""Shared helpers for invoking an agent with structured output and a graceful fallback.

The Portfolio Manager, Trader, and Research Manager all follow the same
canonical pattern:

1. At agent creation, wrap the LLM with ``with_structured_output(Schema)``
   so the model returns a typed Pydantic instance. If the provider does
   not support structured output (rare; mostly older Ollama models), the
   wrap is skipped and the agent uses free-text generation instead.
2. At invocation, run the structured call and render the result back to
   markdown. If the structured call itself fails for any reason
   (malformed JSON from a weak model, transient provider issue), fall
   back to a plain ``llm.invoke`` so the pipeline never blocks.

Centralising the pattern here keeps the agent factories small and ensures
all three agents log the same warnings when fallback fires.

``structured_ref`` is a single-element list (mutable holder) so that
``invoke_structured_or_freetext`` can permanently disable the structured
path when the provider signals that tool_choice is unsupported (HTTP 400).
This prevents repeated failed API calls across multiple invocations of the
same agent node.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, List, Optional, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def bind_structured(llm: Any, schema: type[T], agent_name: str) -> Optional[Any]:
    """Return ``llm.with_structured_output(schema)`` or ``None`` if unsupported.

    Logs a warning when the binding fails so the user understands the agent
    will use free-text generation for every call instead of one-shot fallback.
    """
    try:
        return llm.with_structured_output(schema)
    except (NotImplementedError, AttributeError) as exc:
        logger.warning(
            "%s: provider does not support with_structured_output (%s); "
            "falling back to free-text generation",
            agent_name, exc,
        )
        return None


def _is_tool_choice_error(exc: Exception) -> bool:
    """Return True when the exception indicates tool_choice is permanently unsupported.

    DeepSeek reasoner and some other inference providers reject requests that
    include a tool_choice parameter with HTTP 400.  Detecting this error lets
    ``invoke_structured_or_freetext`` permanently disable the structured path
    so subsequent calls go straight to free-text without wasting an API round-trip.
    """
    msg = str(exc).lower()
    return "tool_choice" in msg and "not support" in msg


def invoke_structured_or_freetext(
    structured_ref: List[Optional[Any]],
    plain_llm: Any,
    prompt: Any,
    render: Callable[[T], str],
    agent_name: str,
) -> str:
    """Run the structured call and render to markdown; fall back to free-text on any failure.

    ``structured_ref`` is a single-element mutable list ``[Optional[Any]]``
    produced by wrapping the return value of ``bind_structured`` in a list::

        _structured = [bind_structured(llm, Schema, "Agent")]

    Using a list lets this function permanently disable the structured path
    (by setting ``structured_ref[0] = None``) when the provider signals that
    tool_choice is unsupported.  Subsequent invocations of the same agent node
    then skip the structured call entirely instead of making a doomed API call.

    ``prompt`` is whatever the underlying LLM accepts (a string for chat
    invocations, a list of message dicts for chat models that take that
    shape). The same value is forwarded to the free-text path so the
    fallback sees the same input the structured call did.
    """
    if structured_ref[0] is not None:
        try:
            result = structured_ref[0].invoke(prompt)
            return render(result)
        except Exception as exc:
            logger.warning(
                "%s: structured-output invocation failed (%s); retrying once as free text",
                agent_name, exc,
            )
            if _is_tool_choice_error(exc):
                logger.info(
                    "%s: tool_choice is permanently unsupported by this model; "
                    "disabling structured output for all future calls",
                    agent_name,
                )
                structured_ref[0] = None

    response = plain_llm.invoke(prompt)
    return response.content
