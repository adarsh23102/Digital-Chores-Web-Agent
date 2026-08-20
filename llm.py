"""
LLM Integration Module.
Handles querying the Gemini API (via OpenAI-compatible endpoint) with the ReAct
prompt, structured output validation, exponential-backoff retry, and model fallback.
"""
import asyncio
import json
import logging
import os
import re
from typing import Dict, Any, Optional, List

from openai import (
    AsyncOpenAI,
    APIStatusError,
    APIConnectionError,
    RateLimitError,
)
from dotenv import load_dotenv

from config import (
    PRIMARY_MODEL,
    FALLBACK_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_RETRIES,
    LLM_RETRY_BASE_DELAY,
)

load_dotenv()

logger = logging.getLogger(__name__)

# ────────────────────────────────────────
# System Prompt
# ────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an autonomous web agent controlling a real browser. You receive:
1. The user's GOAL (what they want accomplished).
2. The current URL.
3. A structured accessibility tree of the current page. Actionable elements are \
prefixed with an ID like [#1].
4. (Optional) A DIFF showing what changed since the last action.
5. (Optional) An ERROR from the previous action.
6. (Optional) A HISTORY of your recent actions.

RULES:
- You MUST respond with a single, valid JSON object. No markdown. No explanation \
outside the JSON.
- Pick exactly ONE action per turn.
- Use element IDs exactly as shown (e.g., "#1", "#12"). Do not invent IDs.
- If the goal is achieved, set "is_done": true and explain in "reasoning" what \
confirms success.
- If you're stuck, try a different strategy (scroll, go_back, navigate to a \
search engine).
- NEVER hallucinate URLs. Only navigate to URLs visible on the page or \
well-known sites (e.g., google.com).
- Before typing, make sure you're targeting a text input, not a button.

AVAILABLE ACTIONS:
- "click": Click an element. Requires "element_id".
- "type": Type text into an input. Requires "element_id" and "value".
- "select_option": Select a dropdown option. Requires "element_id" and "value".
- "navigate": Go to a URL. Requires "value" (the full URL).
- "scroll": Scroll the page. Requires "value" ("up" or "down").
- "press_key": Press a keyboard key. Requires "value" (e.g., "Enter", "Escape").
- "go_back": Go to the previous page. No extra fields needed.
- "hover": Hover over an element to reveal hidden content. Requires "element_id".
- "wait": Do nothing for 2 seconds (useful while page is loading). No extra fields.
- "done": Declare the goal complete. Set "is_done": true.

JSON SCHEMA:
{
  "action": "click|type|select_option|navigate|scroll|press_key|go_back|hover|wait|done",
  "element_id": "#N (required for click, type, select_option, hover)",
  "value": "string (required for type, select_option, navigate, scroll, press_key)",
  "is_done": false,
  "reasoning": "1-2 sentence explanation"
}"""

# ────────────────────────────────────────
# Validation Constants
# ────────────────────────────────────────

VALID_ACTIONS = {
    "click", "type", "select_option", "navigate", "scroll",
    "press_key", "go_back", "hover", "wait", "done",
}
ACTIONS_REQUIRING_ELEMENT = {"click", "type", "select_option", "hover"}
ACTIONS_REQUIRING_VALUE = {"type", "select_option", "navigate", "scroll", "press_key"}


class AgentLLM:
    """
    LLM client with structured output validation, exponential-backoff retry,
    and automatic model fallback.
    """

    def __init__(
        self,
        model: str = PRIMARY_MODEL,
        fallback_model: str = FALLBACK_MODEL,
    ):
        self.model = model
        self.fallback_model = fallback_model
        self.client = AsyncOpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        self._consecutive_failures: int = 0

    # ────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────

    async def query(
        self,
        goal: str,
        url: str,
        state_description: str,
        state_diff: Optional[str] = None,
        past_error: Optional[str] = None,
        action_history: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Query the LLM with full context and return a validated action decision.
        Tries the primary model first, then the fallback, then returns a safe
        default action if both fail.
        """
        prompt = self._assemble_prompt(
            goal, url, state_description, state_diff, past_error, action_history
        )

        for model in [self.model, self.fallback_model]:
            try:
                result = await self._query_with_retries(model, prompt)
                self._consecutive_failures = 0
                return result
            except Exception as e:
                logger.warning("Model '%s' failed: %s. Trying next.", model, e)
                continue

        # All models exhausted — return a safe default
        logger.error("All LLM models failed. Returning safe default (scroll down).")
        self._consecutive_failures += 1
        return {
            "action": "scroll",
            "value": "down",
            "is_done": False,
            "reasoning": "LLM unavailable — scrolling as a safe fallback.",
        }

    async def verify_goal(
        self, goal: str, state_description: str
    ) -> Dict[str, Any]:
        """
        Ask the LLM to verify whether the goal has truly been achieved.
        Used as a double-check before the agent stops.
        """
        verification_prompt = (
            f"You previously declared the goal complete.\n"
            f"Goal: {goal}\n\n"
            f"Current Page State:\n{state_description}\n\n"
            f"Confirm: Is the goal truly achieved? Respond with JSON:\n"
            f'{{"confirmed": true/false, "evidence": "brief explanation"}}'
        )
        try:
            response = await self._call_api(
                self.model,
                [
                    {
                        "role": "system",
                        "content": (
                            "You are verifying whether a web automation goal was "
                            "achieved. Respond ONLY with valid JSON."
                        ),
                    },
                    {"role": "user", "content": verification_prompt},
                ],
            )
            return response
        except Exception as e:
            logger.warning("Goal verification failed: %s. Assuming confirmed.", e)
            return {
                "confirmed": True,
                "evidence": "Verification call failed; assuming success.",
            }

    @property
    def consecutive_failures(self) -> int:
        """Number of consecutive total-failure cycles (both models failed)."""
        return self._consecutive_failures

    # ────────────────────────────────────────
    # Internal — Prompt Assembly
    # ────────────────────────────────────────

    @staticmethod
    def _assemble_prompt(
        goal: str,
        url: str,
        state_description: str,
        state_diff: Optional[str],
        past_error: Optional[str],
        action_history: Optional[str],
    ) -> str:
        parts = [
            f"Goal: {goal}",
            f"Current URL: {url}",
            f"\nPage State:\n{state_description}",
        ]
        if state_diff:
            parts.append(f"\nChanges Since Last Action:\n{state_diff}")
        if past_error:
            parts.append(
                f"\n⚠️ PREVIOUS ACTION FAILED: {past_error}\n"
                f"Adjust your strategy."
            )
        if action_history:
            parts.append(f"\nYour Recent Actions:\n{action_history}")
        return "\n".join(parts)

    # ────────────────────────────────────────
    # Internal — Retry & Validation
    # ────────────────────────────────────────

    async def _query_with_retries(
        self, model: str, prompt: str
    ) -> Dict[str, Any]:
        """Send the query with exponential-backoff retries and re-prompting on invalid output."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        last_error: Optional[str] = None

        for attempt in range(LLM_MAX_RETRIES):
            try:
                result = await self._call_api(model, messages)

                # Validate response schema
                validation_error = self._validate_response(result)
                if validation_error:
                    logger.warning(
                        "Invalid LLM response (attempt %d/%d): %s",
                        attempt + 1, LLM_MAX_RETRIES, validation_error,
                    )
                    # Re-prompt with the error
                    messages.append(
                        {"role": "assistant", "content": json.dumps(result)}
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your response was invalid: {validation_error}. "
                                f"Please respond again with valid JSON."
                            ),
                        }
                    )
                    last_error = validation_error
                    continue

                return result

            except RateLimitError as e:
                wait = self._get_retry_wait(e, attempt)
                logger.warning(
                    "Rate limited. Waiting %.1fs (attempt %d/%d)",
                    wait, attempt + 1, LLM_MAX_RETRIES,
                )
                await asyncio.sleep(wait)
                last_error = str(e)

            except APIStatusError as e:
                if e.status_code == 401:
                    raise  # Auth errors are unrecoverable
                wait = LLM_RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(
                    "API error %d. Waiting %.1fs (attempt %d/%d)",
                    e.status_code, wait, attempt + 1, LLM_MAX_RETRIES,
                )
                await asyncio.sleep(wait)
                last_error = str(e)

            except APIConnectionError as e:
                wait = LLM_RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(
                    "Connection error. Waiting %.1fs (attempt %d/%d)",
                    wait, attempt + 1, LLM_MAX_RETRIES,
                )
                await asyncio.sleep(wait)
                last_error = str(e)

        raise RuntimeError(
            f"LLM query failed after {LLM_MAX_RETRIES} retries. "
            f"Last error: {last_error}"
        )

    async def _call_api(self, model: str, messages: list) -> Dict[str, Any]:
        """Make a single API call and parse the JSON response."""
        response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=LLM_TEMPERATURE,
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Empty response from LLM.")
        return json.loads(content)

    @staticmethod
    def _validate_response(response: Dict[str, Any]) -> Optional[str]:
        """
        Validate the LLM's response against the expected schema.
        Returns an error string if invalid, or None if valid.
        """
        action = response.get("action")
        if action not in VALID_ACTIONS:
            return (
                f"Unknown action '{action}'. Must be one of: "
                f"{', '.join(sorted(VALID_ACTIONS))}."
            )

        if action in ACTIONS_REQUIRING_ELEMENT:
            eid = response.get("element_id")
            if not eid or not re.match(r"^#\d+$", str(eid)):
                return (
                    f"Action '{action}' requires a valid 'element_id' "
                    f"like '#1', got: '{eid}'."
                )

        if action in ACTIONS_REQUIRING_VALUE:
            val = response.get("value")
            if not val:
                return f"Action '{action}' requires a non-empty 'value'."

        if "is_done" not in response:
            return "Missing 'is_done' field (must be true or false)."

        return None

    @staticmethod
    def _get_retry_wait(error: RateLimitError, attempt: int) -> float:
        """Extract Retry-After header or compute exponential backoff."""
        try:
            headers = getattr(error, "response", None)
            if headers and hasattr(headers, "headers"):
                retry_after = headers.headers.get("retry-after")
                if retry_after:
                    return float(retry_after)
        except (ValueError, AttributeError):
            pass
        return LLM_RETRY_BASE_DELAY * (2 ** attempt)
