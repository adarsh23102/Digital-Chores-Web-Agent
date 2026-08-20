"""
Memory & History Module.
Provides short-term action history, URL visit tracking, loop detection,
and stuck detection to prevent the agent from repeating failed strategies.
"""
import logging
from typing import Dict, Any, List, Optional
from collections import Counter, deque

from config import (
    ACTION_HISTORY_LENGTH,
    MAX_URL_REVISITS,
    LOOP_DETECTION_WINDOW,
    LOOP_DETECTION_THRESHOLD,
    STUCK_DETECTION_WINDOW,
)

logger = logging.getLogger(__name__)


class ActionHistory:
    """Rolling history of the last N actions taken by the agent."""

    def __init__(self, max_length: int = ACTION_HISTORY_LENGTH):
        self.max_length = max_length
        self._history: deque = deque(maxlen=max_length)

    def add(self, step: int, action: str, element: str, result: str) -> None:
        """Record an action and its result."""
        self._history.append({
            "step": step,
            "action": action,
            "element": element,
            "result": result,
        })

    def get_history_string(self) -> str:
        """Format the action history as a human-readable string for the LLM."""
        if not self._history:
            return ""
        lines = []
        for entry in self._history:
            is_success = "success" in entry["result"].lower() and "fail" not in entry["result"].lower()
            status = "→ success" if is_success else f"→ FAILED: {entry['result']}"
            lines.append(
                f"Step {entry['step']}: {entry['action']} {entry['element']} {status}"
            )
        return "\n".join(lines)

    def get_recent_actions(self, n: int = 6) -> List[Dict[str, Any]]:
        """Return the last n action entries."""
        return list(self._history)[-n:]

    def clear(self) -> None:
        """Clear all history."""
        self._history.clear()


class LoopDetector:
    """Detects when the agent is repeating the same action over and over."""

    def __init__(
        self,
        window: int = LOOP_DETECTION_WINDOW,
        threshold: int = LOOP_DETECTION_THRESHOLD,
    ):
        self.window = window
        self.threshold = threshold
        self._actions: deque = deque(maxlen=window)

    def record_action(
        self, action: str, element_id: Optional[str], value: Optional[str]
    ) -> None:
        """Record an action tuple for loop checking."""
        self._actions.append((action, element_id or "", value or ""))

    def check_loop(self) -> Optional[str]:
        """
        Check if any action tuple appears >= threshold times in the window.
        Returns a warning string if a loop is detected, otherwise None.
        """
        if len(self._actions) < self.threshold:
            return None

        recent = list(self._actions)
        counts = Counter(recent)
        for action_tuple, count in counts.items():
            if count >= self.threshold:
                action_str = f"{action_tuple[0]} {action_tuple[1]} '{action_tuple[2]}'".strip()
                warning = (
                    f"LOOP DETECTED: You have repeated the action "
                    f"'{action_str}' {count} times in the last "
                    f"{len(recent)} actions. Try something completely different."
                )
                logger.warning(warning)
                return warning
        return None


class StuckDetector:
    """Detects when the page state hasn't changed across consecutive steps."""

    def __init__(self, window: int = STUCK_DETECTION_WINDOW):
        self.window = window
        self._states: deque = deque(maxlen=window)

    def record_state(self, state_hash: str) -> None:
        """Record a hash of the current state."""
        self._states.append(state_hash)

    def check_stuck(self) -> Optional[str]:
        """
        Check if the state has been identical for the last `window` steps.
        Returns a warning string if stuck, otherwise None.
        """
        if len(self._states) < self.window:
            return None
        if len(set(self._states)) == 1:
            warning = (
                f"STUCK DETECTED: The page state has not changed for "
                f"{self.window} consecutive steps. Consider scrolling, "
                f"going back, or navigating elsewhere."
            )
            logger.warning(warning)
            return warning
        return None


class VisitedURLTracker:
    """Tracks URLs visited during the session to warn about excessive revisiting."""

    def __init__(self, max_revisits: int = MAX_URL_REVISITS):
        self.max_revisits = max_revisits
        self._visits: Dict[str, int] = {}

    def record_visit(self, url: str) -> None:
        """Record a URL visit."""
        normalized = self._normalize(url)
        self._visits[normalized] = self._visits.get(normalized, 0) + 1

    def check_revisit(self, url: str) -> Optional[str]:
        """
        Check if a URL has been visited too many times.
        Returns a warning string if so, otherwise None.
        """
        normalized = self._normalize(url)
        count = self._visits.get(normalized, 0)
        if count > self.max_revisits:
            warning = (
                f"You've visited this URL {count} times already. "
                f"Consider a different approach."
            )
            logger.warning(warning)
            return warning
        return None

    def get_visit_count(self, url: str) -> int:
        """Return how many times a URL has been visited."""
        return self._visits.get(self._normalize(url), 0)

    @staticmethod
    def _normalize(url: str) -> str:
        """Normalize URL by stripping fragments and trailing slashes."""
        return url.split("#")[0].rstrip("/")
