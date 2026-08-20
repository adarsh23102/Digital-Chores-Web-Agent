"""
State Extraction Module.
Parses the Playwright accessibility tree into a lightweight, LLM-friendly
representation with rich element metadata, state diffing, and smart truncation.
"""
import difflib
import hashlib
import logging
from typing import Dict, Any, List, Tuple, Optional

from config import MAX_STATE_CHARS

logger = logging.getLogger(__name__)


class AccessibilityStateExtractor:
    """
    Parses the raw accessibility tree and converts it into a concise,
    unambiguous string representation that the LLM can reason about.
    """

    def __init__(self):
        self.element_id_counter: int = 0
        self.id_to_locator_map: Dict[str, Dict[str, Any]] = {}
        self._previous_state: Optional[str] = None

        # Roles that get an interactive ID — the LLM can target these
        self.actionable_roles = {
            "button", "link", "textbox", "combobox", "searchbox",
            "checkbox", "radio", "menuitem", "tab", "slider",
            "switch", "option", "spinbutton",
        }
        # Roles included for semantic context (no ID)
        self.semantic_roles = {
            "heading", "paragraph", "text", "img", "list",
            "listitem", "alert", "status", "navigation", "main", "banner",
        }

    # ────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────

    def extract_state(
        self, raw_tree: Dict[str, Any]
    ) -> Tuple[str, Dict[str, Dict[str, Any]]]:
        """
        Parse the raw tree and return:
          1. A lightweight state string for the LLM.
          2. A dict mapping lightweight IDs → element metadata for locator resolution.
        """
        self.element_id_counter = 0
        self.id_to_locator_map = {}

        # Handle the fallback snapshot format from page.accessibility.snapshot()
        if raw_tree.get("fallback"):
            return self._extract_from_fallback(raw_tree.get("snapshot", {}))

        parsed_elements = self._flatten_and_filter(raw_tree)
        state_lines: List[str] = []

        for el in parsed_elements:
            role = el.get("role", "unknown")
            name = el.get("name", "")
            uid = el.get("uid", "")

            parts: List[str] = []
            if uid:
                parts.append(f"[{uid}]")
            parts.append(role)
            if name:
                parts.append(f'"{name}"')

            # Append rich inline metadata
            meta: List[str] = []
            if el.get("value"):
                meta.append(f'value="{el["value"]}"')
            if el.get("checked") is not None:
                meta.append(f'checked={el["checked"]}')
            if el.get("disabled"):
                meta.append("disabled")
            if el.get("required"):
                meta.append("required")
            if meta:
                parts.append(f'({", ".join(meta)})')

            state_lines.append(" ".join(parts))

        state_string = "\n".join(state_lines)
        state_string = self._truncate_state(state_string)
        return state_string, self.id_to_locator_map

    def compute_diff(
        self, old_state: Optional[str], new_state: str
    ) -> Optional[str]:
        """
        Compute a unified diff between the previous and current state.
        Returns only the +/- change lines (max 30), or None if no change.
        """
        if old_state is None:
            return None

        diff = list(
            difflib.unified_diff(
                old_state.splitlines(),
                new_state.splitlines(),
                fromfile="previous_state",
                tofile="current_state",
                lineterm="",
            )
        )
        if not diff:
            return None

        # Keep only change lines, skip the --- / +++ headers
        changes = [
            line for line in diff
            if (line.startswith("+") or line.startswith("-"))
            and not line.startswith("---")
            and not line.startswith("+++")
        ]
        if not changes:
            return None
        return "\n".join(changes[:30])

    def get_state_hash(self, state_string: str) -> str:
        """Fast hash for stuck detection (comparing consecutive states)."""
        return hashlib.md5(state_string.encode()).hexdigest()

    def save_previous_state(self, state_string: str) -> None:
        """Store the current state so we can diff against it next step."""
        self._previous_state = state_string

    def get_previous_state(self) -> Optional[str]:
        """Retrieve the previously stored state."""
        return self._previous_state

    # ────────────────────────────────────────
    # CDP Tree Parsing
    # ────────────────────────────────────────

    def _flatten_and_filter(
        self, raw_tree: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Flatten the CDP AX tree, keeping only actionable and semantic nodes."""
        elements: List[Dict[str, Any]] = []
        nodes = raw_tree.get("nodes", [])

        for node in nodes:
            if node.get("ignored", False):
                continue

            role_obj = node.get("role", {})
            role = role_obj.get("value", "") if isinstance(role_obj, dict) else ""

            # Skip noise roles unless they have a meaningful name
            if role in ("none", "generic", "InlineTextBox", "LineBreak"):
                continue

            name_obj = node.get("name", {})
            name = name_obj.get("value", "") if isinstance(name_obj, dict) else ""

            is_actionable = role in self.actionable_roles
            is_semantic = role in self.semantic_roles and bool(name)

            if not (is_actionable or is_semantic):
                continue

            el_data: Dict[str, Any] = {"role": role, "name": name}

            # Extract rich metadata from CDP properties
            for prop in node.get("properties", []):
                prop_name = prop.get("name", "")
                prop_value = prop.get("value", {})
                actual = (
                    prop_value.get("value")
                    if isinstance(prop_value, dict)
                    else prop_value
                )

                if prop_name == "checked":
                    el_data["checked"] = actual
                elif prop_name == "disabled":
                    el_data["disabled"] = actual
                elif prop_name == "required":
                    el_data["required"] = actual
                elif prop_name == "description" and actual:
                    el_data["description"] = actual

            # Extract the element's current value (for textboxes, etc.)
            value_obj = node.get("value", {})
            if isinstance(value_obj, dict) and value_obj.get("value"):
                el_data["value"] = value_obj["value"]

            # Assign an interactive ID to actionable elements
            if is_actionable:
                self.element_id_counter += 1
                uid = f"#{self.element_id_counter}"
                el_data["uid"] = uid
                self.id_to_locator_map[uid] = {
                    "role": role,
                    "name": name,
                    "value": el_data.get("value"),
                    "checked": el_data.get("checked"),
                    "disabled": el_data.get("disabled"),
                }

            elements.append(el_data)

        return elements

    # ────────────────────────────────────────
    # Fallback Snapshot Parsing
    # ────────────────────────────────────────

    def _extract_from_fallback(
        self, snapshot: Dict[str, Any]
    ) -> Tuple[str, Dict[str, Dict[str, Any]]]:
        """Parse the page.accessibility.snapshot() hierarchical format."""
        if not snapshot:
            return "(empty page)", {}

        elements: List[Dict[str, Any]] = []
        self._walk_snapshot(snapshot, elements)

        lines: List[str] = []
        for el in elements:
            parts: List[str] = []
            uid = el.get("uid", "")
            if uid:
                parts.append(f"[{uid}]")
            parts.append(el.get("role", "unknown"))
            name = el.get("name", "")
            if name:
                parts.append(f'"{name}"')
            lines.append(" ".join(parts))

        return "\n".join(lines), self.id_to_locator_map

    def _walk_snapshot(
        self, node: Dict[str, Any], elements: List[Dict[str, Any]]
    ) -> None:
        """Recursively walk a snapshot tree."""
        role = node.get("role", "")
        name = node.get("name", "")

        is_actionable = role in self.actionable_roles
        is_semantic = role in self.semantic_roles and bool(name)

        if is_actionable or is_semantic:
            el_data: Dict[str, Any] = {"role": role, "name": name}
            if is_actionable:
                self.element_id_counter += 1
                uid = f"#{self.element_id_counter}"
                el_data["uid"] = uid
                self.id_to_locator_map[uid] = {"role": role, "name": name}
            elements.append(el_data)

        for child in node.get("children", []):
            self._walk_snapshot(child, elements)

    # ────────────────────────────────────────
    # Truncation
    # ────────────────────────────────────────

    def _truncate_state(self, state_string: str) -> str:
        """
        If the state exceeds MAX_STATE_CHARS, keep all actionable elements
        and up to 5 headings, dropping the rest with a summary marker.
        """
        if len(state_string) <= MAX_STATE_CHARS:
            return state_string

        logger.debug(
            "State is %d chars (limit %d). Truncating.",
            len(state_string), MAX_STATE_CHARS,
        )

        actionable_lines: List[str] = []
        heading_lines: List[str] = []
        omitted_count = 0

        for line in state_string.split("\n"):
            if line.startswith("[#"):
                actionable_lines.append(line)
            elif "heading" in line.lower() and len(heading_lines) < 5:
                heading_lines.append(line)
            else:
                omitted_count += 1

        result = "\n".join(actionable_lines + heading_lines)
        if omitted_count > 0:
            result += f"\n[... {omitted_count} more semantic elements omitted ...]"
        return result
