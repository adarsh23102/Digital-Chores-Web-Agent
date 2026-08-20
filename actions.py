"""
Action Registry Module.
Maps action names to handler functions and provides a unified execution
interface with locator resolution fallbacks and safety guardrails.
"""
import logging
from typing import Dict, Any, Callable, Awaitable, Tuple

from playwright.async_api import Page, Locator

from browser import BrowserController
from config import DANGEROUS_KEYWORDS

logger = logging.getLogger(__name__)


# ────────────────────────────────────────
# Safety & Utility Helpers
# ────────────────────────────────────────

def _check_dangerous_action(element_name: str, goal: str) -> bool:
    """
    Return True if clicking this element would be dangerous and the
    user's goal does NOT explicitly authorize it.
    """
    name_lower = element_name.lower()
    goal_lower = goal.lower()
    for keyword in DANGEROUS_KEYWORDS:
        if keyword in name_lower and keyword not in goal_lower:
            return True
    return False


def _mask_sensitive_value(element_name: str, value: str) -> str:
    """Mask values for password/PIN/CVV fields in log output."""
    sensitive = ["password", "pin", "cvv", "secret", "ssn", "credit card"]
    name_lower = element_name.lower()
    for keyword in sensitive:
        if keyword in name_lower:
            return "****"
    return value


async def _resolve_locator(
    page: Page,
    id_map: Dict[str, Dict[str, Any]],
    element_id: str,
) -> Tuple[Locator, Dict[str, Any]]:
    """
    Resolve a lightweight element_id (e.g. '#3') to a Playwright Locator.

    Fallback chain:
      1. page.get_by_role(role, name=name)
      2. page.get_by_text(name, exact=True)
      3. page.locator('[aria-label="name"]')
    """
    if element_id not in id_map:
        available = list(id_map.keys())[:10]
        raise ValueError(
            f"Element '{element_id}' not found in current state. "
            f"Available IDs: {available}"
        )

    target = id_map[element_id]
    role = target["role"]
    name = target["name"]

    # Strategy 1: get_by_role (best match)
    if name:
        locator = page.get_by_role(role, name=name).first
        try:
            if await locator.count() > 0:
                return locator, target
        except Exception:
            pass

        # Strategy 2: get_by_text
        try:
            locator = page.get_by_text(name, exact=True).first
            if await locator.count() > 0:
                logger.debug("Resolved '%s' via get_by_text fallback.", element_id)
                return locator, target
        except Exception:
            pass

        # Strategy 3: aria-label
        try:
            locator = page.locator(f'[aria-label="{name}"]').first
            if await locator.count() > 0:
                logger.debug("Resolved '%s' via aria-label fallback.", element_id)
                return locator, target
        except Exception:
            pass

    # Last resort — return the role-based locator and let the caller handle errors
    locator = (
        page.get_by_role(role, name=name).first
        if name
        else page.get_by_role(role).first
    )
    return locator, target


# ────────────────────────────────────────
# Action Handlers
# ────────────────────────────────────────

async def handle_click(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    element_id = decision["element_id"]
    locator, target = await _resolve_locator(page, id_map, element_id)
    desc = f'{element_id} {target["role"]} "{target["name"]}"'

    if _check_dangerous_action(target.get("name", ""), goal):
        return (
            f"BLOCKED: Refused to click dangerous element {desc}. "
            f"Goal does not authorize this action."
        )

    await controller.click(locator)
    return f"Clicked {desc}"


async def handle_type(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    element_id = decision["element_id"]
    value = decision.get("value", "")
    locator, target = await _resolve_locator(page, id_map, element_id)
    display_value = _mask_sensitive_value(target.get("name", ""), value)
    desc = f'{element_id} {target["role"]} "{target["name"]}"'

    await controller.type_text(locator, value)
    return f'Typed "{display_value}" into {desc}'


async def handle_select_option(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    element_id = decision["element_id"]
    value = decision.get("value", "")
    locator, target = await _resolve_locator(page, id_map, element_id)
    desc = f'{element_id} {target["role"]} "{target["name"]}"'

    await controller.select_option(locator, value)
    return f'Selected "{value}" in {desc}'


async def handle_navigate(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    url = decision.get("value", "")
    if not url:
        raise ValueError("Navigate action requires a 'value' URL.")
    if not url.startswith("http://") and not url.startswith("https://"):
        url = "https://" + url
    await controller.navigate(url)
    return f"Navigated to {url}"


async def handle_scroll(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    direction = decision.get("value", "down").lower()
    if direction not in ("up", "down"):
        direction = "down"
    await controller.scroll(direction)
    return f"Scrolled {direction}"


async def handle_press_key(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    key = decision.get("value", "Enter")
    await controller.press_key(key)
    return f'Pressed key "{key}"'


async def handle_go_back(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    await controller.go_back()
    return "Went back to previous page"


async def handle_hover(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    element_id = decision["element_id"]
    locator, target = await _resolve_locator(page, id_map, element_id)
    desc = f'{element_id} {target["role"]} "{target["name"]}"'
    await controller.hover(locator)
    return f"Hovered over {desc}"


async def handle_wait(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    await page.wait_for_timeout(2000)
    return "Waited 2 seconds"


async def handle_done(
    controller: BrowserController, page: Page,
    id_map: Dict, decision: Dict, goal: str,
) -> str:
    return "Agent declared goal complete"


# ────────────────────────────────────────
# Registry
# ────────────────────────────────────────

ACTION_REGISTRY: Dict[str, Callable[..., Awaitable[str]]] = {
    "click":         handle_click,
    "type":          handle_type,
    "select_option": handle_select_option,
    "navigate":      handle_navigate,
    "scroll":        handle_scroll,
    "press_key":     handle_press_key,
    "go_back":       handle_go_back,
    "hover":         handle_hover,
    "wait":          handle_wait,
    "done":          handle_done,
}


async def execute_action(
    decision: Dict[str, Any],
    controller: BrowserController,
    page: Page,
    id_map: Dict[str, Dict[str, Any]],
    goal: str,
) -> str:
    """
    Execute an action from the LLM's decision via the registry.
    Returns a human-readable result string (success or error description).
    """
    action = decision.get("action", "")
    handler = ACTION_REGISTRY.get(action)

    if handler is None:
        raise ValueError(
            f"Unknown action: '{action}'. "
            f"Available: {list(ACTION_REGISTRY.keys())}"
        )

    return await handler(controller, page, id_map, decision, goal)
