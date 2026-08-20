"""
Browser Control Module.
Handles Playwright interaction with fault tolerance, stealth browser fingerprinting,
Cloudflare challenge bypass, and robust action methods with fallback strategies.
"""
import os
import logging
from datetime import datetime
from typing import Dict, Any, Optional
from urllib.parse import urlparse

from playwright.async_api import Page, Locator, TimeoutError as PlaywrightTimeout

from config import (
    NAVIGATION_TIMEOUT,
    ACTION_TIMEOUT,
    WAIT_AFTER_ACTION,
    SAVE_DEBUG_SCREENSHOTS,
    DEBUG_DIR,
    BLOCKED_DOMAINS,
    CLOUDFLARE_CHALLENGE_TIMEOUT,
    CLOUDFLARE_INDICATORS,
)

logger = logging.getLogger(__name__)


class UnsafeURLError(Exception):
    """Raised when a URL is blocked by security policy."""


class StaleElementError(Exception):
    """Raised when an element is no longer attached to the DOM."""


class BrowserController:
    """
    Manages browser interaction with robust action methods, stealth,
    Cloudflare bypass, and fault tolerance at every layer.
    """

    def __init__(self, page: Page):
        self.page = page
        self._ensure_debug_dir()

    def _ensure_debug_dir(self) -> None:
        """Create the debug directory if it doesn't exist."""
        os.makedirs(DEBUG_DIR, exist_ok=True)

    # ────────────────────────────────────────
    # URL Security
    # ────────────────────────────────────────

    def _validate_url(self, url: str) -> None:
        """Block navigation to unsafe URL schemes or blocked domains."""
        parsed = urlparse(url)
        if parsed.scheme and parsed.scheme not in ("http", "https"):
            raise UnsafeURLError(
                f"Blocked URL scheme: '{parsed.scheme}'. Only http/https allowed."
            )
        hostname = parsed.hostname or ""
        for blocked in BLOCKED_DOMAINS:
            if blocked.startswith("*."):
                if hostname.endswith(blocked[1:]):
                    raise UnsafeURLError(f"Blocked domain: {hostname}")
            elif hostname == blocked:
                raise UnsafeURLError(f"Blocked domain: {hostname}")

    # ────────────────────────────────────────
    # Screenshot Helpers
    # ────────────────────────────────────────

    async def take_screenshot(self, path: Optional[str] = None) -> bytes:
        """Capture a viewport screenshot. Returns PNG bytes."""
        if path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = os.path.join(DEBUG_DIR, f"screenshot_{timestamp}.png")
        data = await self.page.screenshot(path=path, full_page=False)
        logger.debug("Screenshot saved to %s", path)
        return data

    async def _screenshot_on_failure(self, action_name: str) -> None:
        """Capture a screenshot when an action fails, for post-run debugging."""
        if not SAVE_DEBUG_SCREENSHOTS:
            return
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(DEBUG_DIR, f"error_{action_name}_{timestamp}.png")
            await self.page.screenshot(path=path)
            logger.info("Error screenshot saved: %s", path)
        except Exception:
            logger.debug("Failed to capture error screenshot.")

    # ────────────────────────────────────────
    # Page Metadata
    # ────────────────────────────────────────

    async def get_page_metadata(self) -> Dict[str, str]:
        """Return the current page URL and title."""
        try:
            title = await self.page.title()
        except Exception:
            title = ""
        return {"url": self.page.url, "title": title}

    # ────────────────────────────────────────
    # Cloudflare Challenge Handling
    # ────────────────────────────────────────

    async def handle_cloudflare_challenge(
        self, timeout: int = CLOUDFLARE_CHALLENGE_TIMEOUT
    ) -> bool:
        """
        Detect a Cloudflare Turnstile challenge page and wait for it to resolve.
        Returns True if a challenge was detected and resolved, False otherwise.
        """
        try:
            content = await self.page.text_content("body", timeout=3000) or ""
        except Exception:
            return False

        is_challenge = any(
            indicator.lower() in content.lower()
            for indicator in CLOUDFLARE_INDICATORS
        )
        if not is_challenge:
            return False

        logger.warning("☁️  Cloudflare challenge detected. Waiting for resolution...")
        try:
            await self.page.wait_for_function(
                """() => {
                    const body = document.body ? document.body.innerText : '';
                    return !body.includes('Verify you are human')
                        && !body.includes('Just a moment...')
                        && !body.includes('Checking your browser');
                }""",
                timeout=timeout,
            )
            await self.page.wait_for_load_state("domcontentloaded", timeout=10_000)
            logger.info("✅ Cloudflare challenge resolved.")
            return True
        except PlaywrightTimeout:
            logger.error(
                "❌ Cloudflare challenge did not resolve within %dms.", timeout
            )
            return False

    # ────────────────────────────────────────
    # Core Actions
    # ────────────────────────────────────────

    async def navigate(self, url: str) -> None:
        """
        Navigate to a URL with validation and fallback wait strategies.
        Also checks for Cloudflare challenges after navigation.
        """
        self._validate_url(url)
        logger.info("🌐 Navigating to %s", url)
        try:
            await self.page.goto(
                url, wait_until="domcontentloaded", timeout=NAVIGATION_TIMEOUT
            )
        except PlaywrightTimeout:
            logger.warning(
                "Navigation 'domcontentloaded' timed out. Falling back to 'commit'."
            )
            try:
                await self.page.goto(
                    url, wait_until="commit", timeout=NAVIGATION_TIMEOUT
                )
            except Exception:
                await self._screenshot_on_failure("navigate")
                raise
        except Exception:
            await self._screenshot_on_failure("navigate")
            raise

        # Check for Cloudflare after every navigation
        await self.handle_cloudflare_challenge()

    async def click(self, locator: Locator) -> None:
        """
        Click an element. Scrolls into view first, waits for visibility.
        Falls back to force-click if the normal click times out.
        """
        logger.info("🖱️  Clicking element")
        try:
            await locator.wait_for(state="visible", timeout=ACTION_TIMEOUT)
            await locator.scroll_into_view_if_needed(timeout=ACTION_TIMEOUT)
            await locator.click(timeout=ACTION_TIMEOUT)
        except PlaywrightTimeout:
            logger.warning("Click timed out normally, retrying with force=True")
            try:
                await locator.click(timeout=ACTION_TIMEOUT, force=True)
            except Exception as e:
                await self._screenshot_on_failure("click")
                self._raise_if_stale(e)
                raise
        except Exception as e:
            await self._screenshot_on_failure("click")
            self._raise_if_stale(e)
            raise

    async def type_text(
        self, locator: Locator, value: str, clear_first: bool = True
    ) -> None:
        """
        Type text into an input. Uses fill() first; falls back to
        select-all + type() if fill() raises.
        """
        logger.info("⌨️  Typing text into element")
        try:
            await locator.wait_for(state="visible", timeout=ACTION_TIMEOUT)
            await locator.scroll_into_view_if_needed(timeout=ACTION_TIMEOUT)

            if clear_first:
                try:
                    await locator.fill(value, timeout=ACTION_TIMEOUT)
                except Exception:
                    logger.debug("fill() failed, falling back to select-all + type()")
                    await locator.click(timeout=ACTION_TIMEOUT)
                    await self.page.keyboard.press("Control+a")
                    await locator.type(value, timeout=ACTION_TIMEOUT)
            else:
                await locator.click(timeout=ACTION_TIMEOUT)
                await locator.type(value, timeout=ACTION_TIMEOUT)
        except Exception as e:
            await self._screenshot_on_failure("type_text")
            self._raise_if_stale(e)
            raise

    async def select_option(self, locator: Locator, value: str) -> None:
        """Select a dropdown option by value, falling back to label."""
        logger.info("📋 Selecting option: %s", value)
        try:
            await locator.wait_for(state="visible", timeout=ACTION_TIMEOUT)
            try:
                await locator.select_option(value=value, timeout=ACTION_TIMEOUT)
            except Exception:
                logger.debug("select_option by value failed, trying by label")
                await locator.select_option(label=value, timeout=ACTION_TIMEOUT)
        except Exception as e:
            await self._screenshot_on_failure("select_option")
            raise

    async def scroll(self, direction: str = "down", amount: int = 3) -> None:
        """Scroll the page up or down."""
        delta = -300 * amount if direction == "up" else 300 * amount
        logger.info("📜 Scrolling %s", direction)
        await self.page.mouse.wheel(0, delta)
        await self.page.wait_for_timeout(WAIT_AFTER_ACTION)

    async def hover(self, locator: Locator) -> None:
        """Hover over an element to reveal tooltips or dropdowns."""
        logger.info("👆 Hovering over element")
        try:
            await locator.wait_for(state="visible", timeout=ACTION_TIMEOUT)
            await locator.scroll_into_view_if_needed(timeout=ACTION_TIMEOUT)
            await locator.hover(timeout=ACTION_TIMEOUT)
        except Exception as e:
            await self._screenshot_on_failure("hover")
            raise

    async def press_key(self, key: str) -> None:
        """Press a keyboard key (e.g., 'Enter', 'Escape', 'Tab')."""
        logger.info("⌨️  Pressing key: %s", key)
        await self.page.keyboard.press(key)
        await self.page.wait_for_timeout(WAIT_AFTER_ACTION)

    async def go_back(self) -> None:
        """Navigate back in browser history."""
        logger.info("⬅️  Going back")
        try:
            await self.page.go_back(
                wait_until="domcontentloaded", timeout=NAVIGATION_TIMEOUT
            )
        except PlaywrightTimeout:
            logger.warning("go_back 'domcontentloaded' timed out, trying 'commit'")
            await self.page.go_back(
                wait_until="commit", timeout=NAVIGATION_TIMEOUT
            )
        await self.handle_cloudflare_challenge()

    async def wait_for_navigation(self, timeout: int = 10_000) -> None:
        """Wait for a navigation event to complete."""
        logger.info("⏳ Waiting for navigation")
        try:
            await self.page.wait_for_load_state(
                "domcontentloaded", timeout=timeout
            )
        except PlaywrightTimeout:
            logger.warning("wait_for_navigation timed out after %dms", timeout)

    # ────────────────────────────────────────
    # Observation
    # ────────────────────────────────────────

    async def get_raw_accessibility_tree(self) -> Dict[str, Any]:
        """
        Retrieve the full accessibility tree via CDP.
        Falls back to page.accessibility.snapshot() on CDP failure.
        Returns {} on total failure.
        """
        logger.debug("Extracting accessibility tree via CDP")
        try:
            client = await self.page.context.new_cdp_session(self.page)
            tree = await client.send("Accessibility.getFullAXTree")
            await client.detach()
            return tree if tree else {}
        except Exception as e:
            logger.warning("CDP tree failed (%s). Trying snapshot fallback.", e)
            try:
                snapshot = await self.page.accessibility.snapshot()
                if snapshot:
                    return {"fallback": True, "snapshot": snapshot}
                return {}
            except Exception as e2:
                logger.error("All accessibility methods failed: %s", e2)
                return {}

    # ────────────────────────────────────────
    # Internal Helpers
    # ────────────────────────────────────────

    @staticmethod
    def _raise_if_stale(error: Exception) -> None:
        """Re-raise as StaleElementError if the element is detached."""
        msg = str(error).lower()
        if "not attached" in msg or "detached" in msg:
            raise StaleElementError(str(error)) from error
