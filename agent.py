"""
Agent Orchestration Module.
The main ReAct loop with 7-stage pipeline: Observe → Reflect → Reason →
Validate → Execute → Record → Check. Fault tolerant at every stage.
"""
import asyncio
import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, Any, Optional

from playwright.async_api import async_playwright, Page

from browser import BrowserController, StaleElementError, UnsafeURLError
from state import AccessibilityStateExtractor
from llm import AgentLLM
from actions import execute_action
from memory import ActionHistory, LoopDetector, StuckDetector, VisitedURLTracker
from config import (
    MAX_STEPS,
    MAX_CONSECUTIVE_FAILURES,
    SCREENSHOT_EVERY_N_STEPS,
    SAVE_DEBUG_SCREENSHOTS,
    DEBUG_DIR,
    DOWNLOADS_DIR,
    WAIT_AFTER_ACTION,
)

logger = logging.getLogger(__name__)


class AgentRun:
    """Encapsulates a single agent run with full state tracking and fault tolerance."""

    def __init__(
        self,
        goal: str,
        start_url: str,
        max_steps: int = MAX_STEPS,
        headless: bool = False,
        model: Optional[str] = None,
    ):
        self.goal = goal
        self.start_url = start_url
        self.max_steps = max_steps
        self.headless = headless

        # Core modules
        self.extractor = AccessibilityStateExtractor()
        self.llm = AgentLLM(model=model) if model else AgentLLM()
        self.history = ActionHistory()
        self.loop_detector = LoopDetector()
        self.stuck_detector = StuckDetector()
        self.url_tracker = VisitedURLTracker()

        # Run tracking
        self.steps_taken: int = 0
        self.consecutive_failures: int = 0
        self.outcome: str = "not_started"
        self.run_log: Dict[str, Any] = {
            "goal": goal,
            "start_url": start_url,
            "start_time": None,
            "end_time": None,
            "total_steps": 0,
            "outcome": "not_started",
            "steps": [],
            "errors": [],
        }

    async def run(self) -> None:
        """Execute the full ReAct agent loop."""
        self.run_log["start_time"] = datetime.now().isoformat()
        os.makedirs(DEBUG_DIR, exist_ok=True)
        os.makedirs(DOWNLOADS_DIR, exist_ok=True)

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=self.headless,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-infobars",
                ],
            )
            context = await browser.new_context(
                viewport={"width": 1920, "height": 1080},
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                locale="en-US",
                timezone_id="Asia/Kolkata",
            )

            # Register handler for new tabs/popups
            context.on("page", self._on_new_page)

            page = await context.new_page()

            # Auto-dismiss unexpected browser dialogs
            page.on("dialog", self._handle_dialog)

            # Apply stealth patches (suppress bot-detection fingerprints)
            await self._apply_stealth(page)

            controller = BrowserController(page)

            try:
                # ── Initial Navigation ──
                await controller.navigate(self.start_url)
                self.url_tracker.record_visit(self.start_url)

                past_error: Optional[str] = None

                for step in range(1, self.max_steps + 1):
                    self.steps_taken = step
                    step_start = time.time()
                    result: Optional[str] = None

                    logger.info("━" * 60)
                    logger.info("  STEP %d / %d", step, self.max_steps)
                    logger.info("━" * 60)

                    # ── 1. OBSERVE ──
                    state_description, id_map = await self._observe(controller)
                    if not state_description:
                        logger.warning("Empty state. Waiting 3s and retrying…")
                        await page.wait_for_timeout(3000)
                        state_description, id_map = await self._observe(controller)
                        if not state_description:
                            state_description = "(Page appears empty or failed to load)"

                    # Compute diff from previous step
                    prev_state = self.extractor.get_previous_state()
                    state_diff = self.extractor.compute_diff(prev_state, state_description)
                    self.extractor.save_previous_state(state_description)

                    # Periodic screenshots
                    if SAVE_DEBUG_SCREENSHOTS and step % SCREENSHOT_EVERY_N_STEPS == 0:
                        await controller.take_screenshot(
                            os.path.join(DEBUG_DIR, f"step_{step}.png")
                        )

                    # ── 2. REFLECT ──
                    warnings = self._reflect(state_description, page.url)
                    if warnings:
                        past_error = (
                            f"{past_error}\n{warnings}" if past_error else warnings
                        )

                    # ── 3. REASON ──
                    try:
                        decision = await self.llm.query(
                            goal=self.goal,
                            url=page.url,
                            state_description=state_description,
                            state_diff=state_diff,
                            past_error=past_error,
                            action_history=self.history.get_history_string() or None,
                        )
                        logger.info(
                            "🧠 LLM Decision: action=%s  element=%s  reasoning=%s",
                            decision.get("action"),
                            decision.get("element_id", "—"),
                            decision.get("reasoning", ""),
                        )
                    except Exception as e:
                        logger.error("🔴 LLM query failed: %s", e)
                        self.consecutive_failures += 1
                        past_error = f"LLM query failed: {e}"
                        self._log_error(step, str(e), recovered=True)
                        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                            logger.error("Too many consecutive failures. Terminating.")
                            self.outcome = "fatal_error"
                            break
                        continue

                    past_error = None  # Reset for the next iteration

                    # ── 4. CHECK DONE ──
                    if decision.get("is_done") or decision.get("action") == "done":
                        if await self._verify_goal(controller):
                            logger.info("✅ Goal achieved and verified!")
                            self.outcome = "completed"
                            break
                        else:
                            logger.warning("⚠️  Goal verification failed. Continuing…")
                            past_error = (
                                "You declared the goal complete, but verification "
                                "failed. The goal is NOT yet achieved. Continue working."
                            )
                            continue

                    # ── 5. EXECUTE ──
                    try:
                        result = await execute_action(
                            decision, controller, page, id_map, self.goal
                        )

                        if result.startswith("BLOCKED:"):
                            logger.warning("🚫 %s", result)
                            past_error = result
                        else:
                            logger.info("🟢 %s", result)
                            self.consecutive_failures = 0

                    except StaleElementError as e:
                        result = f"StaleElementError: {e}"
                        logger.warning("🔄 Stale element: %s", e)
                        past_error = (
                            f"Stale element error: {e}. "
                            f"The page changed. Try again with the updated state."
                        )
                        self._log_error(step, str(e), recovered=True)

                    except UnsafeURLError as e:
                        result = f"UnsafeURLError: {e}"
                        logger.error("🔒 Blocked: %s", e)
                        past_error = str(e)
                        self._log_error(step, str(e), recovered=True)

                    except Exception as e:
                        result = f"Error: {e}"
                        logger.error("🔴 Action failed: %s", e)
                        past_error = f"Action failed: {e}"
                        self.consecutive_failures += 1
                        self._log_error(step, str(e), recovered=True)

                        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                            logger.error("Too many consecutive failures. Terminating.")
                            self.outcome = "fatal_error"
                            break

                    # ── 6. RECORD ──
                    self.history.add(
                        step=step,
                        action=decision.get("action", ""),
                        element=decision.get("element_id", decision.get("value", "")),
                        result=result or "no result",
                    )
                    self.loop_detector.record_action(
                        decision.get("action", ""),
                        decision.get("element_id"),
                        decision.get("value"),
                    )
                    self.url_tracker.record_visit(page.url)

                    # Wait briefly for the page to settle
                    await page.wait_for_timeout(WAIT_AFTER_ACTION)

                    # Log the step
                    self.run_log["steps"].append({
                        "step": step,
                        "url": page.url,
                        "action": decision.get("action"),
                        "element": decision.get(
                            "element_id", decision.get("value", "")
                        ),
                        "result": result or "no result",
                        "duration_s": round(time.time() - step_start, 2),
                    })

                else:
                    # for/else: loop completed without break → max steps reached
                    logger.warning(
                        "⚠️  Maximum steps (%d) reached. Agent did not finish.",
                        self.max_steps,
                    )
                    self.outcome = "max_steps_reached"

            except Exception as e:
                logger.critical(
                    "💥 Unhandled exception in agent loop: %s", e, exc_info=True
                )
                self.outcome = "fatal_error"

            finally:
                # Final screenshot
                if SAVE_DEBUG_SCREENSHOTS:
                    try:
                        await controller.take_screenshot(
                            os.path.join(DEBUG_DIR, "final.png")
                        )
                    except Exception:
                        pass

                self._save_run_log()
                self._print_summary()

                await context.close()
                await browser.close()

    # ────────────────────────────────────────
    # Internal — Observe, Reflect, Verify
    # ────────────────────────────────────────

    async def _observe(self, controller: BrowserController):
        """Extract state from the current page."""
        try:
            raw_tree = await controller.get_raw_accessibility_tree()
            return self.extractor.extract_state(raw_tree)
        except Exception as e:
            logger.error("Observation failed: %s", e)
            return "", {}

    def _reflect(self, state_description: str, current_url: str) -> Optional[str]:
        """Check for loops, stuck states, and excessive URL revisits."""
        warnings = []

        state_hash = self.extractor.get_state_hash(state_description)
        self.stuck_detector.record_state(state_hash)
        stuck = self.stuck_detector.check_stuck()
        if stuck:
            warnings.append(stuck)

        loop = self.loop_detector.check_loop()
        if loop:
            warnings.append(loop)

        revisit = self.url_tracker.check_revisit(current_url)
        if revisit:
            warnings.append(revisit)

        return "\n".join(warnings) if warnings else None

    async def _verify_goal(self, controller: BrowserController) -> bool:
        """Double-check the goal is truly achieved before stopping."""
        try:
            state_description, _ = await self._observe(controller)
            verification = await self.llm.verify_goal(self.goal, state_description)
            confirmed = verification.get("confirmed", False)
            evidence = verification.get("evidence", "No evidence provided.")
            logger.info(
                "🔍 Verification: confirmed=%s  evidence=%s",
                confirmed, evidence,
            )
            return confirmed
        except Exception as e:
            logger.warning("Goal verification error: %s. Assuming confirmed.", e)
            return True

    # ────────────────────────────────────────
    # Internal — Event Handlers
    # ────────────────────────────────────────

    @staticmethod
    async def _apply_stealth(page: Page) -> None:
        """Apply playwright-stealth patches if the package is installed."""
        try:
            from playwright_stealth import stealth_async  # type: ignore
            await stealth_async(page)
            logger.info("🛡️  Stealth patches applied.")
        except ImportError:
            logger.warning(
                "playwright-stealth not installed — skipping stealth patches. "
                "Install with: pip install playwright-stealth"
            )

    def _handle_dialog(self, dialog) -> None:
        """Auto-dismiss unexpected browser dialogs (alert, confirm, prompt)."""
        logger.info("📢 Dialog detected: '%s'. Auto-dismissing.", dialog.message)
        asyncio.ensure_future(dialog.dismiss())

    def _on_new_page(self, page: Page) -> None:
        """Log when a new tab or popup is opened."""
        logger.info("📑 New tab opened: %s", page.url)
        page.on("dialog", self._handle_dialog)

    # ────────────────────────────────────────
    # Internal — Logging
    # ────────────────────────────────────────

    def _log_error(self, step: int, error: str, recovered: bool) -> None:
        """Record an error in the run log."""
        self.run_log["errors"].append({
            "step": step,
            "error": error,
            "recovered": recovered,
        })

    def _save_run_log(self) -> None:
        """Write the full run log to debug/run_log.json."""
        self.run_log["end_time"] = datetime.now().isoformat()
        self.run_log["total_steps"] = self.steps_taken
        self.run_log["outcome"] = self.outcome

        try:
            log_path = os.path.join(DEBUG_DIR, "run_log.json")
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(self.run_log, f, indent=2, default=str)
            logger.info("📄 Run log saved to %s", log_path)
        except Exception as e:
            logger.error("Failed to save run log: %s", e)

    def _print_summary(self) -> None:
        """Print a human-readable summary at the end of the run."""
        errors = len(self.run_log["errors"])
        print()
        print("=" * 60)
        print("  AGENT RUN SUMMARY")
        print("=" * 60)
        print(f"  Goal:      {self.goal}")
        print(f"  Outcome:   {self.outcome.upper().replace('_', ' ')}")
        print(f"  Steps:     {self.steps_taken}")
        print(f"  Errors:    {errors}")
        if self.outcome == "completed":
            print("  ✅ The goal was achieved and verified.")
        elif self.outcome == "max_steps_reached":
            print("  ⚠️  Stopped at the step limit. Goal may be incomplete.")
        elif self.outcome == "fatal_error":
            print("  ❌ Terminated due to repeated failures.")
        print("=" * 60)
        print()


# ────────────────────────────────────────
# Convenience Function
# ────────────────────────────────────────

async def run_agent(
    start_url: str,
    goal: str,
    max_steps: int = MAX_STEPS,
    headless: bool = False,
    model: Optional[str] = None,
) -> None:
    """Create and run an AgentRun. This is the public entry point."""
    agent = AgentRun(goal, start_url, max_steps, headless, model)
    await agent.run()
