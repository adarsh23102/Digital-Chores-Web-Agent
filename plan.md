# Project Specification: Autonomous Web Agent ("Digital Chores")

## Context & Objectives

You are an expert software architect. Your objective is to build a **production-grade ReAct (Reasoning + Acting) autonomous web agent** that accepts a natural language goal, perceives web pages through multiple channels, reasons about the next action, executes it, and self-corrects on failure — all without human intervention.

The agent must be **fault tolerant** (gracefully surviving browser crashes, network errors, stale DOM, LLM hallucinations), **precise** (acting on the right element with the right data every time), and **standout** (going beyond a toy demo with real-world capabilities like visual verification, memory, multi-tab handling, and adaptive strategies).

---

## Architectural Guidelines

1. **Language:** Python 3.10+ using `async_playwright`. All I/O is `async`.
2. **Code Quality:** Type hints on every function signature. Every public method has a docstring. No bare `except:` — always catch specific exceptions or log the traceback.
3. **Modularity:** Strict separation into the following modules:

| Module | File | Responsibility |
|---|---|---|
| Browser Controller | `browser.py` | Low-level Playwright interactions (navigate, click, type, scroll, screenshot, etc.) |
| State Extractor | `state.py` | Accessibility tree parsing, DOM diffing, visual snapshot digest |
| LLM Reasoning Engine | `llm.py` | Prompt construction, structured output parsing, retry/fallback logic |
| Agent Orchestrator | `agent.py` | ReAct control loop, error recovery, step memory, termination logic |
| Action Registry | `actions.py` | Maps action names → handler functions; extensible for new actions |
| Memory & History | `memory.py` | Rolling conversation history, visited URL tracker, step summaries |
| Configuration | `config.py` | Centralized constants, timeouts, max retries, model selection |
| Entry Point | `main.py` | CLI interface, argument parsing, logging setup |

4. **Configuration:** All magic numbers (timeouts, max steps, retry counts, model name) live in `config.py`, never inline.
5. **Logging:** Structured logging with `logging` module. Every action, observation, and decision is logged at `INFO`; raw payloads at `DEBUG`.

---

## Task 1: Actuator Engine (Browser Controller)

**File:** `browser.py`
**Objective:** Build the async bridge to control the browser with robust, real-world-ready action methods.

### 1.1 Core Actions

Each method wraps a Playwright call with **explicit waits, timeouts, and error capture**:

| Method | Signature | Behavior |
|---|---|---|
| `navigate` | `(url: str) → None` | `page.goto(url, wait_until="domcontentloaded", timeout=20_000)`. Falls back to `"load"` wait strategy if `domcontentloaded` times out. Validates URL scheme before navigating. |
| `click` | `(locator: Locator) → None` | Scrolls element into view first. Waits for element to be attached, visible, and enabled (`locator.wait_for(state="visible", timeout=5000)`). Clicks with `force=False`. On `TimeoutError`, retries once with `force=True`. |
| `type_text` | `(locator: Locator, value: str, clear_first: bool = True) → None` | If `clear_first`, triple-clicks to select all then types. Otherwise appends. Uses `locator.fill()` first; falls back to `locator.type()` (character-by-character) if `fill()` raises. |
| `select_option` | `(locator: Locator, value: str) → None` | For `<select>` dropdowns. Uses `locator.select_option(value)`. Falls back to selecting by label text. |
| `scroll` | `(direction: str, amount: int = 3) → None` | Scrolls the page or a specific container. `direction` is `"up"` or `"down"`. Uses `page.mouse.wheel()`. |
| `hover` | `(locator: Locator) → None` | Hovers over an element to reveal tooltips/dropdowns. Waits for element visibility first. |
| `press_key` | `(key: str) → None` | Presses a keyboard key (e.g., `"Enter"`, `"Escape"`, `"Tab"`). Uses `page.keyboard.press()`. |
| `go_back` | `() → None` | Navigates back in browser history. `page.go_back(wait_until="domcontentloaded")`. |
| `wait_for_navigation` | `(timeout: int = 10_000) → None` | Explicitly waits for a navigation event (useful after clicking a link that triggers a page load). |

### 1.2 Fault Tolerance Details

- **Stale element recovery:** If any action raises `Error: Element is not attached to the DOM`, the agent re-extracts state and retries the step (handled at orchestrator level, but the controller surfaces a clear `StaleElementError`).
- **Navigation guard:** Before `page.goto()`, validate that the URL starts with `http://` or `https://`. Reject `javascript:`, `data:`, and `file://` schemes. Log and raise `UnsafeURLError`.
- **Timeout cascade:** Use per-action timeouts from `config.py`. If the primary wait fails, log a warning and attempt a degraded fallback (e.g., `wait_until="commit"` for navigation).
- **Screenshot on failure:** On any action exception, capture `page.screenshot()` and save it to a `debug/` directory with a timestamped filename. This screenshot can optionally be fed to the LLM for visual debugging.

### 1.3 Raw Observation

- `get_raw_accessibility_tree() → Dict`: Uses CDP session (`Accessibility.getFullAXTree`). On CDP failure, falls back to `page.accessibility.snapshot()`. On total failure, returns `{}` and logs a critical error.
- `take_screenshot() → bytes`: Returns a PNG screenshot of the current viewport. Used for visual verification.
- `get_page_metadata() → Dict`: Returns `{"url": str, "title": str}` for context.

---

## Task 2: Observation & Semantic Extraction

**File:** `state.py`
**Objective:** Transform raw browser state into a concise, unambiguous representation the LLM can act on.

### 2.1 Accessibility Tree Processing

- Flatten the hierarchical CDP tree into a linear list of nodes.
- **Filter aggressively:** Keep only nodes whose role is in the actionable or semantic set:
  - **Actionable** (get an ID): `button`, `link`, `textbox`, `combobox`, `searchbox`, `checkbox`, `radio`, `menuitem`, `tab`, `slider`, `switch`, `option`, `spinbutton`.
  - **Semantic** (no ID, context only): `heading`, `paragraph`, `text`, `img`, `list`, `listitem`, `alert`, `status`, `navigation`, `main`, `banner`.
- **Skip noise:** Ignore nodes that are `ignored: true`, have empty `name` AND empty `value`, or are presentation-only (`role: "none"`, `role: "generic"` with no name).
- Assign **deterministic IDs** (`#1`, `#2`, …) to every actionable element, resetting the counter each step.

### 2.2 Rich Element Metadata

For each actionable element, store in the ID map:

```python
{
    "#1": {
        "role": "textbox",
        "name": "Search",
        "value": "current text in the field",  # current value if any
        "checked": True,                        # for checkboxes/radios
        "disabled": False,                      # is the element disabled?
        "required": True,                       # form validation
        "description": "Search the site"        # aria-description if present
    }
}
```

This gives the LLM much richer context than just role + name.

### 2.3 State Diffing (DOM Change Detection)

- After every action, compute a **diff** between the previous state and the current state.
- Report to the LLM: "After your action, these elements appeared / disappeared / changed."
- Implementation: Compare the two state strings line-by-line using `difflib.unified_diff`. Include only the `+` and `-` lines in the diff summary (max 30 lines).
- **Why this matters:** Without diffing, the LLM has no signal about whether its last action had any effect. The diff is the agent's "feedback loop."

### 2.4 State Truncation & Summarization

- **Hard cap:** If the state string exceeds 6,000 characters, truncate it. Keep:
  1. All actionable elements (they have IDs).
  2. The first 5 headings for page context.
  3. A `[... N more semantic elements omitted ...]` marker.
- This prevents blowing the LLM's context window on content-heavy pages.

---

## Task 3: The Reasoning Engine (LLM API Integration)

**File:** `llm.py`
**Objective:** Build a reliable, self-correcting LLM integration layer.

### 3.1 System Prompt (Detailed)

The system prompt must be precise and leave no room for ambiguity:

```
You are an autonomous web agent controlling a real browser. You receive:
1. The user's GOAL (what they want accomplished).
2. The current URL.
3. A structured accessibility tree of the current page. Actionable elements are prefixed with an ID like [#1].
4. (Optional) A DIFF showing what changed since the last action.
5. (Optional) An ERROR from the previous action.
6. (Optional) A HISTORY of your recent actions.

RULES:
- You MUST respond with a single, valid JSON object. No markdown. No explanation outside the JSON.
- Pick exactly ONE action per turn.
- Use element IDs exactly as shown (e.g., "#1", "#12"). Do not invent IDs.
- If the goal is achieved, set "is_done": true and explain in "reasoning" what confirms success.
- If you're stuck, try a different strategy (scroll, go_back, navigate to a search engine).
- NEVER hallucinate URLs. Only navigate to URLs you can see on the page or that are well-known (e.g., google.com).
- Before typing, make sure you're targeting a text input, not a button.

AVAILABLE ACTIONS:
- "click": Click an element. Requires "element_id".
- "type": Type text into an input. Requires "element_id" and "value".
- "select_option": Select a dropdown option. Requires "element_id" and "value".
- "navigate": Go to a URL. Requires "value" (the URL).
- "scroll": Scroll the page. Requires "value" ("up" or "down").
- "press_key": Press a keyboard key. Requires "value" (e.g., "Enter", "Escape").
- "go_back": Go to the previous page. No extra fields needed.
- "hover": Hover over an element. Requires "element_id".
- "wait": Do nothing for 2 seconds (useful for loading). No extra fields needed.
- "done": Declare the goal complete. Set "is_done": true.

JSON SCHEMA:
{
  "action": "click|type|select_option|navigate|scroll|press_key|go_back|hover|wait|done",
  "element_id": "#N (required for click, type, select_option, hover)",
  "value": "string (required for type, select_option, navigate, scroll, press_key)",
  "is_done": false,
  "reasoning": "1-2 sentence explanation"
}
```

### 3.2 Structured Output & Parsing

- Use `response_format: { "type": "json_object" }` to enforce JSON output from the LLM.
- **Validation layer:** After parsing the JSON, validate:
  - `action` is one of the allowed action strings.
  - If action is `click`/`type`/`select_option`/`hover`, then `element_id` is present and matches the pattern `#\d+`.
  - If action is `type`/`select_option`/`navigate`/`scroll`/`press_key`, then `value` is present and non-empty.
  - `is_done` is a boolean.
- If validation fails, **do not crash**. Instead, log the invalid response and send the error back to the LLM in the next prompt: `"Your last response was invalid: {reason}. Please try again."` Retry up to 2 times before escalating.

### 3.3 Fault Tolerance: Retry & Fallback

| Failure | Strategy |
|---|---|
| **Network timeout / 5xx** | Exponential backoff: wait 2s, 4s, 8s. Max 3 retries. |
| **Rate limit (429)** | Read `Retry-After` header. Wait that duration. Max 3 retries. |
| **Invalid JSON response** | Re-prompt the LLM with the error. Max 2 retries. |
| **Empty response** | Treat as an invalid response, retry. |
| **API key invalid (401)** | Fail immediately with a clear error message. No retry. |
| **Model overloaded** | Fall back to a secondary model (e.g., `gemini-2.0-flash` as backup). Configurable in `config.py`. |

### 3.4 Context Assembly

The `query()` method assembles the full prompt from multiple pieces:

```python
async def query(
    self,
    goal: str,
    url: str,
    state_description: str,
    state_diff: Optional[str] = None,
    past_error: Optional[str] = None,
    action_history: Optional[List[str]] = None
) -> Dict[str, Any]:
```

The user message is assembled as:
```
Goal: {goal}
Current URL: {url}

Page State:
{state_description}

[if state_diff]
Changes Since Last Action:
{state_diff}

[if past_error]
⚠️ PREVIOUS ACTION FAILED: {past_error}
Adjust your strategy.

[if action_history]
Your Recent Actions (last 5):
1. click #3 ("Submit") → success
2. type #7 ("Search") value="flights" → success
3. click #12 ("Go") → FAILED: element not found
...
```

---

## Task 4: Action Registry & Execution Parser

**File:** `actions.py`
**Objective:** Decouple action names from their implementations. Make the action set extensible.

### 4.1 Registry Pattern

```python
ACTION_REGISTRY: Dict[str, Callable] = {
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
```

Each handler has the signature:
```python
async def handle_click(controller: BrowserController, page: Page, id_map: Dict, decision: Dict) -> str:
    """Returns a human-readable result string like 'Clicked button "Submit"'."""
```

### 4.2 Execution Safety

- **ID resolution:** Before executing `click`/`type`/`hover`/`select_option`, resolve the `element_id` from the `id_map`. If the ID doesn't exist in the map, return an error string immediately — do not attempt to interact with the DOM.
- **Locator strategy:** Use `page.get_by_role(role, name=name).first`. If that returns zero matches, try `page.get_by_text(name).first` as a fallback. If that also fails, try `page.locator(f'[aria-label="{name}"]').first`.
- **Action result string:** Every handler returns a string describing what happened (success or failure). This string is appended to the action history for the LLM.

---

## Task 5: Memory & History

**File:** `memory.py`
**Objective:** Give the agent short-term and session-level memory so it doesn't repeat failed strategies.

### 5.1 Action History (Short-term)

- Maintain a rolling list of the last **N** actions (default N=8, configurable).
- Each entry: `{ step: int, action: str, element: str, result: "success" | "failed: reason" }`
- Sent to the LLM each turn so it can see what it already tried.

### 5.2 Visited URL Tracker

- Maintain a `set` of all URLs visited during the session.
- If the agent navigates to a URL it's already visited more than 2 times, inject a warning: `"You've visited this URL {N} times already. Consider a different approach."`

### 5.3 Loop Detection

- **Exact action loop:** If the same `(action, element_id, value)` tuple appears 3 times in the last 6 actions, inject: `"LOOP DETECTED. You are repeating the same action. Try something different."`
- **Stuck detection:** If the state string is identical for 3 consecutive steps (meaning nothing on the page changed), inject: `"STUCK DETECTED. The page hasn't changed. Consider scrolling, going back, or navigating elsewhere."`

### 5.4 Step Summary

- After every step, produce a one-line summary: `"Step 5: Typed 'NYC' into search box → page updated with flight results."`
- These summaries form the "episodic memory" fed to the LLM.

---

## Task 6: The ReAct Control Loop (Orchestrator)

**File:** `agent.py`
**Objective:** The brain that ties everything together. Fault tolerant from top to bottom.

### 6.1 Loop Structure

```
for step in range(max_steps):
    1. OBSERVE  → extract state, compute diff, take screenshot
    2. REFLECT  → check for loops, stuck states, repeated URLs
    3. REASON   → query LLM with full context
    4. VALIDATE → check LLM response schema
    5. EXECUTE  → dispatch action via registry
    6. RECORD   → log result, update history, update memory
    7. CHECK    → if is_done, verify goal completion
```

### 6.2 Fault Tolerance at Every Stage

| Stage | Failure Mode | Recovery |
|---|---|---|
| **OBSERVE** | CDP session crashes | Fall back to `page.accessibility.snapshot()`. If that also fails, use `page.content()` and extract text with a regex-based parser as last resort. |
| **OBSERVE** | Page is loading/blank | Wait 3 seconds and retry observation. Max 2 retries. |
| **REASON** | LLM returns invalid JSON | Re-prompt with error. Max 2 retries. On total failure, execute a safe default action (`scroll down`). |
| **REASON** | LLM API is completely down | Log error. Wait 30 seconds. Retry. After 3 consecutive API failures, terminate gracefully with a summary of what was accomplished. |
| **EXECUTE** | Element not found | Surface error to LLM. Re-extract state on next step. |
| **EXECUTE** | Navigation timeout | Retry with relaxed `wait_until="commit"`. If still fails, `go_back()`. |
| **EXECUTE** | Unexpected dialog/popup | Auto-dismiss dialogs with `page.on("dialog", lambda d: d.dismiss())`. Register this handler at startup. |
| **EXECUTE** | New tab/window opened | Detect via `context.on("page")`. Switch to the new page. Update the controller's `page` reference. |
| **LOOP** | Agent is stuck in a loop | Inject loop warning. If loop persists for 2 more steps, force a `go_back` or `navigate` to break out. |
| **GENERAL** | Unhandled exception in any stage | Catch at the top of the loop. Log full traceback. Increment a `consecutive_failure` counter. If it reaches 5, terminate gracefully. Otherwise, continue to next step. |

### 6.3 Graceful Termination

When the agent stops (whether by goal completion, max steps, or fatal error), it must:

1. Log a final summary: total steps taken, actions performed, errors encountered.
2. Take a final screenshot and save it.
3. Print a human-readable summary of what was accomplished and what (if anything) was left incomplete.
4. Close all browser contexts and the browser itself in a `finally` block.

### 6.4 Goal Verification (Double-Check)

When the LLM declares `is_done: true`:

- Don't just trust it. Extract the page state one more time.
- Send a **verification prompt** to the LLM: `"You declared the goal complete. Here is the current page state. Confirm: is the goal '{goal}' truly achieved? Respond with JSON: {confirmed: true/false, evidence: '...'}."`
- If `confirmed: false`, resume the loop.
- This prevents premature termination from LLM hallucination.

---

## Task 7: Action Expansion (Standout Capabilities)

**Objective:** Go beyond basic click/type to handle real-world web complexity.

### 7.1 Scroll-to-Discover

Many pages require scrolling to reveal content. The agent should:
- Automatically scroll down if the state shows no actionable elements relevant to the goal.
- After scrolling, re-extract state and check for new elements.
- Max 5 scroll attempts before giving up on the current page.

### 7.2 Multi-Tab Handling

- Register a handler on `browser_context.on("page")` to detect new tabs.
- When a new tab opens, the agent should:
  1. Log the new tab's URL.
  2. Switch the `controller.page` reference to the new tab.
  3. Continue the loop on the new tab.
- If the agent needs to go back to the original tab, it can use a `switch_tab` action.

### 7.3 File Download Detection

- Register a handler on `page.on("download")` to detect file downloads.
- Save downloaded files to a `downloads/` directory.
- Log the filename and path.
- Useful for goals like "Download my invoice" or "Export the report as CSV."

### 7.4 Form Handling Intelligence

- Before typing into a form field, check if it already has a value. If so, clear it first.
- For date pickers, try typing the date directly into the input field before attempting to interact with a complex calendar widget.
- For multi-step forms (wizards), track which step the agent is on and avoid going backward unnecessarily.

### 7.5 Cookie / Consent Banner Dismissal

- On page load, check for common consent banner patterns (elements with text like "Accept", "Accept all", "I agree", "Got it", "Close" within a dialog or banner role).
- Automatically dismiss them before starting the main task.
- This is a **pre-step** that runs once per domain, before the main loop begins.

---

## Task 8: Visual Verification Layer

**Objective:** Use screenshots as a secondary verification channel to catch errors the accessibility tree might miss.

### 8.1 Screenshot Capture

- Take a screenshot after every N steps (configurable, default N=3) and on every error.
- Save to `debug/step_{N}.png`.

### 8.2 Visual Grounding (Optional, Advanced)

- If the LLM supports vision (e.g., Gemini with image input), send the screenshot along with the state to provide visual context.
- This helps when the accessibility tree is incomplete (e.g., canvas-based UIs, complex custom components).
- Prompt addition: `"Here is a screenshot of the current page. Use it to verify your understanding of the page state."`

### 8.3 Error Diagnosis

- When an action fails, capture a screenshot and (if vision-capable LLM is available) send it with the error: `"This action failed: {error}. Here is a screenshot. What went wrong and what should we do instead?"`

---

## Task 9: Configuration & CLI

**File:** `config.py`, `main.py`
**Objective:** Make the agent configurable and easy to run.

### 9.1 Configuration (`config.py`)

```python
# === Timeouts (milliseconds) ===
NAVIGATION_TIMEOUT = 20_000
ACTION_TIMEOUT = 5_000
WAIT_AFTER_ACTION = 1_000

# === Agent Limits ===
MAX_STEPS = 25
MAX_RETRIES_PER_ACTION = 2
MAX_CONSECUTIVE_FAILURES = 5
MAX_SCROLL_ATTEMPTS = 5
LOOP_DETECTION_WINDOW = 6
LOOP_DETECTION_THRESHOLD = 3
STUCK_DETECTION_WINDOW = 3

# === LLM ===
PRIMARY_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-2.0-flash"
LLM_TEMPERATURE = 0.1
LLM_MAX_RETRIES = 3
LLM_RETRY_BASE_DELAY = 2  # seconds

# === Memory ===
ACTION_HISTORY_LENGTH = 8
MAX_URL_REVISITS = 2

# === State ===
MAX_STATE_CHARS = 6_000

# === Debug ===
SCREENSHOT_EVERY_N_STEPS = 3
SAVE_DEBUG_SCREENSHOTS = True
DEBUG_DIR = "debug/"
DOWNLOADS_DIR = "downloads/"
```

### 9.2 CLI Entry Point (`main.py`)

- Accept arguments via `argparse`:
  - `--url` (required): Starting URL.
  - `--goal` (required): Natural language goal.
  - `--max-steps` (optional, default from config): Max steps.
  - `--headless` (optional, default `False`): Run browser headless.
  - `--verbose` (optional): Set logging to DEBUG.
  - `--model` (optional): Override the LLM model.
- Print a clean summary at the end.

---

## Task 10: Error Reporting & Observability

**Objective:** Make it easy to debug agent runs after the fact.

### 10.1 Run Log

- Write a structured JSON log for the entire run to `debug/run_log.json`:
```json
{
  "goal": "Book a flight from NYC to LA",
  "start_url": "https://...",
  "start_time": "2026-08-17T22:00:00Z",
  "end_time": "2026-08-17T22:05:32Z",
  "total_steps": 12,
  "outcome": "completed" | "max_steps_reached" | "fatal_error",
  "steps": [
    {
      "step": 1,
      "url": "https://...",
      "action": "click",
      "element": "#3 button 'Search'",
      "result": "success",
      "state_size": 2340,
      "llm_latency_ms": 1200
    }
  ],
  "errors": [
    {"step": 5, "error": "Element #12 not found", "recovered": true}
  ]
}
```

### 10.2 Console Output

- Use colored console output (via `logging` formatters or a library like `rich`) to make the agent's progress easy to follow:
  - 🟢 Successful actions in green
  - 🔴 Errors in red
  - 🔵 LLM reasoning in blue
  - ⚪ State observations in gray

---

## Task 11: Security & Safety

**Objective:** Prevent the agent from doing harmful things.

### 11.1 URL Allowlist/Blocklist

- Configurable `BLOCKED_DOMAINS` list (e.g., `["localhost", "127.0.0.1", "*.internal"]`).
- Before any navigation, check the target URL against the blocklist. Refuse navigation if blocked.

### 11.2 Action Guardrails

- **No destructive defaults:** The agent should NEVER click "Delete", "Remove", "Cancel account" etc. unless the user's goal explicitly mentions destruction.
- Implement a `DANGEROUS_KEYWORDS` list: `["delete", "remove", "cancel account", "unsubscribe", "terminate"]`.
- If the LLM tries to click an element whose name contains a dangerous keyword AND the goal doesn't contain that keyword, inject a warning and skip the action.

### 11.3 Sensitive Data Handling

- Never log passwords or credit card numbers. If the action is `type` and the target element's role is `textbox` with a name suggesting a password field (e.g., "password", "PIN", "CVV"), mask the value in logs: `Typing '****' into #5 textbox "Password"`.

---

## Implementation Order

Execute the tasks in this order to ensure dependencies are satisfied:

| Phase | Tasks | Description |
|---|---|---|
| **Phase 1: Foundation** | Task 9 (Config), Task 1 (Browser) | Configurable timeouts, robust browser controller with full action set |
| **Phase 2: Perception** | Task 2 (State Extraction) | Rich element metadata, state diffing, truncation |
| **Phase 3: Brain** | Task 3 (LLM), Task 4 (Action Registry) | Detailed prompt, structured output validation, retry logic, action dispatch |
| **Phase 4: Memory** | Task 5 (Memory) | Action history, loop detection, stuck detection |
| **Phase 5: Orchestration** | Task 6 (ReAct Loop) | Full control loop with fault tolerance at every stage |
| **Phase 6: Polish** | Task 7 (Expanded Actions), Task 8 (Visual), Task 10 (Observability) | Multi-tab, downloads, visual verification, structured logging |
| **Phase 7: Safety** | Task 11 (Security) | URL blocklist, dangerous action guard, sensitive data masking |

---

## Verification Plan

### Automated Verification

```bash
# Syntax and type checking
python -m py_compile browser.py
python -m py_compile state.py
python -m py_compile llm.py
python -m py_compile agent.py
python -m py_compile actions.py
python -m py_compile memory.py
python -m py_compile config.py
python -m py_compile main.py
```

### Manual Test Scenarios

| # | Scenario | URL | Goal | What to verify |
|---|---|---|---|---|
| 1 | Simple navigation | `https://example.com` | "What is this page about?" | Agent reads the page and declares done. |
| 2 | Search flow | `https://www.google.com` | "Search for 'autonomous web agents' and tell me the first result." | Agent types in search, presses Enter/clicks, reads result. |
| 3 | Form interaction | Any login page | "Log in with username X and password Y." | Agent finds inputs, types, submits. Password masked in logs. |
| 4 | Error recovery | A page with dynamic content | "Click the submit button." | Break the element reference intentionally. Verify agent recovers. |
| 5 | Loop prevention | A circular navigation page | "Find the pricing page." | Verify loop detection kicks in after repeated navigation. |
| 6 | Scroll discovery | A long page with content below the fold | "Find the contact email." | Agent scrolls down, discovers the element, reports it. |
| 7 | Consent banner | Any site with a cookie banner | "Read the homepage content." | Agent dismisses the banner first, then reads content. |

---

## Reference: Python Code Structure

```
Web Agent/
├── config.py          # All constants, timeouts, model config
├── browser.py         # BrowserController class
├── state.py           # AccessibilityStateExtractor class
├── llm.py             # AgentLLM class
├── actions.py         # ACTION_REGISTRY and handler functions
├── memory.py          # ActionHistory, VisitedURLTracker, LoopDetector
├── agent.py           # run_agent() orchestrator
├── main.py            # CLI entry point with argparse
├── requirements.txt   # Dependencies
├── .env               # API keys (gitignored)
├── .env.example       # Template for .env
├── debug/             # Screenshots, run logs (gitignored)
└── downloads/         # Downloaded files (gitignored)
```