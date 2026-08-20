"""
Configuration Module.
Centralized constants for timeouts, limits, model selection, and feature flags.
All magic numbers live here — never inline.
"""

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
DEBUG_DIR = "debug"
DOWNLOADS_DIR = "downloads"

# === Security ===
BLOCKED_DOMAINS = ["localhost", "127.0.0.1"]
DANGEROUS_KEYWORDS = [
    "delete", "remove", "cancel account", "unsubscribe",
    "terminate", "deactivate", "close account",
]

# === Cloudflare ===
CLOUDFLARE_CHALLENGE_TIMEOUT = 15_000
CLOUDFLARE_INDICATORS = [
    "Verify you are human",
    "Just a moment...",
    "Checking your browser",
    "challenges.cloudflare.com",
]
