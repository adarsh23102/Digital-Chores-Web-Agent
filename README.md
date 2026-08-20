# Autonomous Web Agent 🤖

An autonomous, LLM-powered web agent that controls a real browser to achieve user-defined goals via natural language instructions. 

Powered by **Playwright** and **Google Gemini** (via OpenAI-compatible endpoints), the agent uses a ReAct (Reasoning and Acting) framework to parse accessibility trees, navigate pages, interact with elements, and logically determine when a task is complete.

## ✨ Key Features

- **Natural Language Control:** Simply describe your goal (e.g., *"Search for AI news"* or *"Find the contact page"*), and the agent translates it into precise browser actions (click, type, navigate, scroll, etc.).
- **Smart Accessibility Extraction:** Parses Playwright's raw accessibility tree into a lightweight, LLM-friendly representation. Actionable elements are assigned unique IDs, significantly reducing token usage and preventing hallucinated interactions.
- **Robust LLM Integration:** Built-in structured output validation (JSON schema), exponential backoff retries, and automatic model fallbacks ensure high reliability even if an API call fails.
- **Intelligent Context:** Computes state diffs between actions and tracks interaction history so the agent understands the direct result of its previous steps.
- **Flexible Execution:** Supports both visible execution (default) and headless mode, with customizable max step limits and configurable fallback models.

## 🛠️ Tech Stack

- **Browser Automation:** [Playwright](https://playwright.dev/python/) & `playwright-stealth`
- **AI/LLM:** [OpenAI Python SDK](https://github.com/openai/openai-python) (Configured for Gemini API integration)
- **Language:** Python 3
- **CLI & Logging:** `argparse`, `logging`, and `rich` for beautiful terminal output.

## 🚀 Quick Start

### Prerequisites
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   playwright install
   ```
3. Create a `.env` file in the root directory and add your API key:
   ```env
   OPENAI_API_KEY=your_gemini_api_key_here
   ```

### Usage
Run the agent via the CLI by providing a starting URL and a natural language goal:

```bash
python main.py --url https://google.com --goal "Search for the latest Python release"
```

**Advanced Options:**
```bash
# Run in headless mode with a step limit and verbose logging
python main.py --url https://example.com --goal "Read the homepage" --headless --max-steps 20 --verbose
```
