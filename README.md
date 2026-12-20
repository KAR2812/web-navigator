<div align="center">

  <h1>🌐 Web-Navigator</h1>



<br>

**Web Navigator** is your intelligent browsing companion, built to seamlessly navigate websites, interact with dynamic content, perform smart searches, download files, and adapt to ever-changing pages — all with minimal effort from you. Powered by advanced LLMs and the robust Playwright framework, it transforms complex web tasks into streamlined, automated workflows that boost productivity and save time.

## 🛠️ Installation & Setup

### Prerequisites

- **Python 3.13+**
- **Google Chrome** (default), Firefox, Edge, or Playwright Chromium
- **Google Gemini API key** ([Google AI Studio](https://aistudio.google.com/apikey))

### 1. Create a virtual environment and install dependencies

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install httpx langgraph markdownify nest-asyncio playwright pydantic pyperclip python-dotenv ratelimit requests rich tenacity termcolor
```

> If you don't have Chrome, Firefox, or Edge installed, install Playwright's bundled Chromium and set `BROWSER=chromium` in `.env`:
> ```bash
> playwright install chromium
> ```

### 2. Configure `.env`

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
BROWSER=chrome
HEADLESS=false
```

| Variable | Description | Default |
|---|---|---|
| `GOOGLE_API_KEY` | Your Gemini API key (**required**) | — |
| `GEMINI_MODEL` | Gemini model name | `gemini-3.5-flash-lite` |
| `BROWSER` | `chrome`, `chromium`, `firefox`, or `edge` | `chrome` |
| `HEADLESS` | Set to `true` to hide the browser window | `false` |

### 3. Run the agent

Using the CLI entrypoint:

```bash
.venv/bin/python main.py
```

Or the minimal test script (no vision):

```bash
.venv/bin/python test_agent.py
```

### Basic Python usage

```python
import os
from dotenv import load_dotenv
from src.inference.gemini import ChatGemini
from src.agent.web import Agent
from src.agent.web.browser.config import BrowserConfig

load_dotenv()

llm = ChatGemini(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)
config = BrowserConfig(browser=os.getenv("BROWSER", "chrome"), headless=False)
agent = Agent(config=config, llm=llm, verbose=True, use_vision=True)

user_query = input("Enter your query: ")
agent_response = agent.invoke(user_query)
print(agent_response.get("output"))
```

### Optional Features

Voice input (`src/speech/`), Hindi/Marathi translation, the DistilBERT intent classifier (`src/nlu/`), and RL scripts (`rl/`) are optional and not required to run the web agent. `main.py` skips them automatically if their dependencies or trained models (`experiments/models/intent`) are not installed. If you want to use them, see [requirementsadd.txt](requirementsadd.txt).




- **[Playwright Documentation](https://playwright.dev/docs/intro)**  
- **[LangGraph Examples](https://github.com/langchain-ai/langgraph/blob/main/examples/web-navigation/web_voyager.ipynb)**  
- **[vimGPT](https://github.com/ishan0102/vimGPT)**  
- **[WebVoyager](https://github.com/MinorJerry/WebVoyager)**  
