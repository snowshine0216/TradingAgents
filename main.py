from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Create a custom config
config = DEFAULT_CONFIG.copy()

# --- LLM Configuration ---
# Option A: Best value (recommended) — DeepSeek V4, ~5% cost of GPT-5.4
#   Strong quantitative reasoning via chain-of-thought; good for bear/bull debate.
#   Requires: DEEPSEEK_API_KEY
config["llm_provider"] = "deepseek"
config["deep_think_llm"] = "deepseek-v4-pro"    # flagship reasoning model
config["quick_think_llm"] = "deepseek-v4-flash"  # fast routing/formatting

# Option B: Highest accuracy — Claude Opus 4.6 (deep) + Sonnet 4.6 (quick)
#   Best long-form analysis synthesis; most reliable structured output.
#   Requires: ANTHROPIC_API_KEY
# config["llm_provider"] = "anthropic"
# config["deep_think_llm"] = "claude-opus-4-6"
# config["quick_think_llm"] = "claude-sonnet-4-6"
# config["anthropic_effort"] = "high"  # enable extended thinking for deep tasks

# Option C: Frontier quality — GPT-5.4 (best tool use + structured output)
#   Requires: OPENAI_API_KEY
# config["llm_provider"] = "openai"
# config["deep_think_llm"] = "gpt-5.4"
# config["quick_think_llm"] = "gpt-5.4-mini"
# config["openai_reasoning_effort"] = "high"

config["max_debate_rounds"] = 1

# Configure data vendors (default uses yfinance, no extra API keys needed)
config["data_vendors"] = {
    "core_stock_apis": "yfinance",           # Options: alpha_vantage, yfinance
    "technical_indicators": "yfinance",      # Options: alpha_vantage, yfinance
    "fundamental_data": "yfinance",          # Options: alpha_vantage, yfinance
    "news_data": "yfinance",                 # Options: alpha_vantage, yfinance
}

# For commodity ETFs such as GLD, skip the fundamentals analyst because the
# fundamentals tools are company-financial-statement oriented.
selected_analysts = ["market", "social", "news"]

# Initialize with custom config
ta = TradingAgentsGraph(
    selected_analysts=selected_analysts,
    debug=True,
    config=config,
)

# forward propagate
_, decision = ta.propagate("GLD", "2024-05-10")
print(decision)

# Memorize mistakes and reflect
# ta.reflect_and_remember(1000) # parameter is the position returns
