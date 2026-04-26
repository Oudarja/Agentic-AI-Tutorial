import os
from dotenv import load_dotenv
from phi.agent import Agent
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo
from phi.playground.playground import Playground
from phi.model.groq import Groq

# Load environment variables
load_dotenv()

# --- Initialize agents ---
web_search_agent = Agent(
    name="Web Search Agent",
    role="Search the web for information",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[DuckDuckGo()],
    instructions=["Always include sources"],
    show_tool_calls=True,
    markdown=True
)

finance_agent = Agent(
    name="Finance AI Agent",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[
        YFinanceTools(
            stock_price=True,
            analyst_recommendations=True,
            company_info=True,
            company_news=True,
            key_financial_ratios=True
        )
    ],
    instructions=["Use tables to display data"],
    show_tool_calls=True,
    markdown=True
)

# --- Create playground instance ---
playground_instance = Playground(agents=[finance_agent, web_search_agent])

# --- Expose ASGI app ---
app = playground_instance.get_app()