"""Multi-agent layer for ATO Hedge Fund.

Adapted from ai-hedge-fund's agent architecture. Investor persona agents
provide macro thesis and sentiment overlay as SignalContribution objects.
These are weighted (default 30%) and combined with ICT/SMC pattern signals.

Components:
    - AgentState: State that flows through the agent pipeline
    - SignalContribution: Structured output from each agent
    - AgentRunner: Orchestrates agent execution
    - AGENT_REGISTRY: Available agents and their configurations

Available agents:
    - druckenmiller: Macro trend analysis, central bank divergence
    - taleb: Tail risk, antifragility, convexity
    - technical_analyst: ICT/SMC technical analysis with pattern context
    - sentiment: Social/news sentiment and positioning
    - burry: Contrarian, crowded trade detection
"""

from ato_hedge_fund.agents.state import (
    AgentState,
    SignalContribution,
    AgentSignal,
)
from ato_hedge_fund.agents.prompts import (
    AGENT_REGISTRY,
    DEFAULT_AGENTS,
    DIRECTOR_PROMPT,
    STANLEY_DRUCKENMILLER_PROMPT,
    NASSIM_TALEB_PROMPT,
    TECHNICAL_ANALYST_PROMPT,
    SENTIMENT_PROMPT,
    MICHAEL_BURRY_PROMPT,
)
from ato_hedge_fund.agents.runner import AgentRunner

__all__ = [
    "AgentState",
    "SignalContribution",
    "AgentSignal",
    "AgentRunner",
    "AGENT_REGISTRY",
    "DEFAULT_AGENTS",
]
