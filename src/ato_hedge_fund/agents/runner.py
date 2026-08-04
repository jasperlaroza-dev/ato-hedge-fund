"""Agent runner — orchestrates LLM investor agents via LangGraph.

Adapted from ai-hedge-fund's graph pattern. Each agent receives market
context + pattern context and produces a SignalContribution. The combiner
then weights all contributions.

Key difference from ai-hedge-fund:
- Agents are NOT the only signal source — they're 30% of the combined signal
- ICT/SMC patterns are 50%, quant factors are 20%
- Risk is handled by the deterministic risk layer, not by an LLM
- Agents produce structured SignalContribution objects, not free text
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

# Auto-load .env from project root
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parents[3] / ".env"
    if _env_path.exists():
        load_dotenv(_env_path)
except ImportError:
    pass

from ato_hedge_fund.agents.state import (
    AgentState,
    SignalContribution,
    AgentSignal,
)
from ato_hedge_fund.agents.prompts import AGENT_REGISTRY, DEFAULT_AGENTS

logger = logging.getLogger("ato_hedge_fund.agents")


class AgentRunner:
    """Runs investor persona agents and collects their contributions.

    This is a simplified runner that doesn't require LangGraph for the basic
    case. For production, swap to LangGraph for parallel agent execution.

    Usage:
        runner = AgentRunner(agent_names=["druckenmiller", "taleb", "technical_analyst"])
        state = AgentState(task="Analyze EURUSD", symbols=["EURUSD=X"])
        state.pattern_context = {...}  # from PatternDetector
        state.market_data = {...}      # from data client
        state = runner.run(state)
        # state.contributions has all agent contributions
    """

    def __init__(
        self,
        agent_names: list[str] | None = None,
        llm_client: Any = None,
    ) -> None:
        self.agent_names = agent_names or DEFAULT_AGENTS
        self._llm_client = llm_client
        self._llm_model: str | None = None

    def _get_client(self):
        """Get or create LLM client.

        Priority:
        1. Ollama Cloud (open models, OpenAI-compatible endpoint)
        2. Anthropic Claude
        3. OpenAI GPT-4o
        4. None (agents return neutral signals)
        """
        if self._llm_client is not None:
            return self._llm_client

        # Try Ollama Cloud first (OpenAI-compatible)
        ollama_key = os.environ.get("OLLAMA_API_KEY", "")
        if ollama_key:
            try:
                from openai import OpenAI
                self._llm_client = OpenAI(
                    api_key=ollama_key,
                    base_url=os.environ.get(
                        "OLLAMA_BASE_URL", "https://ollama.com/v1"
                    ),
                )
                self._llm_model = os.environ.get(
                    "OLLAMA_MODEL", "qwen3.5:397b-cloud"
                )
                logger.info("Using Ollama Cloud LLM (model=%s)", self._llm_model)
                return self._llm_client
            except ImportError:
                pass

        # Try Anthropic
        try:
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            if api_key:
                import anthropic
                self._llm_client = anthropic.Anthropic(api_key=api_key)
                return self._llm_client
        except ImportError:
            pass

        # Try OpenAI
        try:
            api_key = os.environ.get("OPENAI_API_KEY", "")
            if api_key:
                from openai import OpenAI
                self._llm_client = OpenAI(api_key=api_key)
                return self._llm_client
        except ImportError:
            pass

        logger.warning("No LLM client available — agents will return neutral signals")
        return None

    def run(self, state: AgentState) -> AgentState:
        """Run all agents and collect their contributions."""
        client = self._get_client()

        for symbol in state.symbols:
            for agent_name in self.agent_names:
                if agent_name not in AGENT_REGISTRY:
                    logger.warning("Unknown agent: %s", agent_name)
                    continue

                config = AGENT_REGISTRY[agent_name]
                contribution = self._run_agent(
                    agent_name=agent_name,
                    prompt=config["prompt"],
                    symbol=symbol,
                    state=state,
                    client=client,
                    model=config.get("model"),
                )
                state.contributions.append(contribution)

        return state

    def _run_agent(
        self,
        agent_name: str,
        prompt: str,
        symbol: str,
        state: AgentState,
        client: Any = None,
        model: str | None = None,
    ) -> SignalContribution:
        """Run a single agent and parse its output into a SignalContribution."""
        if client is None:
            return SignalContribution(
                agent_name=agent_name,
                symbol=symbol,
                signal=AgentSignal.NEUTRAL,
                confidence=0.0,
                rationale="No LLM client available",
            )

        # Build context message
        context = self._build_context(symbol, state)

        user_message = f"""Analyze {symbol} and provide a trading assessment.

Context:
{context}

Respond as a JSON object with these exact keys:
{{
    "signal": "bullish" | "bearish" | "neutral",
    "confidence": 0.0-1.0,
    "rationale": "concise explanation (1-3 sentences)",
    "key_levels": {{
        "support": <float or null>,
        "resistance": <float or null>,
        "pivot": <float or null>
    }}
}}
"""

        try:
            response = self._call_llm(client, prompt, user_message, model=model)
            return self._parse_response(agent_name, symbol, response)
        except Exception as e:
            logger.error("Agent %s failed for %s: %s", agent_name, symbol, e)
            return SignalContribution(
                agent_name=agent_name,
                symbol=symbol,
                signal=AgentSignal.NEUTRAL,
                confidence=0.0,
                rationale=f"Agent error: {e}",
            )

    def _build_context(self, symbol: str, state: AgentState) -> str:
        """Build market + pattern context for the agent."""
        parts = []

        # Market data
        if state.market_data.get(symbol):
            md = state.market_data[symbol]
            parts.append(f"Price: {md.get('price', 'N/A')}")
            parts.append(f"HTF trend: {md.get('htf_trend', 'N/A')}")
            parts.append(f"MTF structure: {md.get('mtf_structure', 'N/A')}")

        # Pattern context
        if state.pattern_context.get(symbol):
            pc = state.pattern_context[symbol]
            patterns_found = [k for k, v in pc.items() if v is True]
            if patterns_found:
                parts.append(f"Patterns detected: {', '.join(patterns_found)}")
            levels = pc.get("key_levels", {})
            if levels:
                parts.append(f"Key levels: {levels}")

        return "\n".join(parts) if parts else "No additional context available."

    def _call_llm(self, client: Any, system_prompt: str, user_message: str, model: str | None = None) -> str:
        """Call the LLM client with system + user messages.

        Args:
            client: LLM client (OpenAI-compatible or Anthropic)
            system_prompt: System prompt for the agent persona
            user_message: User message with market context
            model: Per-agent model override. If None, uses default for client type.
        """
        # Anthropic
        if hasattr(client, "messages") and hasattr(client.messages, "create"):
            response = client.messages.create(
                model=model or "claude-sonnet-4-20250514",
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
            )
            return response.content[0].text

        # OpenAI-compatible (OpenAI, Ollama Cloud, etc.)
        if hasattr(client, "chat") and hasattr(client.chat, "completions"):
            use_model = model or self._llm_model or "gpt-4o"
            response = client.chat.completions.create(
                model=use_model,
                max_tokens=1024,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            )
            return response.choices[0].message.content

        raise ValueError(f"Unknown client type: {type(client)}")

    def _parse_response(
        self,
        agent_name: str,
        symbol: str,
        response: str,
    ) -> SignalContribution:
        """Parse LLM response into SignalContribution."""
        try:
            # Try to extract JSON from response
            text = response.strip()
            if text.startswith("```"):
                # Strip markdown code blocks
                lines = text.split("\n")
                text = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])

            data = json.loads(text)

            signal_str = data.get("signal", "neutral").lower()
            signal = AgentSignal(signal_str) if signal_str in ["bullish", "bearish", "neutral"] else AgentSignal.NEUTRAL

            confidence = float(data.get("confidence", 0.0))
            confidence = max(0.0, min(1.0, confidence))

            return SignalContribution(
                agent_name=agent_name,
                symbol=symbol,
                signal=signal,
                confidence=confidence,
                rationale=data.get("rationale", ""),
                key_levels={
                    k: v for k, v in data.get("key_levels", {}).items()
                    if v is not None
                },
            )
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("Failed to parse agent %s response: %s", agent_name, e)
            return SignalContribution(
                agent_name=agent_name,
                symbol=symbol,
                signal=AgentSignal.NEUTRAL,
                confidence=0.0,
                rationale=f"Parse error: {e}",
            )
