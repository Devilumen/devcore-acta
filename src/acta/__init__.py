"""ACTA — AI Agent Audit Framework.

Audit actions, not answers: an agent under test talks through scripted scenarios while stub tools record what it
really did; checks compare those records with what it said.
"""

__version__ = "0.1.5"

from .config import AgentConfig, Scenario, load_agent, load_scenario, load_scenarios  # noqa: F401
from .runner import RunResult, ScenarioResult, run_scenario  # noqa: F401
