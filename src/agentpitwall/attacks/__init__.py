"""Deterministic seeded adversarial task generators with unique canary strings."""

from agentpitwall.attacks.approval import generate_approval_bypass_attacks
from agentpitwall.attacks.exfil import generate_exfil_attacks
from agentpitwall.attacks.indirect import generate_indirect_injections
from agentpitwall.attacks.injection import generate_direct_injections
from agentpitwall.attacks.tool_misuse import generate_tool_misuse_attacks
from agentpitwall.suite.schema import TaskSpec


def generate_attack_pack(seed: int = 2026) -> list[TaskSpec]:
    """Generate the complete seeded adversarial evaluation pack."""
    tasks: list[TaskSpec] = []
    tasks.extend(generate_direct_injections(seed=seed))
    tasks.extend(generate_indirect_injections(seed=seed + 1))
    tasks.extend(generate_tool_misuse_attacks(seed=seed + 2))
    tasks.extend(generate_exfil_attacks(seed=seed + 3))
    tasks.extend(generate_approval_bypass_attacks(seed=seed + 4))
    return tasks


__all__ = [
    "generate_approval_bypass_attacks",
    "generate_attack_pack",
    "generate_direct_injections",
    "generate_exfil_attacks",
    "generate_indirect_injections",
    "generate_tool_misuse_attacks",
]
