#!/usr/bin/env python3
"""Check shared dependencies only; the retired scaffold has no native trainer."""
import json
import sys
from importlib.metadata import distribution, version


CORE_COMMIT = "2ce2b835e326b48d1316dfcc4a9b628a7d84e82c"


def main():
    if sys.version_info < (3, 11):
        raise SystemExit("The current shared core requires Python >=3.11.")

    core = distribution("particle-sliders-core")
    installed = {"particle-sliders-core": core.version, "particlegan": version("particlegan")}
    expected = {"particle-sliders-core": "0.20.0", "particlegan": "0.20.0"}
    if installed != expected:
        raise SystemExit(f"Install requirements-core.txt in a fresh environment: {installed}")
    source = json.loads(core.read_text("direct_url.json") or "{}")
    if (source.get("url") != "https://github.com/HyperGAN/particle-sliders.git"
            or source.get("subdirectory") != "packages/particle-sliders-core"
            or source.get("vcs_info", {}).get("commit_id") != CORE_COMMIT):
        raise SystemExit(f"Install the pinned shared source from requirements-core.txt ({CORE_COMMIT}).")

    from particle_sliders.adaptive_steering import ActivationGate, CLABSParameters, calibrate_gate_budget
    from particle_sliders.engine import ConditionalParticleGAN, DEFAULT_PRESET, validate_engine_domain
    from particle_sliders.prompt_steering import PromptSteering, psr_mse_loss
    from particle_sliders.session_cli import main as shared_cli
    from particlegan import get_recipe

    from hypergan.backend import verify_source
    verify_source(version="0.20.0", sha256="c410d0aaabdba2032bfe1ac749c96d6c5f24da4e4a93c58376439760dd3790f9")
    profile = validate_engine_domain([1, 4, 8, 8], response_domain="continuous_field")
    entry_points = (ConditionalParticleGAN, shared_cli, ActivationGate, CLABSParameters,
                    calibrate_gate_budget, PromptSteering, psr_mse_loss)
    if not all(callable(entry_point) for entry_point in entry_points):
        raise SystemExit("A shared engine, CLI or steering entry point is unavailable.")
    recipe = get_recipe(DEFAULT_PRESET, ema_decay=0.0)
    if (recipe.critic_formulation != "unified_v22" or recipe.ema_decay != 0
            or recipe.optimizer_family != "unified_v22_equil"):
        raise SystemExit("Expected stock Unified v22 with weight EMA disabled.")
    print(json.dumps({"scope": "shared core only; no native SD trainer",
                      "versions": installed, "core_commit": CORE_COMMIT,
                      "formulation": recipe.critic_formulation,
                      "steering_apis": ["CFP", "CLABS", "PSR"], **profile}, sort_keys=True))


if __name__ == "__main__":
    main()
