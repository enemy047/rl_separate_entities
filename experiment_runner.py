from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Iterable

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover - depends on local environment
    raise SystemExit(
        "PyTorch is required to run experiment_runner.py. "
        "Install the project dependencies first."
    ) from exc


@dataclass(frozen=True)
class EventSpec:
    event_type: str
    target_node: str
    start_week: int
    duration: int
    magnitude: float = 1.0


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    events: tuple[EventSpec, ...]

    @property
    def disruption_week(self) -> int | None:
        if not self.events:
            return None
        return min(event.start_week for event in self.events)


class CsvSink:
    def __init__(self, path: Path, fieldnames: list[str]):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seeded train/eval experiment runner for the networked Beer Game."
    )
    parser.add_argument(
        "--codebase-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory containing environment.py, agents.py, metrics.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd() / "artifacts" / datetime.now().strftime("%Y%m%d_%H%M%S"),
        help="Directory to store checkpoints and CSV outputs.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=10,
        help="Number of training seeds to run if --seeds is not provided.",
    )
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="Starting seed when generating a contiguous seed range.",
    )

    parser.add_argument(
    "--training-mode",
    choices=["baseline_only", "mixed", "curriculum"],
    default="baseline_only",
    help="Controls whether agent sees disruptions during training.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit seed list. Overrides --num-seeds and --seed-offset.",
    )
    parser.add_argument("--train-episodes", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--nodes-per-role", type=int, default=1)
    parser.add_argument("--max-weeks", type=int, default=52)
    parser.add_argument("--lead-time", type=int, default=2)
    parser.add_argument("--holding-cost", type=float, default=0.5)
    parser.add_argument("--backlog-cost", type=float, default=1.0)
    parser.add_argument("--demand", type=str, default="step")
    parser.add_argument(
        "--train-scenarios",
        nargs="+",
        default=["baseline"],
        help="Scenario names used during training. Multiple names are supported.",
    )
    parser.add_argument(
        "--eval-scenarios",
        nargs="+",
        default=[
            "baseline",
            "factory_capacity_loss",
            "retailer_demand_spike",
            "wholesaler_lead_time_jitter",
            "distributor_node_failure",
            "compound_shock",
        ],
        help="Scenario names used during evaluation. Use 'all' for every known scenario.",
    )
    parser.add_argument(
        "--train-scenario-strategy",
        choices=["round_robin", "random"],
        default="round_robin",
        help="How to choose among multiple training scenarios.",
    )
    parser.add_argument(
        "--scenario-file",
        type=Path,
        default=None,
        help="Optional JSON file that adds or overrides scenario definitions.",
    )
    return parser.parse_args()


def default_scenarios() -> dict[str, ScenarioSpec]:
    return {
        "baseline": ScenarioSpec(
            name="baseline",
            description="No disruption; nominal operating condition.",
            events=(),
        ),
        "factory_capacity_loss": ScenarioSpec(
            name="factory_capacity_loss",
            description="Factory 0 loses 60% of capacity for 8 weeks.",
            events=(
                EventSpec(
                    event_type="capacity_reduction",
                    target_node="factory_0",
                    start_week=20,
                    duration=8,
                    magnitude=0.4,
                ),
            ),
        ),
        "retailer_demand_spike": ScenarioSpec(
            name="retailer_demand_spike",
            description="Retailer 0 experiences a temporary customer demand spike.",
            events=(
                EventSpec(
                    event_type="demand_spike",
                    target_node="retailer_0",
                    start_week=12,
                    duration=4,
                    magnitude=2.5,
                ),
            ),
        ),
        "wholesaler_lead_time_jitter": ScenarioSpec(
            name="wholesaler_lead_time_jitter",
            description="Wholesaler 0 sees temporary lead-time jitter.",
            events=(
                EventSpec(
                    event_type="lead_time_jitter",
                    target_node="wholesaler_0",
                    start_week=18,
                    duration=10,
                    magnitude=2.0,
                ),
            ),
        ),
        "distributor_node_failure": ScenarioSpec(
            name="distributor_node_failure",
            description="Distributor 0 fails temporarily and then recovers.",
            events=(
                EventSpec(
                    event_type="node_failure",
                    target_node="distributor_0",
                    start_week=15,
                    duration=6,
                    magnitude=1.0,
                ),
            ),
        ),
        "compound_shock": ScenarioSpec(
            name="compound_shock",
            description="Compound disruption with demand surge and upstream capacity loss.",
            events=(
                EventSpec(
                    event_type="demand_spike",
                    target_node="retailer_0",
                    start_week=10,
                    duration=5,
                    magnitude=2.0,
                ),
                EventSpec(
                    event_type="capacity_reduction",
                    target_node="factory_0",
                    start_week=14,
                    duration=10,
                    magnitude=0.5,
                ),
            ),
        ),
    }


def load_scenarios(args: argparse.Namespace) -> dict[str, ScenarioSpec]:
    scenarios = default_scenarios()
    if args.scenario_file is None:
        return scenarios

    payload = json.loads(args.scenario_file.read_text(encoding="utf-8"))
    for name, raw in payload.items():
        events = tuple(
            EventSpec(
                event_type=event["event_type"],
                target_node=event["target_node"],
                start_week=int(event["start_week"]),
                duration=int(event["duration"]),
                magnitude=float(event.get("magnitude", 1.0)),
            )
            for event in raw.get("events", [])
        )
        scenarios[name] = ScenarioSpec(
            name=name,
            description=raw.get("description", name),
            events=events,
        )
    return scenarios


def resolve_seed_list(args: argparse.Namespace) -> list[int]:
    if args.seeds:
        return list(args.seeds)
    return list(range(args.seed_offset, args.seed_offset + max(args.num_seeds, 10)))


def resolve_scenario_names(
    names: list[str],
    scenarios: dict[str, ScenarioSpec],
) -> list[str]:
    if "all" in names:
        return list(scenarios.keys())

    unknown = sorted(name for name in names if name not in scenarios)
    if unknown:
        known = ", ".join(sorted(scenarios))
        raise SystemExit(
            f"Unknown scenario(s): {', '.join(unknown)}. Known scenarios: {known}"
        )
    return names


def import_modules(codebase_dir: Path) -> tuple[Any, Any, Any]:
    codebase_dir = codebase_dir.expanduser().resolve()
    required = ["environment.py", "agents.py", "metrics.py"]
    missing = [name for name in required if not (codebase_dir / name).exists()]
    if missing:
        raise SystemExit(
            f"Missing required module(s) in {codebase_dir}: {', '.join(missing)}"
        )

    path_str = str(codebase_dir)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

    environment = importlib.import_module("environment")
    agents = importlib.import_module("agents")
    metrics = importlib.import_module("metrics")
    return environment, agents, metrics


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - depends on local environment
        torch.cuda.manual_seed_all(seed)


def build_env(args: argparse.Namespace, environment: Any) -> Any:
    nodes_per_role = {role: args.nodes_per_role for role in environment.Role}
    demand_pattern = environment.DemandPattern[args.demand.upper()]
    return environment.NetworkedBeerGame(
        nodes_per_role=nodes_per_role,
        holding_cost=args.holding_cost,
        backlog_cost=args.backlog_cost,
        lead_time=args.lead_time,
        max_weeks=args.max_weeks,
        demand_pattern=demand_pattern,
    )


def build_agent_manager(env: Any, agents: Any) -> Any:
    manager = agents.AgentManager()
    role_agents: dict[Any, Any] = {}
    for node_id, node in env.nodes.items():
        if node.role not in role_agents:
            role_agents[node.role] = agents.DQNAgent(
                role=node.role,
                state_size=4,
                action_size=21,
                hidden=256,
            )
        manager.register(node_id, role_agents[node.role])
    return manager


def unique_dqn_agents(agent_manager: Any, agents: Any) -> list[Any]:
    seen: set[int] = set()
    result: list[Any] = []
    for agent in agent_manager._agents.values():
        if isinstance(agent, agents.DQNAgent) and id(agent) not in seen:
            seen.add(id(agent))
            result.append(agent)
    return result


def build_node_ids_by_tier(env: Any) -> dict[str, list[str]]:
    return {
        role.name.lower(): [node_id for node_id, node in env.nodes.items() if node.role == role]
        for role in env.graph.ROLE_ORDER
    }


def schedule_scenario(env: Any, scenario: ScenarioSpec, environment: Any) -> None:
    for event in scenario.events:
        env.disruption_engine.schedule(
            environment.DisruptionEvent(
                disruption_type=environment.DisruptionType(event.event_type),
                target_node=event.target_node,
                start_week=event.start_week,
                duration=event.duration,
                magnitude=event.magnitude,
            )
        )


def choose_training_scenario(
    episode_index: int,
    scenario_names: list[str],
    scenarios: dict[str, ScenarioSpec],
    strategy: str,
    training_mode: str,
    total_episodes: int,
) -> ScenarioSpec:

        # 1. Train ONLY on baseline
    if training_mode == "baseline_only":
        return scenarios["baseline"]

    # 2. Train on mixed scenarios
    if training_mode == "mixed":
        available = [s for s in scenario_names if s != "baseline"]
        return scenarios[random.choice(available)]

    # 3. Curriculum: first baseline, then disruptions
    if training_mode == "curriculum":
        if episode_index < int(0.6 * total_episodes):
            return scenarios["baseline"]
        else:
            return scenarios[random.choice(scenario_names)]


def replay_unique(agent_manager: Any, agents: Any) -> list[float]:
    losses: list[float] = []
    for agent in unique_dqn_agents(agent_manager, agents):
        loss = agent.replay()
        if loss is not None:
            losses.append(float(loss))
    return losses


def decay_unique(agent_manager: Any, agents: Any) -> None:
    for agent in unique_dqn_agents(agent_manager, agents):
        agent.decay_epsilon()


def freeze_for_evaluation(agent_manager: Any, agents: Any) -> None:
    for agent in unique_dqn_agents(agent_manager, agents):
        agent.epsilon = 0.0


def save_role_checkpoints(agent_manager: Any, agents: Any, checkpoint_dir: Path) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for agent in unique_dqn_agents(agent_manager, agents):
        role_name = agent.role.name.lower()
        agent.save(str(checkpoint_dir / f"{role_name}_dqn.pt"))


def load_role_checkpoints(agent_manager: Any, agents: Any, checkpoint_dir: Path) -> None:
    for agent in unique_dqn_agents(agent_manager, agents):
        role_name = agent.role.name.lower()
        agent.load(str(checkpoint_dir / f"{role_name}_dqn.pt"))


def mean_or_none(values: Iterable[float | None]) -> float | None:
    clean = [value for value in values if value is not None]
    if not clean:
        return None
    return float(fmean(clean))


def summarize_episode(
    env: Any,
    metrics: Any,
    node_ids_by_tier: dict[str, list[str]],
    scenario: ScenarioSpec,
) -> dict[str, float | None]:
    return metrics.episode_summary(
        env.history,
        env.node_ids,
        node_ids_by_tier,
        disruption_week=scenario.disruption_week,
    )


def aggregate_seed_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_names = [
        "total_system_cost",
        "system_service_level",
        "bullwhip_retailer",
        "bullwhip_wholesaler",
        "bullwhip_distributor",
        "bullwhip_factory",
        "recovery_time_weeks",
    ]

    grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (int(row["seed"]), str(row["scenario"]))
        grouped.setdefault(key, []).append(row)

    summaries: list[dict[str, Any]] = []
    for (seed, scenario), group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "seed": seed,
            "scenario": scenario,
            "episodes": len(group_rows),
        }
        for metric in metric_names:
            values = [row.get(metric) for row in group_rows]
            summary[metric] = mean_or_none(values)
        summaries.append(summary)
    return summaries


def aggregate_scenario_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_names = [
        "total_system_cost",
        "system_service_level",
        "bullwhip_retailer",
        "bullwhip_wholesaler",
        "bullwhip_distributor",
        "bullwhip_factory",
        "recovery_time_weeks",
    ]

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["scenario"]), []).append(row)

    summaries: list[dict[str, Any]] = []
    for scenario, group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "scenario": scenario,
            "seeds": len(group_rows),
        }
        for metric in metric_names:
            values = [row.get(metric) for row in group_rows if row.get(metric) is not None]
            if values:
                summary[f"{metric}_mean"] = float(fmean(values))
                summary[f"{metric}_std"] = float(stdev(values)) if len(values) > 1 else 0.0
            else:
                summary[f"{metric}_mean"] = None
                summary[f"{metric}_std"] = None
        summaries.append(summary)
    return summaries


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_one_seed(
    seed: int,
    args: argparse.Namespace,
    scenarios: dict[str, ScenarioSpec],
    environment: Any,
    agents: Any,
    metrics: Any,
    training_sink: CsvSink,
    checkpoint_root: Path,
) -> None:
    print(f"[train] seed={seed} episodes={args.train_episodes}")
    set_global_seed(seed)
    env = build_env(args, environment)
    agent_manager = build_agent_manager(env, agents)
    node_ids_by_tier = build_node_ids_by_tier(env)
    checkpoints = checkpoint_root / f"seed_{seed}"

    for episode in range(args.train_episodes):
        training_scenario = choose_training_scenario(
            episode_index=episode,
            scenario_names=args.train_scenarios,
            scenarios=scenarios,
            strategy=args.train_scenario_strategy,
            training_mode=args.training_mode,
            total_episodes=args.train_episodes,
        )
        states = env.reset()
        schedule_scenario(env, training_scenario, environment)
        done = False
        losses: list[float] = []

        while not done:
            orders = agent_manager.act_all(states)
            next_states, rewards, done, _ = env.step(orders)
            agent_manager.remember_all(states, orders, rewards, next_states, done)
            losses.extend(replay_unique(agent_manager, agents))
            states = next_states

        decay_unique(agent_manager, agents)
        summary = summarize_episode(env, metrics, node_ids_by_tier, training_scenario)
        epsilon = unique_dqn_agents(agent_manager, agents)[0].epsilon
        training_sink.write(
            {
                "seed": seed,
                "episode": episode,
                "scenario": training_scenario.name,
                "mean_loss": round(mean_or_none(losses) or 0.0, 6),
                "epsilon": round(float(epsilon), 6),
                "total_system_cost": summary["total_system_cost"],
                "system_service_level": summary["system_service_level"],
                "bullwhip_retailer": summary["bullwhip_retailer"],
                "bullwhip_wholesaler": summary["bullwhip_wholesaler"],
                "bullwhip_distributor": summary["bullwhip_distributor"],
                "bullwhip_factory": summary["bullwhip_factory"],
                "recovery_time_weeks": summary["recovery_time_weeks"],
            }
        )

        if (episode + 1) % args.checkpoint_interval == 0 or episode == args.train_episodes - 1:
            save_role_checkpoints(agent_manager, agents, checkpoints)


def evaluate_one_seed(
    seed: int,
    args: argparse.Namespace,
    scenarios: dict[str, ScenarioSpec],
    environment: Any,
    agents: Any,
    metrics: Any,
    episode_sink: CsvSink,
    checkpoint_root: Path,
) -> list[dict[str, Any]]:
    print(f"[eval]  seed={seed} scenarios={len(args.eval_scenarios)} episodes={args.eval_episodes}")
    env = build_env(args, environment)
    agent_manager = build_agent_manager(env, agents)
    load_role_checkpoints(agent_manager, agents, checkpoint_root / f"seed_{seed}")
    freeze_for_evaluation(agent_manager, agents)
    node_ids_by_tier = build_node_ids_by_tier(env)

    seed_rows: list[dict[str, Any]] = []
    for scenario_index, scenario_name in enumerate(args.eval_scenarios):
        scenario = scenarios[scenario_name]
        for eval_episode in range(args.eval_episodes):
            eval_seed = seed * 10000 + scenario_index * 1000 + eval_episode
            set_global_seed(eval_seed)

            states = env.reset()
            schedule_scenario(env, scenario, environment)
            done = False

            while not done:
                orders = agent_manager.act_all(states)
                states, _, done, _ = env.step(orders)

            summary = summarize_episode(env, metrics, node_ids_by_tier, scenario)
            row = {
                "seed": seed,
                "scenario": scenario.name,
                "eval_episode": eval_episode,
                "eval_seed": eval_seed,
                "total_system_cost": summary["total_system_cost"],
                "system_service_level": summary["system_service_level"],
                "bullwhip_retailer": summary["bullwhip_retailer"],
                "bullwhip_wholesaler": summary["bullwhip_wholesaler"],
                "bullwhip_distributor": summary["bullwhip_distributor"],
                "bullwhip_factory": summary["bullwhip_factory"],
                "recovery_time_weeks": summary["recovery_time_weeks"],
            }
            episode_sink.write(row)
            seed_rows.append(row)

    return aggregate_seed_rows(seed_rows)


def scenario_manifest(scenarios: dict[str, ScenarioSpec], names: list[str]) -> dict[str, Any]:
    manifest: dict[str, Any] = {}
    for name in names:
        scenario = scenarios[name]
        manifest[name] = {
            "description": scenario.description,
            "events": [asdict(event) for event in scenario.events],
        }
    return manifest


def main() -> None:
    args = parse_args()
    scenarios = load_scenarios(args)
    args.train_scenarios = resolve_scenario_names(args.train_scenarios, scenarios)
    args.eval_scenarios = resolve_scenario_names(args.eval_scenarios, scenarios)
    seeds = resolve_seed_list(args)
    environment, agents, metrics = import_modules(args.codebase_dir)

    output_dir = args.output_dir.expanduser().resolve()
    checkpoint_root = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    write_json(
        output_dir / "run_config.json",
        {
            "codebase_dir": str(args.codebase_dir.expanduser().resolve()),
            "output_dir": str(output_dir),
            "seeds": seeds,
            "train_episodes": args.train_episodes,
            "eval_episodes": args.eval_episodes,
            "checkpoint_interval": args.checkpoint_interval,
            "nodes_per_role": args.nodes_per_role,
            "max_weeks": args.max_weeks,
            "lead_time": args.lead_time,
            "holding_cost": args.holding_cost,
            "backlog_cost": args.backlog_cost,
            "demand": args.demand,
            "train_scenarios": args.train_scenarios,
            "eval_scenarios": args.eval_scenarios,
            "train_scenario_strategy": args.train_scenario_strategy,
            "training_mode": args.training_mode,
        },
    )
    write_json(output_dir / "scenarios.json", scenario_manifest(scenarios, args.eval_scenarios))

    training_sink = CsvSink(
        output_dir / "training_episodes.csv",
        [
            "seed",
            "episode",
            "scenario",
            "mean_loss",
            "epsilon",
            "total_system_cost",
            "system_service_level",
            "bullwhip_retailer",
            "bullwhip_wholesaler",
            "bullwhip_distributor",
            "bullwhip_factory",
            "recovery_time_weeks",
        ],
    )
    eval_episode_sink = CsvSink(
        output_dir / "eval_episode_metrics.csv",
        [
            "seed",
            "scenario",
            "eval_episode",
            "eval_seed",
            "total_system_cost",
            "system_service_level",
            "bullwhip_retailer",
            "bullwhip_wholesaler",
            "bullwhip_distributor",
            "bullwhip_factory",
            "recovery_time_weeks",
        ],
    )
    eval_seed_sink = CsvSink(
        output_dir / "eval_seed_summary.csv",
        [
            "seed",
            "scenario",
            "episodes",
            "total_system_cost",
            "system_service_level",
            "bullwhip_retailer",
            "bullwhip_wholesaler",
            "bullwhip_distributor",
            "bullwhip_factory",
            "recovery_time_weeks",
        ],
    )

    try:
        all_seed_summaries: list[dict[str, Any]] = []
        for seed in seeds:
            train_one_seed(
                seed=seed,
                args=args,
                scenarios=scenarios,
                environment=environment,
                agents=agents,
                metrics=metrics,
                training_sink=training_sink,
                checkpoint_root=checkpoint_root,
            )
            seed_summaries = evaluate_one_seed(
                seed=seed,
                args=args,
                scenarios=scenarios,
                environment=environment,
                agents=agents,
                metrics=metrics,
                episode_sink=eval_episode_sink,
                checkpoint_root=checkpoint_root,
            )
            for row in seed_summaries:
                eval_seed_sink.write(row)
            all_seed_summaries.extend(seed_summaries)
    finally:
        training_sink.close()
        eval_episode_sink.close()
        eval_seed_sink.close()

    scenario_rows = aggregate_scenario_rows(all_seed_summaries)
    with (output_dir / "eval_scenario_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "seeds",
                "total_system_cost_mean",
                "total_system_cost_std",
                "system_service_level_mean",
                "system_service_level_std",
                "bullwhip_retailer_mean",
                "bullwhip_retailer_std",
                "bullwhip_wholesaler_mean",
                "bullwhip_wholesaler_std",
                "bullwhip_distributor_mean",
                "bullwhip_distributor_std",
                "bullwhip_factory_mean",
                "bullwhip_factory_std",
                "recovery_time_weeks_mean",
                "recovery_time_weeks_std",
            ],
        )
        writer.writeheader()
        writer.writerows(scenario_rows)

    print(f"Complete. Results written to {output_dir}")


if __name__ == "__main__":
    main()
