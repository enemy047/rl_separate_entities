from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def total_system_cost(history: Dict) -> float:
    costs = history.get("system_cost", [])
    return float(costs[-1]) if costs else 0.0


def service_level(history: Dict, node_ids: List[str]) -> float:
    if not node_ids:
        return 0.0
    levels: List[float] = []
    for node_id in node_ids:
        backlog = history.get(node_id, {}).get("backlog", [])
        if not backlog:
            continue
        zero_backlog = sum(1 for value in backlog if value <= 1e-9)
        levels.append(zero_backlog / len(backlog))
    return float(np.mean(levels)) if levels else 0.0


def bullwhip_ratio(orders: List[float], demands: List[float], epsilon: float = 1e-6) -> float:
    if len(orders) < 2:
        return 0.0
    order_var = float(np.var(orders))
    demand_var = float(np.var(demands)) if len(demands) > 1 else epsilon
    return order_var / max(demand_var, epsilon)


def bullwhip_by_role(history: Dict, node_ids_by_tier: Dict[str, List[str]]) -> Dict[str, float]:
    demand_series = history.get("demand", [])
    results: Dict[str, float] = {}
    for role_name, node_ids in node_ids_by_tier.items():
        ratios = []
        for node_id in node_ids:
            orders = history.get(node_id, {}).get("orders", [])
            if orders:
                ratios.append(bullwhip_ratio(orders, demand_series))
        results[role_name] = float(np.mean(ratios)) if ratios else 0.0
    return results


def recovery_time(
    history: Dict,
    disruption_week: int,
    stable_window: int = 5,
    tolerance: float = 0.05,
) -> Optional[int]:
    cost_history = history.get("system_cost", [])
    if disruption_week <= 0 or disruption_week >= len(cost_history):
        return None

    baseline_window = cost_history[max(0, disruption_week - stable_window):disruption_week]
    if not baseline_window:
        return None
    baseline = float(np.mean(baseline_window))

    for offset in range(disruption_week, len(cost_history) - stable_window + 1):
        window = cost_history[offset:offset + stable_window]
        window_mean = float(np.mean(window))
        if abs(window_mean - baseline) <= tolerance * max(abs(baseline), 1.0):
            return offset - disruption_week
    return None


def episode_summary(
    history: Dict,
    node_ids: List[str],
    node_ids_by_tier: Dict[str, List[str]],
    disruption_week: Optional[int] = None,
) -> Dict:
    bw = bullwhip_by_role(history, node_ids_by_tier)
    return {
        "total_system_cost": total_system_cost(history),
        "system_service_level": service_level(history, node_ids),
        "bullwhip_retailer": bw.get("retailer"),
        "bullwhip_wholesaler": bw.get("wholesaler"),
        "bullwhip_distributor": bw.get("distributor"),
        "bullwhip_factory": bw.get("factory"),
        "recovery_time_weeks": (
            recovery_time(history, disruption_week) if disruption_week is not None else None
        ),
    }
