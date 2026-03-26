from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np


class Role(Enum):
    RETAILER = 0
    WHOLESALER = 1
    DISTRIBUTOR = 2
    FACTORY = 3


class DemandPattern(Enum):
    STEP = "step"
    RANDOM = "random"
    SEASONAL = "seasonal"
    SPIKE = "spike"


class DisruptionType(Enum):
    NODE_FAILURE = "node_failure"
    CAPACITY_REDUCTION = "capacity_reduction"
    DEMAND_SPIKE = "demand_spike"
    LEAD_TIME_JITTER = "lead_time_jitter"


@dataclass
class DisruptionEvent:
    disruption_type: DisruptionType
    target_node: str
    start_week: int
    duration: int
    magnitude: float = 1.0

    @property
    def end_week(self) -> int:
        return self.start_week + self.duration

    def is_active(self, week: int) -> bool:
        return self.start_week <= week < self.end_week


class DisruptionEngine:
    def __init__(self) -> None:
        self.events: List[DisruptionEvent] = []

    def schedule(self, event: DisruptionEvent) -> None:
        self.events.append(event)

    def clear(self) -> None:
        self.events.clear()

    def apply(self, nodes: Dict[str, "SupplyChainNode"], week: int) -> None:
        for node in nodes.values():
            node.is_active = True
            node.max_capacity = node.base_capacity

        for event in self.events:
            if not event.is_active(week):
                continue
            node = nodes.get(event.target_node)
            if node is None:
                continue
            if event.disruption_type == DisruptionType.NODE_FAILURE:
                node.is_active = False
            elif event.disruption_type == DisruptionType.CAPACITY_REDUCTION:
                node.max_capacity = min(node.max_capacity, node.base_capacity * event.magnitude)

    def get_demand_multiplier(self, node_id: str, week: int) -> float:
        multiplier = 1.0
        for event in self.events:
            if (
                event.target_node == node_id
                and event.disruption_type == DisruptionType.DEMAND_SPIKE
                and event.is_active(week)
            ):
                multiplier *= event.magnitude
        return multiplier

    def get_lead_time_jitter(self, node_id: str, week: int) -> int:
        extra = 0
        for event in self.events:
            if (
                event.target_node == node_id
                and event.disruption_type == DisruptionType.LEAD_TIME_JITTER
                and event.is_active(week)
            ):
                extra = max(extra, int(event.magnitude))
        return extra

    def active_summary(self, week: int) -> List[str]:
        return [
            f"{event.disruption_type.value}:{event.target_node}"
            for event in self.events
            if event.is_active(week)
        ]


@dataclass
class SupplyChainNode:
    node_id: str
    role: Role
    holding_cost: float = 0.5
    backlog_cost: float = 1.0
    base_lead_time: int = 2
    initial_inventory: float = 12.0
    base_capacity: float = 20.0
    inventory: float = 12.0
    backlog: float = 0.0
    is_active: bool = True
    max_capacity: float = 20.0
    shipment_pipeline: List[float] = field(default_factory=list)
    cumulative_cost: float = 0.0
    order_history: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.inventory = self.initial_inventory
        self.max_capacity = self.base_capacity
        if not self.shipment_pipeline:
            self.shipment_pipeline = [4.0] * self.base_lead_time

    @property
    def pipeline_sum(self) -> float:
        return float(sum(self.shipment_pipeline))

    def receive_shipment(self) -> None:
        incoming = self.shipment_pipeline.pop(0)
        self.shipment_pipeline.append(0.0)
        self.inventory += incoming

    def state(self) -> np.ndarray:
        return np.array(
            [
                self.inventory,
                self.backlog,
                self.pipeline_sum,
                float(self.role.value),
            ],
            dtype=np.float32,
        )

    def process_demand(self, demand: float) -> float:
        effective = demand + self.backlog
        shipped = min(effective, self.inventory)
        self.inventory -= shipped
        self.backlog = effective - shipped
        self.cumulative_cost += self.holding_cost * self.inventory + self.backlog_cost * self.backlog
        return shipped

    def place_order(self, amount: float) -> float:
        clamped = max(0.0, min(float(amount), self.max_capacity))
        self.order_history.append(clamped)
        return clamped

    def reset(self) -> None:
        self.inventory = self.initial_inventory
        self.backlog = 0.0
        self.is_active = True
        self.max_capacity = self.base_capacity
        self.shipment_pipeline = [4.0] * self.base_lead_time
        self.cumulative_cost = 0.0
        self.order_history.clear()


class SupplyChainGraph:
    ROLE_ORDER = [Role.RETAILER, Role.WHOLESALER, Role.DISTRIBUTOR, Role.FACTORY]

    def __init__(
        self,
        nodes_per_role: Dict[Role, int],
        holding_cost: float,
        backlog_cost: float,
        lead_time: int,
    ) -> None:
        self.nodes: Dict[str, SupplyChainNode] = {}
        self._upstream: Dict[str, List[str]] = {}
        self._downstream: Dict[str, List[str]] = {}
        self._build(nodes_per_role, holding_cost, backlog_cost, lead_time)

    def _build(
        self,
        nodes_per_role: Dict[Role, int],
        holding_cost: float,
        backlog_cost: float,
        lead_time: int,
    ) -> None:
        role_nodes: Dict[Role, List[str]] = {}
        for role in self.ROLE_ORDER:
            role_nodes[role] = []
            for idx in range(nodes_per_role.get(role, 1)):
                node_id = f"{role.name.lower()}_{idx}"
                node = SupplyChainNode(
                    node_id=node_id,
                    role=role,
                    holding_cost=holding_cost,
                    backlog_cost=backlog_cost,
                    base_lead_time=lead_time,
                )
                self.nodes[node_id] = node
                self._upstream[node_id] = []
                self._downstream[node_id] = []
                role_nodes[role].append(node_id)

        for idx in range(len(self.ROLE_ORDER) - 1):
            downstream_role = self.ROLE_ORDER[idx]
            upstream_role = self.ROLE_ORDER[idx + 1]
            downstream_ids = role_nodes[downstream_role]
            upstream_ids = role_nodes[upstream_role]
            for pos, downstream_id in enumerate(downstream_ids):
                upstream_id = upstream_ids[pos % len(upstream_ids)]
                self._upstream[downstream_id].append(upstream_id)
                self._downstream[upstream_id].append(downstream_id)

    def get_upstream(self, node_id: str) -> List[SupplyChainNode]:
        return [self.nodes[nid] for nid in self._upstream[node_id]]

    def get_downstream(self, node_id: str) -> List[SupplyChainNode]:
        return [self.nodes[nid] for nid in self._downstream[node_id]]

    def nodes_by_role(self, role: Role) -> List[SupplyChainNode]:
        return [node for node in self.nodes.values() if node.role == role]

    def reset(self) -> None:
        for node in self.nodes.values():
            node.reset()


def generate_demand(pattern: DemandPattern, max_weeks: int) -> List[float]:
    if pattern == DemandPattern.STEP:
        return [4.0] * min(4, max_weeks) + [8.0] * max(0, max_weeks - 4)
    if pattern == DemandPattern.RANDOM:
        return [float(random.randint(2, 10)) for _ in range(max_weeks)]
    if pattern == DemandPattern.SEASONAL:
        return [float(6.0 + 2.0 * np.sin(2 * np.pi * t / 26.0)) for t in range(max_weeks)]
    if pattern == DemandPattern.SPIKE:
        demand = [4.0] * max_weeks
        for week in (10, 25, 40):
            if week < max_weeks:
                demand[week] = 20.0
        return demand
    return [4.0] * max_weeks


class NetworkedBeerGame:
    def __init__(
        self,
        nodes_per_role: Optional[Dict[Role, int]] = None,
        holding_cost: float = 0.5,
        backlog_cost: float = 1.0,
        lead_time: int = 2,
        max_weeks: int = 52,
        demand_pattern: DemandPattern = DemandPattern.STEP,
    ) -> None:
        if nodes_per_role is None:
            nodes_per_role = {role: 1 for role in Role}
        self.graph = SupplyChainGraph(
            nodes_per_role=nodes_per_role,
            holding_cost=holding_cost,
            backlog_cost=backlog_cost,
            lead_time=lead_time,
        )
        self.disruption_engine = DisruptionEngine()
        self.max_weeks = max_weeks
        self.demand_pattern = demand_pattern
        self.week = 0
        self.prev_total_cost = 0.0
        self.total_cost = 0.0
        self.demand_sequence: List[float] = []
        self.history: Dict[str, List] | Dict[str, Dict[str, List[float]]] = {}

    @property
    def nodes(self) -> Dict[str, SupplyChainNode]:
        return self.graph.nodes

    @property
    def node_ids(self) -> List[str]:
        return list(self.graph.nodes.keys())

    @property
    def state_dim(self) -> int:
        return self.get_state_dim()

    def get_state(self, node_id: str) -> np.ndarray:
        return self.graph.nodes[node_id].state()

    def get_state_dim(self) -> int:
        sample_id = self.node_ids[0]
        return int(self.get_state(sample_id).shape[0])

    def _all_states(self) -> Dict[str, np.ndarray]:
        return {node_id: self.get_state(node_id) for node_id in self.node_ids}

    def reset(self) -> Dict[str, np.ndarray]:
        self.week = 0
        self.prev_total_cost = 0.0
        self.total_cost = 0.0
        self.graph.reset()
        self.disruption_engine.clear()
        self.demand_sequence = generate_demand(self.demand_pattern, self.max_weeks)
        self.history = {
            node_id: {"orders": [], "inventory": [], "backlog": []}
            for node_id in self.node_ids
        }
        self.history["system_cost"] = []
        self.history["demand"] = []
        return self._all_states()

    def step(
        self,
        actions: Dict[str, float],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, dict]:
        if self.week >= self.max_weeks:
            raise RuntimeError("Episode already complete. Call reset() before step().")

        self.prev_total_cost = self.total_cost
        self.disruption_engine.apply(self.graph.nodes, self.week)

        for node in self.graph.nodes.values():
            if node.is_active:
                node.receive_shipment()

        base_demand = self.demand_sequence[self.week]
        self.history["demand"].append(base_demand)

        incoming_by_node: Dict[str, float] = {}
        for retailer in self.graph.nodes_by_role(Role.RETAILER):
            incoming_by_node[retailer.node_id] = (
                base_demand
                * self.disruption_engine.get_demand_multiplier(retailer.node_id, self.week)
            )

        for role in SupplyChainGraph.ROLE_ORDER:
            for node in self.graph.nodes_by_role(role):
                if not node.is_active:
                    self._record_node_history(node.node_id, actions.get(node.node_id, 0.0))
                    continue

                incoming = incoming_by_node.get(node.node_id, 0.0)
                shipped = node.process_demand(incoming)

                downstream = self.graph.get_downstream(node.node_id)
                if downstream:
                    per_downstream = shipped / len(downstream)
                    for downstream_node in downstream:
                        self._schedule_shipment(downstream_node, per_downstream)

                order = node.place_order(actions.get(node.node_id, 0.0))

                if role == Role.FACTORY:
                    self._schedule_shipment(node, order)
                else:
                    upstream = self.graph.get_upstream(node.node_id)
                    if upstream:
                        per_upstream = order / len(upstream)
                        for upstream_node in upstream:
                            incoming_by_node[upstream_node.node_id] = (
                                incoming_by_node.get(upstream_node.node_id, 0.0) + per_upstream
                            )

                self._record_node_history(node.node_id, order)

        self.total_cost = sum(node.cumulative_cost for node in self.graph.nodes.values())
        self.history["system_cost"].append(self.total_cost)
        rewards = self._compute_rewards(actions)

        self.week += 1
        done = self.week >= self.max_weeks
        info = {
            "week": self.week,
            "total_cost": self.total_cost,
            "disruptions": self.disruption_engine.active_summary(self.week - 1),
        }
        return self._all_states(), rewards, done, info

    def _schedule_shipment(self, node: SupplyChainNode, amount: float) -> None:
        extra_delay = self.disruption_engine.get_lead_time_jitter(node.node_id, self.week)
        arrival_index = len(node.shipment_pipeline) - 1 + extra_delay
        if arrival_index >= len(node.shipment_pipeline):
            node.shipment_pipeline.extend([0.0] * (arrival_index - len(node.shipment_pipeline) + 1))
        node.shipment_pipeline[arrival_index] += amount

    def _record_node_history(self, node_id: str, order: float) -> None:
        node = self.graph.nodes[node_id]
        self.history[node_id]["orders"].append(float(order))
        self.history[node_id]["inventory"].append(float(node.inventory))
        self.history[node_id]["backlog"].append(float(node.backlog))

    def _compute_rewards(self, actions: Dict[str, float]) -> Dict[str, float]:
        rewards: Dict[str, float] = {}
        delta_cost = self.total_cost - self.prev_total_cost
        n_nodes = max(len(self.graph.nodes), 1)
        for node_id, node in self.graph.nodes.items():
            local_cost = node.holding_cost * node.inventory + node.backlog_cost * node.backlog
            prev_order = node.order_history[-2] if len(node.order_history) >= 2 else 4.0
            current_order = float(actions.get(node_id, 0.0))
            bullwhip_penalty = (current_order - prev_order) ** 2
            rewards[node_id] = -(
                0.6 * local_cost
                + 0.2 * bullwhip_penalty
                + 0.2 * (delta_cost / n_nodes)
            )
        return rewards
