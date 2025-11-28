"""
Two-Phase Equity Heuristic for Disaster Relief VRP

Implements the equity-focused heuristic from Huang et al. (2012):
- Phase 1: Deliver fraction b of all demands early using Z2-like approach
- Phase 2: Distribute remaining demand with delivery increases and append-node

This ensures equitable service across all demand nodes.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from copy import deepcopy
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import VRPInstance
from utils.route_generator import Route, RouteGenerator
from utils.metrics import MetricsCalculator, SolutionMetrics
from heuristics.local_search import LocalSearch
from heuristics.grasp import GRASPSolver


@dataclass
class TwoPhaseEquitySolution:
    """
    Container for two-phase equity heuristic results.
    
    Attributes:
        routes: Final routes
        phase1_routes: Routes from phase 1
        phase2_routes: Routes from phase 2
        objective_value: Final equity objective value
        beta: Beta parameter used
        service_threshold: Service level threshold from phase 1
        metrics: Solution metrics
        solve_time: Total solution time
    """
    routes: List[Route]
    phase1_routes: List[Route]
    phase2_routes: List[Route]
    objective_value: float
    beta: float
    service_threshold: float
    metrics: SolutionMetrics
    solve_time: float
    
    def __str__(self) -> str:
        return (f"Two-Phase Equity Solution:\n"
                f"  Objective (min s_max): {self.objective_value:.4f}\n"
                f"  Beta: {self.beta}\n"
                f"  Service threshold: {self.service_threshold:.4f}\n"
                f"  Phase 1 routes: {len(self.phase1_routes)}\n"
                f"  Phase 2 routes: {len(self.phase2_routes)}\n"
                f"  Total routes: {len(self.routes)}\n"
                f"  Solve time: {self.solve_time:.2f}s")


class EquityHeuristic:
    """
    Two-phase heuristic for equity-focused VRP.
    
    Based on Huang et al. (2012):
    
    Phase 1: Early Delivery
    - Deliver fraction β of each node's demand
    - Use efficacy-focused (Z2) construction
    - Determine feasible service threshold s
    
    Phase 2: Remaining Delivery
    - For nodes that can meet threshold: increase deliveries on existing routes
    - For others: append to routes or create new routes
    - Goal: minimize maximum service level
    """
    
    def __init__(self, instance: VRPInstance,
                 beta_values: List[float] = None,
                 max_time: int = 300,
                 seed: int = None,
                 verbose: bool = True):
        """
        Initialize equity heuristic.
        
        Args:
            instance: VRP problem instance
            beta_values: List of beta values to try [0.25, 0.5, 0.75]
            max_time: Maximum solution time
            seed: Random seed
            verbose: Print progress
        """
        self.instance = instance
        self.beta_values = beta_values or [0.25, 0.5, 0.75]
        self.max_time = max_time
        self.verbose = verbose
        
        if seed is not None:
            np.random.seed(seed)
        
        self.generator = RouteGenerator(instance)
        self.calculator = MetricsCalculator(instance)
        
        self.route_counter = 0
    
    def _create_route(self, depot: str, visits: List[str], 
                      deliveries: Dict[str, float] = None) -> Route:
        """Create route with specified deliveries"""
        if deliveries is None:
            deliveries = {n: self.instance.get_demand(n) for n in visits}
        
        cost = self.generator.calculate_route_cost(depot, visits)
        arrival_times = self.generator.calculate_arrival_times(depot, visits)
        load = sum(deliveries.values())
        
        route = Route(
            id=self.route_counter,
            depot=depot,
            visits=visits.copy(),
            deliveries=deliveries.copy(),
            cost=cost,
            arrival_times=arrival_times,
            load=load
        )
        self.route_counter += 1
        return route
    
    def calculate_service_levels(self, routes: List[Route]) -> Dict[str, float]:
        """Calculate service level for each node"""
        return self.calculator.calculate_service_levels(routes)
    
    def phase1_construct(self, beta: float, depot: str = None) -> Tuple[List[Route], Dict[str, float]]:
        """
        Phase 1: Construct initial routes delivering β fraction of demand.
        
        Uses efficacy-focused construction (minimize weighted arrival times).
        
        Args:
            beta: Fraction of demand to deliver in phase 1
            depot: Depot to use
            
        Returns:
            (routes, remaining_demands) tuple
        """
        if depot is None:
            depot = self.instance.depots[0]
        
        capacity = self.instance.truck_capacity
        
        # Calculate partial demands
        partial_demands = {
            node: beta * self.instance.get_demand(node)
            for node in self.instance.demand_nodes
        }
        
        remaining_demands = {
            node: (1 - beta) * self.instance.get_demand(node)
            for node in self.instance.demand_nodes
        }
        
        routes = []
        unserved = set(self.instance.demand_nodes)
        
        while unserved:
            current = depot
            route_visits = []
            route_deliveries = {}
            route_load = 0
            cumulative_time = 0
            
            while unserved:
                # Find best node to add (minimize weighted arrival time increase)
                best_node = None
                best_score = float('inf')
                
                for node in unserved:
                    demand = partial_demands[node]
                    if route_load + demand <= capacity:
                        travel_time = self.instance.get_distance(current, node)
                        arrival = cumulative_time + travel_time
                        # Score = arrival * demand (efficacy metric)
                        score = arrival * demand
                        
                        if score < best_score:
                            best_score = score
                            best_node = node
                
                if best_node is None:
                    break
                
                # Add node to route
                travel_time = self.instance.get_distance(current, best_node)
                cumulative_time += travel_time + self.instance.unloading_time
                
                route_visits.append(best_node)
                route_deliveries[best_node] = partial_demands[best_node]
                route_load += partial_demands[best_node]
                unserved.remove(best_node)
                current = best_node
            
            if route_visits:
                route = self._create_route(depot, route_visits, route_deliveries)
                routes.append(route)
        
        return routes, remaining_demands
    
    def determine_service_threshold(self, routes: List[Route]) -> float:
        """
        Determine feasible service level threshold from phase 1.
        
        The threshold is the maximum service level achievable
        given the phase 1 delivery pattern.
        
        Args:
            routes: Phase 1 routes
            
        Returns:
            Service threshold s
        """
        service_levels = self.calculate_service_levels(routes)
        
        if not service_levels:
            return float('inf')
        
        # Maximum service level from phase 1
        return max(service_levels.values())
    
    def phase2_improve_existing(self, routes: List[Route],
                                remaining_demands: Dict[str, float],
                                threshold: float) -> Tuple[List[Route], Dict[str, float]]:
        """
        Phase 2a: Increase deliveries on existing routes.
        
        For nodes that can meet threshold with more delivery on 
        existing routes, increase the delivery amount.
        
        Args:
            routes: Phase 1 routes
            remaining_demands: Remaining demand per node
            threshold: Target service threshold
            
        Returns:
            (updated_routes, still_remaining_demands)
        """
        updated_routes = deepcopy(routes)
        still_remaining = remaining_demands.copy()
        capacity = self.instance.truck_capacity
        
        for r_idx, route in enumerate(updated_routes):
            available_capacity = capacity - route.load
            
            for node in route.visits:
                if still_remaining.get(node, 0) <= 0:
                    continue
                
                # Check if we can add more delivery to this node
                add_amount = min(still_remaining[node], available_capacity)
                
                if add_amount > 0:
                    # Check if this helps meet threshold
                    current_delivery = route.deliveries.get(node, 0)
                    new_delivery = current_delivery + add_amount
                    arrival = route.arrival_times.get(node, 0)
                    
                    # New service level contribution from this route
                    total_demand = self.instance.get_demand(node)
                    
                    # Update route
                    route.deliveries[node] = new_delivery
                    route.load += add_amount
                    available_capacity -= add_amount
                    still_remaining[node] -= add_amount
        
        return updated_routes, still_remaining
    
    def phase2_append_nodes(self, routes: List[Route],
                            remaining_demands: Dict[str, float],
                            depot: str = None) -> List[Route]:
        """
        Phase 2b: Append nodes to existing routes or create new routes.
        
        For nodes with remaining demand that cannot be served by
        existing routes, create new routes.
        
        Args:
            routes: Current routes
            remaining_demands: Remaining demand per node
            depot: Depot for new routes
            
        Returns:
            Complete list of routes
        """
        if depot is None:
            depot = self.instance.depots[0]
        
        all_routes = deepcopy(routes)
        capacity = self.instance.truck_capacity
        
        # Nodes with remaining demand
        unserved = {n: d for n, d in remaining_demands.items() if d > 1e-6}
        
        if not unserved:
            return all_routes
        
        # Try to append to existing routes first
        for route in all_routes:
            if not unserved:
                break
            
            available = capacity - route.load
            if available < min(unserved.values()):
                continue
            
            # Find nearest unserved node that fits
            current = route.visits[-1] if route.visits else depot
            
            candidates = [(n, d, self.instance.get_distance(current, n))
                         for n, d in unserved.items() if d <= available]
            
            if not candidates:
                continue
            
            # Add closest node
            candidates.sort(key=lambda x: x[2])
            node, demand, _ = candidates[0]
            
            route.visits.append(node)
            route.deliveries[node] = demand
            route.load += demand
            route.cost = self.generator.calculate_route_cost(route.depot, route.visits)
            route.arrival_times = self.generator.calculate_arrival_times(route.depot, route.visits)
            
            del unserved[node]
        
        # Create new routes for remaining demand
        while unserved:
            route_visits = []
            route_deliveries = {}
            route_load = 0
            current = depot
            
            while unserved:
                candidates = [(n, d, self.instance.get_distance(current, n))
                             for n, d in unserved.items() 
                             if route_load + d <= capacity]
                
                if not candidates:
                    break
                
                # Select nearest
                candidates.sort(key=lambda x: x[2])
                node, demand, _ = candidates[0]
                
                route_visits.append(node)
                route_deliveries[node] = demand
                route_load += demand
                del unserved[node]
                current = node
            
            if route_visits:
                route = self._create_route(depot, route_visits, route_deliveries)
                all_routes.append(route)
        
        return all_routes
    
    def solve_for_beta(self, beta: float, depot: str = None) -> TwoPhaseEquitySolution:
        """
        Run two-phase heuristic for a specific beta value.
        
        Args:
            beta: Fraction of demand for phase 1
            depot: Depot to use
            
        Returns:
            TwoPhaseEquitySolution
        """
        if depot is None:
            depot = self.instance.depots[0]
        
        start_time = time.time()
        
        if self.verbose:
            print(f"\n  Beta = {beta}:")
        
        # Phase 1: Initial construction
        phase1_routes, remaining = self.phase1_construct(beta, depot)
        threshold = self.determine_service_threshold(phase1_routes)
        
        if self.verbose:
            print(f"    Phase 1: {len(phase1_routes)} routes, threshold = {threshold:.4f}")
        
        # Phase 2a: Improve existing routes
        improved_routes, still_remaining = self.phase2_improve_existing(
            phase1_routes, remaining, threshold
        )
        
        # Phase 2b: Handle remaining demand
        final_routes = self.phase2_append_nodes(improved_routes, still_remaining, depot)
        
        # Apply local search for improvement
        ls = LocalSearch(self.instance, objective='z3', verbose=False)
        final_routes, _ = ls.improve(final_routes)
        
        # Calculate metrics
        metrics = self.calculator.calculate_all_metrics(final_routes)
        service_levels = self.calculate_service_levels(final_routes)
        max_service = max(service_levels.values()) if service_levels else 0
        
        solve_time = time.time() - start_time
        
        if self.verbose:
            print(f"    Phase 2: {len(final_routes)} total routes")
            print(f"    Max service level: {max_service:.4f}")
        
        phase2_routes = [r for r in final_routes if r not in phase1_routes]
        
        return TwoPhaseEquitySolution(
            routes=final_routes,
            phase1_routes=phase1_routes,
            phase2_routes=phase2_routes,
            objective_value=max_service,
            beta=beta,
            service_threshold=threshold,
            metrics=metrics,
            solve_time=solve_time
        )
    
    def solve(self) -> TwoPhaseEquitySolution:
        """
        Run two-phase heuristic with multiple beta values.
        
        Returns:
            Best TwoPhaseEquitySolution
        """
        if self.verbose:
            print("\nRunning Two-Phase Equity Heuristic...")
            print(f"  Beta values: {self.beta_values}")
        
        best_solution = None
        best_obj = float('inf')
        
        for beta in self.beta_values:
            solution = self.solve_for_beta(beta)
            
            if solution.objective_value < best_obj:
                best_obj = solution.objective_value
                best_solution = solution
                
                if self.verbose:
                    print(f"    -> New best: {best_obj:.4f}")
        
        if self.verbose:
            print(f"\nBest beta: {best_solution.beta}")
            print(f"Best max service level: {best_solution.objective_value:.4f}")
        
        return best_solution
    
    def solve_multi_depot(self) -> TwoPhaseEquitySolution:
        """
        Run two-phase heuristic for multi-depot problem.
        
        Returns:
            TwoPhaseEquitySolution
        """
        if self.verbose:
            print("\nRunning Multi-Depot Two-Phase Equity Heuristic...")
        
        # Assign nodes to depots
        depot_nodes: Dict[str, List[str]] = {d: [] for d in self.instance.depots}
        
        for node in self.instance.demand_nodes:
            distances = [(d, self.instance.get_distance(d, node))
                        for d in self.instance.depots]
            nearest_depot = min(distances, key=lambda x: x[1])[0]
            depot_nodes[nearest_depot].append(node)
        
        all_routes = []
        total_solve_time = 0
        
        for depot, nodes in depot_nodes.items():
            if not nodes:
                continue
            
            if self.verbose:
                print(f"\n  Depot {depot}: {len(nodes)} nodes")
            
            # Create sub-instance for this depot
            sub_instance = self.instance.get_subset(nodes, f"{depot}_subset")
            
            # Solve for this depot
            sub_heuristic = EquityHeuristic(
                sub_instance,
                beta_values=self.beta_values,
                verbose=self.verbose
            )
            sub_solution = sub_heuristic.solve()
            
            all_routes.extend(sub_solution.routes)
            total_solve_time += sub_solution.solve_time
        
        # Calculate final metrics
        metrics = self.calculator.calculate_all_metrics(all_routes)
        service_levels = self.calculate_service_levels(all_routes)
        max_service = max(service_levels.values()) if service_levels else 0
        
        return TwoPhaseEquitySolution(
            routes=all_routes,
            phase1_routes=[],  # Not tracked for multi-depot
            phase2_routes=[],
            objective_value=max_service,
            beta=0.5,  # Average
            service_threshold=max_service,
            metrics=metrics,
            solve_time=total_solve_time
        )


class EquityAwareConstruction:
    """
    Alternative equity-aware construction heuristic.
    
    Prioritizes nodes with worst current service levels.
    """
    
    def __init__(self, instance: VRPInstance, verbose: bool = False):
        self.instance = instance
        self.verbose = verbose
        self.generator = RouteGenerator(instance)
        self.calculator = MetricsCalculator(instance)
        self.route_counter = 0
    
    def _create_route(self, depot: str, visits: List[str]) -> Route:
        route = self.generator.create_route(depot, visits)
        route.id = self.route_counter
        self.route_counter += 1
        return route
    
    def construct(self, depot: str = None) -> List[Route]:
        """
        Construct routes prioritizing equity.
        
        Always serves the node with worst (highest) potential service level first.
        """
        if depot is None:
            depot = self.instance.depots[0]
        
        capacity = self.instance.truck_capacity
        routes = []
        unserved = set(self.instance.demand_nodes)
        
        # Track expected service levels
        expected_arrival: Dict[str, float] = {}
        
        while unserved:
            current = depot
            route_visits = []
            route_load = 0
            cumulative_time = 0
            
            while unserved:
                # Calculate expected service level for each unserved node
                candidates = []
                
                for node in unserved:
                    demand = self.instance.get_demand(node)
                    if route_load + demand <= capacity:
                        travel_time = self.instance.get_distance(current, node)
                        arrival = cumulative_time + travel_time
                        
                        # Service level = arrival (for first visit)
                        service_level = arrival
                        
                        # Prioritize nodes that would have worst service
                        # (we want to serve them early)
                        priority = -service_level * demand  # Higher demand * later = worse
                        
                        candidates.append((node, demand, arrival, priority))
                
                if not candidates:
                    break
                
                # Select node with highest priority (worst potential service)
                candidates.sort(key=lambda x: x[3], reverse=True)
                node, demand, arrival, _ = candidates[0]
                
                # Add to route
                route_visits.append(node)
                route_load += demand
                cumulative_time = arrival + self.instance.unloading_time
                expected_arrival[node] = arrival
                unserved.remove(node)
                current = node
            
            if route_visits:
                route = self._create_route(depot, route_visits)
                routes.append(route)
        
        return routes


def solve_equity_heuristic(instance: VRPInstance,
                           beta_values: List[float] = None,
                           max_time: int = 300,
                           seed: int = 42,
                           verbose: bool = True) -> TwoPhaseEquitySolution:
    """
    Solve VRP with equity focus using two-phase heuristic.
    
    Args:
        instance: VRP problem instance
        beta_values: Beta values to try
        max_time: Time limit
        seed: Random seed
        verbose: Print progress
        
    Returns:
        TwoPhaseEquitySolution
    """
    heuristic = EquityHeuristic(
        instance,
        beta_values=beta_values,
        max_time=max_time,
        seed=seed,
        verbose=verbose
    )
    
    if len(instance.depots) > 1:
        return heuristic.solve_multi_depot()
    else:
        return heuristic.solve()


if __name__ == '__main__':
    from utils.data_loader import create_sample_instance, create_large_sample_instance
    
    print("Testing Two-Phase Equity Heuristic...")
    
    # Test with sample instance
    instance = create_sample_instance()
    print(f"\nInstance: {instance.name}")
    print(f"Nodes: {instance.n_nodes}, Demand: {instance.total_demand}")
    
    solution = solve_equity_heuristic(
        instance,
        beta_values=[0.25, 0.5, 0.75],
        verbose=True
    )
    
    print(f"\n{solution}")
    print(f"\nService levels:")
    for node, level in sorted(solution.metrics.service_levels.items()):
        print(f"  {node}: {level:.4f}")
    
    # Test with large instance
    print("\n" + "="*60)
    print("Testing with large multi-depot instance...")
    
    large_instance = create_large_sample_instance()
    print(f"\nInstance: {large_instance.name}")
    print(f"Nodes: {large_instance.n_nodes}, Depots: {large_instance.n_depots}")
    
    large_solution = solve_equity_heuristic(
        large_instance,
        beta_values=[0.5],
        verbose=True
    )
    
    print(f"\n{large_solution}")
