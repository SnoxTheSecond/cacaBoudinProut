"""
GRASP Metaheuristic for Disaster Relief VRP

Greedy Randomized Adaptive Search Procedure:
- Phase A: Construction using randomized greedy
- Phase B: Improvement using local search
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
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


@dataclass
class GRASPSolution:
    """
    Container for GRASP solution results.
    
    Attributes:
        routes: List of routes in solution
        objective_value: Best objective value found
        objective_type: Which objective was optimized
        metrics: Calculated solution metrics
        iterations: Number of GRASP iterations
        construction_time: Time spent in construction phases
        improvement_time: Time spent in local search
        history: Objective value history per iteration
    """
    routes: List[Route]
    objective_value: float
    objective_type: str
    metrics: SolutionMetrics
    iterations: int
    construction_time: float
    improvement_time: float
    history: List[float]
    
    def __str__(self) -> str:
        return (f"GRASP Solution ({self.objective_type}):\n"
                f"  Objective: {self.objective_value:.4f}\n"
                f"  Routes: {len(self.routes)}\n"
                f"  Iterations: {self.iterations}\n"
                f"  Time: {self.construction_time + self.improvement_time:.2f}s")


class GRASPSolver:
    """
    GRASP solver for the disaster relief VRP.
    
    Implements:
    - Randomized greedy construction (nearest neighbor with RCL)
    - Clarke-Wright savings with randomization
    - Local search improvement
    - Multiple restarts
    """
    
    def __init__(self, instance: VRPInstance,
                 objective: str = 'z1',
                 alpha: float = 0.3,
                 max_iterations: int = 100,
                 max_time: int = 300,
                 seed: int = None,
                 verbose: bool = True):
        """
        Initialize GRASP solver.
        
        Args:
            instance: VRP problem instance
            objective: Objective to optimize ('z1', 'z2', 'z3')
            alpha: RCL parameter (0=greedy, 1=random)
            max_iterations: Maximum GRASP iterations
            max_time: Maximum solution time in seconds
            seed: Random seed
            verbose: Print progress
        """
        self.instance = instance
        self.objective = objective
        self.alpha = alpha
        self.max_iterations = max_iterations
        self.max_time = max_time
        self.verbose = verbose
        
        if seed is not None:
            np.random.seed(seed)
        
        self.generator = RouteGenerator(instance)
        self.calculator = MetricsCalculator(instance)
        self.local_search = LocalSearch(instance, objective, verbose=False)
        
        self.route_counter = 0
    
    def _create_route(self, depot: str, visits: List[str]) -> Route:
        """Create route with proper ID"""
        route = self.generator.create_route(depot, visits)
        route.id = self.route_counter
        self.route_counter += 1
        return route
    
    def evaluate_solution(self, routes: List[Route]) -> float:
        """Evaluate solution based on objective"""
        metrics = self.calculator.calculate_all_metrics(routes)
        
        if self.objective == 'z1':
            return metrics.z1_efficiency
        elif self.objective == 'z2':
            return metrics.z2_efficacy
        elif self.objective == 'z3':
            return -metrics.z3_equity  # Negate for minimization
        else:
            return metrics.z1_efficiency
    
    def construct_greedy_randomized(self, depot: str = None) -> List[Route]:
        """
        Construct solution using randomized greedy algorithm.
        
        Uses Restricted Candidate List (RCL) to introduce randomization.
        
        Args:
            depot: Specific depot to use (uses all if None)
            
        Returns:
            List of constructed routes
        """
        if depot is None:
            depot = self.instance.depots[0]
        
        routes = []
        unserved = set(self.instance.demand_nodes)
        capacity = self.instance.truck_capacity
        
        while unserved:
            # Start new route
            current = depot
            route_visits = []
            route_load = 0
            
            while unserved:
                # Build candidate list
                candidates = []
                
                for node in unserved:
                    demand = self.instance.get_demand(node)
                    if route_load + demand <= capacity:
                        # Calculate insertion cost based on objective
                        if self.objective == 'z1':
                            # Distance-based
                            cost = self.instance.get_distance(current, node)
                        elif self.objective == 'z2':
                            # Arrival time weighted by demand
                            dist = self.instance.get_distance(current, node)
                            arrival = sum(self.instance.get_distance(
                                route_visits[i-1] if i > 0 else depot, 
                                route_visits[i]
                            ) for i in range(len(route_visits))) + dist
                            cost = arrival * demand
                        else:
                            cost = self.instance.get_distance(current, node)
                        
                        candidates.append((node, demand, cost))
                
                if not candidates:
                    break
                
                # Build RCL
                costs = [c[2] for c in candidates]
                min_cost = min(costs)
                max_cost = max(costs)
                threshold = min_cost + self.alpha * (max_cost - min_cost)
                
                rcl = [c for c in candidates if c[2] <= threshold]
                
                # Random selection from RCL
                selected = rcl[np.random.randint(len(rcl))]
                node, demand, _ = selected
                
                route_visits.append(node)
                route_load += demand
                unserved.remove(node)
                current = node
            
            if route_visits:
                route = self._create_route(depot, route_visits)
                routes.append(route)
        
        return routes
    
    def construct_savings_randomized(self, depot: str = None) -> List[Route]:
        """
        Construct solution using randomized Clarke-Wright savings.
        
        Args:
            depot: Specific depot (uses first if None)
            
        Returns:
            List of constructed routes
        """
        if depot is None:
            depot = self.instance.depots[0]
        
        capacity = self.instance.truck_capacity
        demand_nodes = self.instance.demand_nodes
        
        # Initialize: one route per node
        node_routes: Dict[str, List[str]] = {n: [n] for n in demand_nodes}
        route_loads: Dict[str, float] = {n: self.instance.get_demand(n) for n in demand_nodes}
        
        # Calculate savings
        savings = []
        for i, n1 in enumerate(demand_nodes):
            for n2 in demand_nodes[i+1:]:
                s = (self.instance.get_distance(depot, n1) +
                     self.instance.get_distance(depot, n2) -
                     self.instance.get_distance(n1, n2))
                if s > 0:
                    savings.append((s, n1, n2))
        
        # Sort by savings (descending)
        savings.sort(reverse=True, key=lambda x: x[0])
        
        # Apply savings with randomization
        while savings:
            # Build RCL from top savings
            max_savings = savings[0][0]
            min_savings = savings[-1][0] if savings else 0
            threshold = max_savings - self.alpha * (max_savings - min_savings)
            
            rcl = [s for s in savings if s[0] >= threshold]
            
            if not rcl:
                break
            
            # Select random saving from RCL
            selected = rcl[np.random.randint(len(rcl))]
            savings.remove(selected)
            
            s, n1, n2 = selected
            
            # Find routes containing n1 and n2
            route1_key = None
            route2_key = None
            
            for key, visits in node_routes.items():
                if n1 in visits:
                    route1_key = key
                if n2 in visits:
                    route2_key = key
            
            if route1_key is None or route2_key is None or route1_key == route2_key:
                continue
            
            route1 = node_routes.get(route1_key, [])
            route2 = node_routes.get(route2_key, [])
            
            if not route1 or not route2:
                continue
            
            # Check capacity
            combined_load = route_loads[route1_key] + route_loads[route2_key]
            if combined_load > capacity:
                continue
            
            # Check endpoints
            n1_at_end = (route1[0] == n1 or route1[-1] == n1)
            n2_at_end = (route2[0] == n2 or route2[-1] == n2)
            
            if not (n1_at_end and n2_at_end):
                continue
            
            # Merge routes
            if route1[-1] == n1 and route2[0] == n2:
                new_route = route1 + route2
            elif route1[0] == n1 and route2[-1] == n2:
                new_route = route2 + route1
            elif route1[-1] == n1 and route2[-1] == n2:
                new_route = route1 + route2[::-1]
            elif route1[0] == n1 and route2[0] == n2:
                new_route = route1[::-1] + route2
            else:
                continue
            
            # Update data structures
            node_routes[route1_key] = new_route
            route_loads[route1_key] = combined_load
            
            del node_routes[route2_key]
            del route_loads[route2_key]
        
        # Create Route objects
        routes = []
        for key, visits in node_routes.items():
            if visits:
                route = self._create_route(depot, visits)
                routes.append(route)
        
        return routes
    
    def construct_multi_depot(self) -> List[Route]:
        """
        Construct solution for multi-depot problem.
        
        Assigns nodes to depots based on proximity, then constructs
        routes for each depot.
        
        Returns:
            List of routes from all depots
        """
        # Assign nodes to nearest depot
        depot_nodes: Dict[str, List[str]] = {d: [] for d in self.instance.depots}
        
        for node in self.instance.demand_nodes:
            # Find nearest depot with randomization
            distances = [(d, self.instance.get_distance(d, node)) 
                        for d in self.instance.depots]
            distances.sort(key=lambda x: x[1])
            
            min_dist = distances[0][1]
            max_dist = distances[-1][1] if len(distances) > 1 else min_dist
            threshold = min_dist + self.alpha * (max_dist - min_dist)
            
            rcl = [d for d, dist in distances if dist <= threshold]
            selected_depot = rcl[np.random.randint(len(rcl))]
            
            depot_nodes[selected_depot].append(node)
        
        # Construct routes for each depot
        all_routes = []
        
        for depot, nodes in depot_nodes.items():
            if not nodes:
                continue
            
            # Temporarily modify instance for this depot's nodes
            capacity = self.instance.truck_capacity
            unserved = set(nodes)
            
            while unserved:
                current = depot
                route_visits = []
                route_load = 0
                
                while unserved:
                    candidates = []
                    for node in unserved:
                        demand = self.instance.get_demand(node)
                        if route_load + demand <= capacity:
                            cost = self.instance.get_distance(current, node)
                            candidates.append((node, demand, cost))
                    
                    if not candidates:
                        break
                    
                    costs = [c[2] for c in candidates]
                    min_cost = min(costs)
                    max_cost = max(costs)
                    threshold = min_cost + self.alpha * (max_cost - min_cost)
                    
                    rcl = [c for c in candidates if c[2] <= threshold]
                    selected = rcl[np.random.randint(len(rcl))]
                    node, demand, _ = selected
                    
                    route_visits.append(node)
                    route_load += demand
                    unserved.remove(node)
                    current = node
                
                if route_visits:
                    route = self._create_route(depot, route_visits)
                    all_routes.append(route)
        
        return all_routes
    
    def solve(self) -> GRASPSolution:
        """
        Run GRASP algorithm.
        
        Returns:
            GRASPSolution with best found solution
        """
        if self.verbose:
            print(f"\nRunning GRASP for {self.objective}...")
            print(f"  Alpha: {self.alpha}")
            print(f"  Max iterations: {self.max_iterations}")
        
        best_routes = None
        best_obj = float('inf')
        history = []
        
        construction_time = 0.0
        improvement_time = 0.0
        
        start_time = time.time()
        
        for iteration in range(self.max_iterations):
            # Check time limit
            if time.time() - start_time > self.max_time:
                if self.verbose:
                    print(f"  Time limit reached at iteration {iteration}")
                break
            
            # Construction phase
            t1 = time.time()
            
            if len(self.instance.depots) > 1:
                routes = self.construct_multi_depot()
            else:
                # Alternate between construction methods
                if iteration % 2 == 0:
                    routes = self.construct_greedy_randomized()
                else:
                    routes = self.construct_savings_randomized()
            
            construction_time += time.time() - t1
            
            # Local search improvement
            t2 = time.time()
            improved_routes, _ = self.local_search.improve(routes)
            improvement_time += time.time() - t2
            
            # Evaluate
            obj = self.evaluate_solution(improved_routes)
            history.append(obj)
            
            if obj < best_obj:
                best_obj = obj
                best_routes = improved_routes
                
                if self.verbose:
                    print(f"  Iter {iteration}: New best = {best_obj:.4f} "
                          f"({len(best_routes)} routes)")
        
        # Calculate final metrics
        metrics = self.calculator.calculate_all_metrics(best_routes)
        
        solution = GRASPSolution(
            routes=best_routes,
            objective_value=best_obj,
            objective_type=self.objective,
            metrics=metrics,
            iterations=len(history),
            construction_time=construction_time,
            improvement_time=improvement_time,
            history=history
        )
        
        if self.verbose:
            print(f"\n{solution}")
            print(f"  Construction time: {construction_time:.2f}s")
            print(f"  Improvement time: {improvement_time:.2f}s")
        
        return solution
    
    def solve_z1(self) -> GRASPSolution:
        """Solve for Z1: Efficiency"""
        self.objective = 'z1'
        self.local_search = LocalSearch(self.instance, 'z1', verbose=False)
        return self.solve()
    
    def solve_z2(self) -> GRASPSolution:
        """Solve for Z2: Efficacy"""
        self.objective = 'z2'
        self.local_search = LocalSearch(self.instance, 'z2', verbose=False)
        return self.solve()
    
    def solve_z3(self) -> GRASPSolution:
        """Solve for Z3: Equity"""
        self.objective = 'z3'
        self.local_search = LocalSearch(self.instance, 'z3', verbose=False)
        return self.solve()
    
    def solve_all(self) -> Dict[str, GRASPSolution]:
        """
        Solve all three objectives.
        
        Returns:
            Dict mapping objective name to solution
        """
        solutions = {}
        solutions['z1'] = self.solve_z1()
        solutions['z2'] = self.solve_z2()
        solutions['z3'] = self.solve_z3()
        return solutions


def solve_large_scenario_grasp(instance: VRPInstance,
                               max_iterations: int = 50,
                               max_time: int = 300,
                               alpha: float = 0.3,
                               seed: int = 42,
                               verbose: bool = True) -> Dict[str, GRASPSolution]:
    """
    Solve large-scale scenario using GRASP.
    
    Args:
        instance: Large-scale VRP instance
        max_iterations: GRASP iterations per objective
        max_time: Time limit per objective
        alpha: RCL parameter
        seed: Random seed
        verbose: Print progress
        
    Returns:
        Dict of solutions for Z1, Z2, Z3
    """
    grasp = GRASPSolver(
        instance,
        alpha=alpha,
        max_iterations=max_iterations,
        max_time=max_time,
        seed=seed,
        verbose=verbose
    )
    
    return grasp.solve_all()


if __name__ == '__main__':
    from utils.data_loader import create_large_sample_instance
    
    print("Testing GRASP solver with large sample instance...")
    
    # Create large instance
    instance = create_large_sample_instance()
    print(f"\nInstance: {instance.name}")
    print(f"Nodes: {instance.n_nodes}, Depots: {instance.n_depots}")
    print(f"Demand nodes: {instance.n_demand_nodes}")
    print(f"Total demand: {instance.total_demand}")
    
    # Solve with GRASP
    solutions = solve_large_scenario_grasp(
        instance,
        max_iterations=20,
        max_time=60,
        verbose=True
    )
    
    print("\n" + "="*60)
    print("GRASP RESULTS SUMMARY")
    print("="*60)
    
    for obj_name, sol in solutions.items():
        print(f"\n{obj_name.upper()}:")
        print(f"  Objective: {sol.objective_value:.4f}")
        print(f"  Routes: {len(sol.routes)}")
        if sol.metrics:
            print(f"  Z1={sol.metrics.z1_efficiency:.2f}, "
                  f"Z2={sol.metrics.z2_efficacy:.2f}, "
                  f"Z3={sol.metrics.z3_equity:.4f}")
