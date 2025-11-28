"""
Local Search Module for Disaster Relief VRP

Implements improvement moves for VRP solutions:
- 2-opt (reverse segment within route)
- Or-opt (relocate sequence of nodes)
- Node relocation (move node between routes)
- Node swap (exchange nodes between routes)
- Route merge/split
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass
from copy import deepcopy
from enum import Enum
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import VRPInstance
from utils.route_generator import Route, RouteGenerator
from utils.metrics import MetricsCalculator


class MoveType(Enum):
    """Types of local search moves"""
    TWO_OPT = "2-opt"
    OR_OPT = "or-opt"
    RELOCATE = "relocate"
    SWAP = "swap"
    MERGE = "merge"
    SPLIT = "split"


@dataclass
class LocalSearchMove:
    """
    Represents a local search move.
    
    Attributes:
        move_type: Type of move
        route1_idx: Index of first route involved
        route2_idx: Index of second route (if applicable)
        positions: Positions involved in the move
        improvement: Objective improvement (negative = better for minimization)
    """
    move_type: MoveType
    route1_idx: int
    route2_idx: Optional[int]
    positions: Tuple
    improvement: float


class LocalSearch:
    """
    Local search improvement algorithms for VRP.
    """
    
    def __init__(self, instance: VRPInstance, 
                 objective: str = 'z1',
                 max_iterations: int = 1000,
                 verbose: bool = False):
        """
        Initialize local search.
        
        Args:
            instance: VRP problem instance
            objective: Objective to optimize ('z1', 'z2', 'z3')
            max_iterations: Maximum iterations without improvement
            verbose: Print progress
        """
        self.instance = instance
        self.objective = objective
        self.max_iterations = max_iterations
        self.verbose = verbose
        
        self.generator = RouteGenerator(instance)
        self.calculator = MetricsCalculator(instance)
        
        # Route counter for IDs
        self.route_counter = 0
    
    def evaluate_solution(self, routes: List[Route]) -> float:
        """
        Evaluate solution based on objective.
        
        Args:
            routes: List of routes
            
        Returns:
            Objective value (lower is better for z1, z2; higher for z3)
        """
        metrics = self.calculator.calculate_all_metrics(routes)
        
        if self.objective == 'z1':
            return metrics.z1_efficiency
        elif self.objective == 'z2':
            return metrics.z2_efficacy
        elif self.objective == 'z3':
            # For z3, we want to MAXIMIZE equity, so negate for minimization
            return -metrics.z3_equity
        else:
            return metrics.z1_efficiency
    
    def _create_route(self, depot: str, visits: List[str]) -> Route:
        """Create a new route with proper ID"""
        route = self.generator.create_route(depot, visits)
        route.id = self.route_counter
        self.route_counter += 1
        return route
    
    def two_opt_intra(self, route: Route) -> Tuple[Optional[Route], float]:
        """
        Apply 2-opt within a single route.
        
        Reverses a segment of the route to reduce travel time.
        
        Args:
            route: Route to improve
            
        Returns:
            (improved_route, improvement) or (None, 0) if no improvement
        """
        if len(route.visits) < 2:
            return None, 0
        
        best_route = None
        best_improvement = 0
        original_cost = route.cost
        
        visits = route.visits.copy()
        n = len(visits)
        
        for i in range(n - 1):
            for j in range(i + 2, n + 1):
                # Reverse segment from i to j
                new_visits = visits[:i] + visits[i:j][::-1] + visits[j:]
                
                # Calculate new cost
                new_cost = self.generator.calculate_route_cost(route.depot, new_visits)
                improvement = original_cost - new_cost
                
                if improvement > best_improvement:
                    best_improvement = improvement
                    best_route = self._create_route(route.depot, new_visits)
        
        return best_route, best_improvement
    
    def or_opt(self, route: Route, segment_size: int = 1) -> Tuple[Optional[Route], float]:
        """
        Apply Or-opt: relocate a segment of nodes within the route.
        
        Args:
            route: Route to improve
            segment_size: Number of consecutive nodes to move (1, 2, or 3)
            
        Returns:
            (improved_route, improvement) or (None, 0)
        """
        if len(route.visits) < segment_size + 1:
            return None, 0
        
        best_route = None
        best_improvement = 0
        original_cost = route.cost
        
        visits = route.visits.copy()
        n = len(visits)
        
        for i in range(n - segment_size + 1):
            segment = visits[i:i + segment_size]
            remaining = visits[:i] + visits[i + segment_size:]
            
            for j in range(len(remaining) + 1):
                if j == i:  # Same position
                    continue
                
                new_visits = remaining[:j] + segment + remaining[j:]
                new_cost = self.generator.calculate_route_cost(route.depot, new_visits)
                improvement = original_cost - new_cost
                
                if improvement > best_improvement:
                    best_improvement = improvement
                    best_route = self._create_route(route.depot, new_visits)
        
        return best_route, best_improvement
    
    def relocate_inter(self, routes: List[Route], 
                       route1_idx: int, 
                       route2_idx: int) -> Tuple[Optional[List[Route]], float]:
        """
        Relocate a node from route1 to route2.
        
        Args:
            routes: List of routes
            route1_idx: Source route index
            route2_idx: Target route index
            
        Returns:
            (improved_routes, improvement) or (None, 0)
        """
        route1 = routes[route1_idx]
        route2 = routes[route2_idx]
        
        if len(route1.visits) < 1:
            return None, 0
        
        capacity = self.instance.truck_capacity
        best_routes = None
        best_improvement = 0
        
        original_obj = self.evaluate_solution(routes)
        
        for i, node in enumerate(route1.visits):
            demand = self.instance.get_demand(node)
            
            # Check capacity on route2
            if route2.load + demand > capacity:
                continue
            
            # Try all insertion positions in route2
            for j in range(len(route2.visits) + 1):
                # Create new routes
                new_visits1 = route1.visits[:i] + route1.visits[i+1:]
                new_visits2 = route2.visits[:j] + [node] + route2.visits[j:]
                
                new_route1 = self._create_route(route1.depot, new_visits1) if new_visits1 else None
                new_route2 = self._create_route(route2.depot, new_visits2)
                
                # Build new solution
                new_routes = []
                for k, r in enumerate(routes):
                    if k == route1_idx:
                        if new_route1 is not None:
                            new_routes.append(new_route1)
                    elif k == route2_idx:
                        new_routes.append(new_route2)
                    else:
                        new_routes.append(r)
                
                new_obj = self.evaluate_solution(new_routes)
                improvement = original_obj - new_obj
                
                if improvement > best_improvement:
                    best_improvement = improvement
                    best_routes = new_routes
        
        return best_routes, best_improvement
    
    def swap_inter(self, routes: List[Route],
                   route1_idx: int,
                   route2_idx: int) -> Tuple[Optional[List[Route]], float]:
        """
        Swap nodes between two routes.
        
        Args:
            routes: List of routes
            route1_idx, route2_idx: Route indices
            
        Returns:
            (improved_routes, improvement) or (None, 0)
        """
        route1 = routes[route1_idx]
        route2 = routes[route2_idx]
        
        if len(route1.visits) < 1 or len(route2.visits) < 1:
            return None, 0
        
        capacity = self.instance.truck_capacity
        best_routes = None
        best_improvement = 0
        
        original_obj = self.evaluate_solution(routes)
        
        for i, node1 in enumerate(route1.visits):
            for j, node2 in enumerate(route2.visits):
                demand1 = self.instance.get_demand(node1)
                demand2 = self.instance.get_demand(node2)
                
                # Check capacity constraints
                new_load1 = route1.load - demand1 + demand2
                new_load2 = route2.load - demand2 + demand1
                
                if new_load1 > capacity or new_load2 > capacity:
                    continue
                
                # Create swapped routes
                new_visits1 = route1.visits[:i] + [node2] + route1.visits[i+1:]
                new_visits2 = route2.visits[:j] + [node1] + route2.visits[j+1:]
                
                new_route1 = self._create_route(route1.depot, new_visits1)
                new_route2 = self._create_route(route2.depot, new_visits2)
                
                # Build new solution
                new_routes = []
                for k, r in enumerate(routes):
                    if k == route1_idx:
                        new_routes.append(new_route1)
                    elif k == route2_idx:
                        new_routes.append(new_route2)
                    else:
                        new_routes.append(r)
                
                new_obj = self.evaluate_solution(new_routes)
                improvement = original_obj - new_obj
                
                if improvement > best_improvement:
                    best_improvement = improvement
                    best_routes = new_routes
        
        return best_routes, best_improvement
    
    def merge_routes(self, routes: List[Route],
                     route1_idx: int,
                     route2_idx: int) -> Tuple[Optional[List[Route]], float]:
        """
        Merge two routes into one if capacity allows.
        
        Args:
            routes: List of routes
            route1_idx, route2_idx: Route indices to merge
            
        Returns:
            (improved_routes, improvement) or (None, 0)
        """
        route1 = routes[route1_idx]
        route2 = routes[route2_idx]
        
        # Check if from same depot
        if route1.depot != route2.depot:
            return None, 0
        
        # Check capacity
        combined_load = route1.load + route2.load
        if combined_load > self.instance.truck_capacity:
            return None, 0
        
        original_obj = self.evaluate_solution(routes)
        best_routes = None
        best_improvement = 0
        
        # Try different merge orders
        merge_orders = [
            route1.visits + route2.visits,
            route2.visits + route1.visits,
            route1.visits + route2.visits[::-1],
            route1.visits[::-1] + route2.visits
        ]
        
        for merged_visits in merge_orders:
            merged_route = self._create_route(route1.depot, merged_visits)
            
            new_routes = [r for k, r in enumerate(routes) 
                         if k not in [route1_idx, route2_idx]]
            new_routes.append(merged_route)
            
            new_obj = self.evaluate_solution(new_routes)
            improvement = original_obj - new_obj
            
            if improvement > best_improvement:
                best_improvement = improvement
                best_routes = new_routes
        
        return best_routes, best_improvement
    
    def split_route(self, routes: List[Route],
                    route_idx: int) -> Tuple[Optional[List[Route]], float]:
        """
        Split a route into two at the best position.
        
        Args:
            routes: List of routes
            route_idx: Route index to split
            
        Returns:
            (improved_routes, improvement) or (None, 0)
        """
        route = routes[route_idx]
        
        if len(route.visits) < 2:
            return None, 0
        
        original_obj = self.evaluate_solution(routes)
        best_routes = None
        best_improvement = 0
        
        for split_pos in range(1, len(route.visits)):
            visits1 = route.visits[:split_pos]
            visits2 = route.visits[split_pos:]
            
            route1 = self._create_route(route.depot, visits1)
            route2 = self._create_route(route.depot, visits2)
            
            new_routes = [r for k, r in enumerate(routes) if k != route_idx]
            new_routes.extend([route1, route2])
            
            new_obj = self.evaluate_solution(new_routes)
            improvement = original_obj - new_obj
            
            if improvement > best_improvement:
                best_improvement = improvement
                best_routes = new_routes
        
        return best_routes, best_improvement
    
    def apply_best_move(self, routes: List[Route]) -> Tuple[List[Route], float, Optional[MoveType]]:
        """
        Find and apply the best improving move.
        
        Args:
            routes: Current solution
            
        Returns:
            (improved_routes, improvement, move_type)
        """
        best_routes = routes
        best_improvement = 0
        best_move_type = None
        
        n_routes = len(routes)
        
        # 1. Intra-route 2-opt
        for i, route in enumerate(routes):
            improved, imp = self.two_opt_intra(route)
            if imp > best_improvement:
                best_improvement = imp
                best_routes = routes[:i] + [improved] + routes[i+1:]
                best_move_type = MoveType.TWO_OPT
        
        # 2. Intra-route Or-opt
        for i, route in enumerate(routes):
            for seg_size in [1, 2, 3]:
                improved, imp = self.or_opt(route, seg_size)
                if imp > best_improvement:
                    best_improvement = imp
                    best_routes = routes[:i] + [improved] + routes[i+1:]
                    best_move_type = MoveType.OR_OPT
        
        # 3. Inter-route relocate
        for i in range(n_routes):
            for j in range(n_routes):
                if i != j:
                    improved, imp = self.relocate_inter(routes, i, j)
                    if imp > best_improvement and improved is not None:
                        best_improvement = imp
                        best_routes = improved
                        best_move_type = MoveType.RELOCATE
        
        # 4. Inter-route swap
        for i in range(n_routes):
            for j in range(i + 1, n_routes):
                improved, imp = self.swap_inter(routes, i, j)
                if imp > best_improvement and improved is not None:
                    best_improvement = imp
                    best_routes = improved
                    best_move_type = MoveType.SWAP
        
        # 5. Route merge
        for i in range(n_routes):
            for j in range(i + 1, n_routes):
                improved, imp = self.merge_routes(routes, i, j)
                if imp > best_improvement and improved is not None:
                    best_improvement = imp
                    best_routes = improved
                    best_move_type = MoveType.MERGE
        
        return best_routes, best_improvement, best_move_type
    
    def improve(self, routes: List[Route]) -> Tuple[List[Route], List[float]]:
        """
        Apply local search until no improvement found.
        
        Args:
            routes: Initial solution
            
        Returns:
            (improved_routes, objective_history)
        """
        current_routes = [deepcopy(r) for r in routes]
        self.route_counter = max(r.id for r in routes) + 1
        
        history = [self.evaluate_solution(current_routes)]
        iterations_without_improvement = 0
        iteration = 0
        
        while iterations_without_improvement < self.max_iterations:
            new_routes, improvement, move_type = self.apply_best_move(current_routes)
            
            if improvement > 1e-6:
                current_routes = new_routes
                history.append(self.evaluate_solution(current_routes))
                iterations_without_improvement = 0
                
                if self.verbose:
                    print(f"  Iter {iteration}: {move_type.value if move_type else 'none'}, "
                          f"improvement={improvement:.4f}, obj={history[-1]:.4f}")
            else:
                iterations_without_improvement += 1
            
            iteration += 1
        
        if self.verbose:
            print(f"  Local search completed after {iteration} iterations")
            print(f"  Objective: {history[0]:.4f} -> {history[-1]:.4f}")
        
        return current_routes, history
    
    def variable_neighborhood_descent(self, routes: List[Route],
                                       neighborhoods: List[str] = None) -> List[Route]:
        """
        Variable Neighborhood Descent (VND).
        
        Systematically searches through neighborhoods until local optimum.
        
        Args:
            routes: Initial solution
            neighborhoods: List of neighborhood types to use
            
        Returns:
            Improved routes
        """
        if neighborhoods is None:
            neighborhoods = ['2-opt', 'relocate', 'swap', 'merge']
        
        current_routes = [deepcopy(r) for r in routes]
        self.route_counter = max(r.id for r in routes) + 1
        
        k = 0
        while k < len(neighborhoods):
            neighborhood = neighborhoods[k]
            improved = False
            
            if neighborhood == '2-opt':
                for i, route in enumerate(current_routes):
                    new_route, imp = self.two_opt_intra(route)
                    if imp > 1e-6:
                        current_routes[i] = new_route
                        improved = True
                        break
            
            elif neighborhood == 'relocate':
                for i in range(len(current_routes)):
                    for j in range(len(current_routes)):
                        if i != j:
                            new_routes, imp = self.relocate_inter(current_routes, i, j)
                            if imp > 1e-6 and new_routes:
                                current_routes = new_routes
                                improved = True
                                break
                    if improved:
                        break
            
            elif neighborhood == 'swap':
                for i in range(len(current_routes)):
                    for j in range(i + 1, len(current_routes)):
                        new_routes, imp = self.swap_inter(current_routes, i, j)
                        if imp > 1e-6 and new_routes:
                            current_routes = new_routes
                            improved = True
                            break
                    if improved:
                        break
            
            elif neighborhood == 'merge':
                for i in range(len(current_routes)):
                    for j in range(i + 1, len(current_routes)):
                        new_routes, imp = self.merge_routes(current_routes, i, j)
                        if imp > 1e-6 and new_routes:
                            current_routes = new_routes
                            improved = True
                            break
                    if improved:
                        break
            
            if improved:
                k = 0  # Start from first neighborhood again
            else:
                k += 1  # Move to next neighborhood
        
        return current_routes


def apply_2opt(route: Route, instance: VRPInstance) -> Route:
    """
    Convenience function to apply 2-opt to a single route.
    
    Args:
        route: Route to improve
        instance: VRP instance
        
    Returns:
        Improved route
    """
    ls = LocalSearch(instance, objective='z1')
    improved, _ = ls.two_opt_intra(route)
    return improved if improved else route


def improve_solution(routes: List[Route], 
                     instance: VRPInstance,
                     objective: str = 'z1') -> List[Route]:
    """
    Convenience function to improve a solution.
    
    Args:
        routes: Solution to improve
        instance: VRP instance
        objective: Objective to optimize
        
    Returns:
        Improved routes
    """
    ls = LocalSearch(instance, objective=objective, verbose=True)
    improved, _ = ls.improve(routes)
    return improved


if __name__ == '__main__':
    from utils.data_loader import create_sample_instance
    from utils.route_generator import RouteGenerator
    from utils.metrics import MetricsCalculator
    
    print("Testing local search...")
    
    # Create instance and initial solution
    instance = create_sample_instance()
    generator = RouteGenerator(instance)
    initial_routes = generator.generate_routes_greedy(seed=42)
    
    print(f"\nInitial solution ({len(initial_routes)} routes):")
    for route in initial_routes:
        print(f"  {route}")
    
    calculator = MetricsCalculator(instance)
    initial_metrics = calculator.calculate_all_metrics(initial_routes)
    print(f"\nInitial metrics: Z1={initial_metrics.z1_efficiency:.2f}, "
          f"Z2={initial_metrics.z2_efficacy:.2f}")
    
    # Apply local search
    ls = LocalSearch(instance, objective='z1', verbose=True)
    improved_routes, history = ls.improve(initial_routes)
    
    print(f"\nImproved solution ({len(improved_routes)} routes):")
    for route in improved_routes:
        print(f"  {route}")
    
    improved_metrics = calculator.calculate_all_metrics(improved_routes)
    print(f"\nImproved metrics: Z1={improved_metrics.z1_efficiency:.2f}, "
          f"Z2={improved_metrics.z2_efficacy:.2f}")
    
    print(f"\nImprovement: {initial_metrics.z1_efficiency - improved_metrics.z1_efficiency:.2f}")
