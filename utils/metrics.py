"""
Metrics Calculation Module for Disaster Relief VRP

Computes all optimization objectives and solution quality metrics:
- Z1: Efficiency (total travel time)
- Z2: Efficacy (demand-weighted arrival times)
- Z3: Equity (fairness of service levels)
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

# Import from local package
try:
    from .data_loader import VRPInstance
    from .route_generator import Route
except ImportError:
    from data_loader import VRPInstance
    from route_generator import Route


@dataclass
class SolutionMetrics:
    """
    Container for all solution quality metrics.
    
    Attributes:
        z1_efficiency: Total travel time (minimize)
        z2_efficacy: Demand-weighted arrival time (minimize)
        z3_equity: Minimum service level (maximize)
        total_distance: Total distance traveled
        num_routes: Number of routes used
        num_trucks: Number of trucks used
        total_demand_served: Total demand satisfied
        avg_arrival_time: Average arrival time across nodes
        max_arrival_time: Maximum arrival time
        service_levels: Dict of per-node service levels
        utilization: Average truck utilization
    """
    z1_efficiency: float
    z2_efficacy: float
    z3_equity: float
    total_distance: float
    num_routes: int
    num_trucks: int
    total_demand_served: float
    avg_arrival_time: float
    max_arrival_time: float
    service_levels: Dict[str, float]
    utilization: float
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for reporting"""
        return {
            'Z1 (Efficiency)': self.z1_efficiency,
            'Z2 (Efficacy)': self.z2_efficacy,
            'Z3 (Equity)': self.z3_equity,
            'Total Distance': self.total_distance,
            'Num Routes': self.num_routes,
            'Num Trucks': self.num_trucks,
            'Demand Served': self.total_demand_served,
            'Avg Arrival Time': self.avg_arrival_time,
            'Max Arrival Time': self.max_arrival_time,
            'Avg Utilization': self.utilization
        }
    
    def __str__(self) -> str:
        return (f"Solution Metrics:\n"
                f"  Z1 (Efficiency): {self.z1_efficiency:.2f}\n"
                f"  Z2 (Efficacy):   {self.z2_efficacy:.2f}\n"
                f"  Z3 (Equity):     {self.z3_equity:.4f}\n"
                f"  Routes: {self.num_routes}, Trucks: {self.num_trucks}\n"
                f"  Avg Arrival: {self.avg_arrival_time:.2f}, "
                f"Max Arrival: {self.max_arrival_time:.2f}")


class MetricsCalculator:
    """
    Calculates objective values and solution metrics for VRP solutions.
    """
    
    def __init__(self, instance: VRPInstance):
        """
        Initialize metrics calculator.
        
        Args:
            instance: VRP problem instance
        """
        self.instance = instance
    
    def calculate_z1(self, routes: List[Route]) -> float:
        """
        Calculate Z1: Efficiency objective (total travel time).
        
        Z1 = sum of route costs (travel times)
        
        Args:
            routes: List of selected routes
            
        Returns:
            Total travel time
        """
        return sum(route.cost for route in routes)
    
    def calculate_z2(self, routes: List[Route], 
                     deliveries: Dict[str, Dict[int, float]] = None) -> float:
        """
        Calculate Z2: Efficacy objective (demand-weighted arrival times).
        
        Z2 = sum over all nodes i, routes r of: a_ir * y_ir
        where a_ir is arrival time and y_ir is delivery amount
        
        Args:
            routes: List of routes
            deliveries: Optional dict mapping node -> {route_id: amount}
                       If None, uses full deliveries from routes
                       
        Returns:
            Demand-weighted arrival time
        """
        z2 = 0.0
        
        if deliveries is None:
            # Use default deliveries from routes
            for route in routes:
                for node in route.visits:
                    arrival_time = route.arrival_times.get(node, 0)
                    delivery = route.deliveries.get(node, 0)
                    z2 += arrival_time * delivery
        else:
            # Use provided delivery amounts
            route_map = {r.id: r for r in routes}
            for node, route_deliveries in deliveries.items():
                for route_id, amount in route_deliveries.items():
                    if route_id in route_map:
                        route = route_map[route_id]
                        arrival_time = route.arrival_times.get(node, 0)
                        z2 += arrival_time * amount
        
        return z2
    
    def calculate_service_levels(self, routes: List[Route],
                                 deliveries: Dict[str, Dict[int, float]] = None) -> Dict[str, float]:
        """
        Calculate per-node service levels.
        
        Service level s_i = (1/d_i) * sum_r(a_ir * y_ir)
        
        Lower service level = better service (earlier delivery)
        
        Args:
            routes: List of routes
            deliveries: Optional delivery amounts
            
        Returns:
            Dict mapping node -> service level
        """
        service_levels = {}
        
        # Calculate weighted arrival times per node
        weighted_arrivals = {}
        for node in self.instance.demand_nodes:
            weighted_arrivals[node] = 0.0
        
        if deliveries is None:
            for route in routes:
                for node in route.visits:
                    arrival = route.arrival_times.get(node, 0)
                    delivery = route.deliveries.get(node, 0)
                    weighted_arrivals[node] = weighted_arrivals.get(node, 0) + arrival * delivery
        else:
            route_map = {r.id: r for r in routes}
            for node, route_deliveries in deliveries.items():
                for route_id, amount in route_deliveries.items():
                    if route_id in route_map:
                        route = route_map[route_id]
                        arrival = route.arrival_times.get(node, 0)
                        weighted_arrivals[node] = weighted_arrivals.get(node, 0) + arrival * amount
        
        # Calculate service levels
        for node in self.instance.demand_nodes:
            demand = self.instance.get_demand(node)
            if demand > 0:
                service_levels[node] = weighted_arrivals[node] / demand
            else:
                service_levels[node] = 0.0
        
        return service_levels
    
    def calculate_z3(self, routes: List[Route],
                     deliveries: Dict[str, Dict[int, float]] = None) -> float:
        """
        Calculate Z3: Equity objective (minimum service level).
        
        Z3 = min_i(s_i) where s_i is the service level
        
        Note: We want to MAXIMIZE Z3 (maximize the minimum service level,
        i.e., ensure no node has disproportionately poor service)
        
        For minimization formulations, use -Z3 or the inverse.
        
        Args:
            routes: List of routes
            deliveries: Optional delivery amounts
            
        Returns:
            Minimum service level (equity score)
        """
        service_levels = self.calculate_service_levels(routes, deliveries)
        
        if not service_levels:
            return 0.0
        
        # Return minimum (worst) service level
        # Lower values = better service, so min = worst-served node
        return min(service_levels.values())
    
    def calculate_arrival_times(self, routes: List[Route]) -> Dict[str, List[Tuple[float, float]]]:
        """
        Get all arrival times and delivery amounts for each node.
        
        Args:
            routes: List of routes
            
        Returns:
            Dict mapping node -> list of (arrival_time, delivery_amount) tuples
        """
        arrivals = {node: [] for node in self.instance.demand_nodes}
        
        for route in routes:
            for node in route.visits:
                if node in arrivals:
                    arrival = route.arrival_times.get(node, 0)
                    delivery = route.deliveries.get(node, 0)
                    arrivals[node].append((arrival, delivery))
        
        return arrivals
    
    def calculate_utilization(self, routes: List[Route]) -> float:
        """
        Calculate average truck utilization.
        
        Args:
            routes: List of routes
            
        Returns:
            Average utilization (0-1)
        """
        if not routes:
            return 0.0
        
        capacity = self.instance.truck_capacity
        utilizations = [route.load / capacity for route in routes]
        return np.mean(utilizations)
    
    def calculate_all_metrics(self, routes: List[Route],
                              deliveries: Dict[str, Dict[int, float]] = None) -> SolutionMetrics:
        """
        Calculate all solution metrics.
        
        Args:
            routes: List of routes in the solution
            deliveries: Optional delivery amounts (for split deliveries)
            
        Returns:
            SolutionMetrics object with all calculated values
        """
        # Calculate objectives
        z1 = self.calculate_z1(routes)
        z2 = self.calculate_z2(routes, deliveries)
        service_levels = self.calculate_service_levels(routes, deliveries)
        z3 = min(service_levels.values()) if service_levels else 0.0
        
        # Calculate additional metrics
        total_distance = z1  # Same as efficiency for this problem
        num_routes = len(routes)
        
        # Count unique trucks (assuming each route uses one truck)
        depot_trucks = {}
        for route in routes:
            depot_trucks[route.depot] = depot_trucks.get(route.depot, 0) + 1
        num_trucks = sum(depot_trucks.values())
        
        # Total demand served
        total_demand = 0.0
        for route in routes:
            total_demand += sum(route.deliveries.values())
        
        # Arrival time statistics
        all_arrivals = []
        for route in routes:
            all_arrivals.extend(route.arrival_times.values())
        
        avg_arrival = np.mean(all_arrivals) if all_arrivals else 0.0
        max_arrival = max(all_arrivals) if all_arrivals else 0.0
        
        # Utilization
        utilization = self.calculate_utilization(routes)
        
        return SolutionMetrics(
            z1_efficiency=z1,
            z2_efficacy=z2,
            z3_equity=z3,
            total_distance=total_distance,
            num_routes=num_routes,
            num_trucks=num_trucks,
            total_demand_served=total_demand,
            avg_arrival_time=avg_arrival,
            max_arrival_time=max_arrival,
            service_levels=service_levels,
            utilization=utilization
        )
    
    def compare_solutions(self, solutions: Dict[str, List[Route]]) -> Dict[str, SolutionMetrics]:
        """
        Compare multiple solutions.
        
        Args:
            solutions: Dict mapping solution name -> routes
            
        Returns:
            Dict mapping solution name -> metrics
        """
        results = {}
        for name, routes in solutions.items():
            results[name] = self.calculate_all_metrics(routes)
        return results
    
    def is_feasible(self, routes: List[Route]) -> Tuple[bool, List[str]]:
        """
        Check if a solution is feasible.
        
        Checks:
        1. All demand is satisfied
        2. Capacity constraints respected
        3. All routes start/end at valid depots
        
        Args:
            routes: List of routes
            
        Returns:
            (is_feasible, list of violation messages)
        """
        violations = []
        
        # Check capacity constraints
        for route in routes:
            if route.load > self.instance.truck_capacity:
                violations.append(
                    f"Route {route.id}: Load {route.load:.1f} exceeds "
                    f"capacity {self.instance.truck_capacity}"
                )
        
        # Check depot validity
        for route in routes:
            if route.depot not in self.instance.depots:
                violations.append(
                    f"Route {route.id}: Invalid depot {route.depot}"
                )
        
        # Check demand satisfaction
        demand_served = {node: 0.0 for node in self.instance.demand_nodes}
        for route in routes:
            for node, amount in route.deliveries.items():
                if node in demand_served:
                    demand_served[node] += amount
        
        for node, served in demand_served.items():
            required = self.instance.get_demand(node)
            if abs(served - required) > 1e-6:
                violations.append(
                    f"Node {node}: Served {served:.1f} vs required {required:.1f}"
                )
        
        return len(violations) == 0, violations
    
    def get_pareto_metrics(self, solutions: Dict[str, List[Route]]) -> np.ndarray:
        """
        Get objective values for Pareto analysis.
        
        Returns array of shape (n_solutions, 3) with columns [Z1, Z2, -Z3]
        (negated Z3 so all objectives are minimized)
        
        Args:
            solutions: Dict of named solutions
            
        Returns:
            Numpy array of objective values
        """
        metrics_list = []
        for name, routes in solutions.items():
            metrics = self.calculate_all_metrics(routes)
            # Negate Z3 since we want to maximize it but show as minimization
            metrics_list.append([
                metrics.z1_efficiency,
                metrics.z2_efficacy,
                -metrics.z3_equity  # Negate for consistent minimization
            ])
        
        return np.array(metrics_list)


def calculate_route_efficiency_score(route: Route, instance: VRPInstance) -> float:
    """
    Calculate efficiency score for a single route.
    
    Score = demand served / travel time
    
    Args:
        route: Route to evaluate
        instance: Problem instance
        
    Returns:
        Efficiency score (higher is better)
    """
    if route.cost <= 0:
        return float('inf')
    return route.load / route.cost


def calculate_route_efficacy_score(route: Route, instance: VRPInstance) -> float:
    """
    Calculate efficacy score for a single route.
    
    Score = average demand-weighted arrival time per pallet
    
    Args:
        route: Route to evaluate
        instance: Problem instance
        
    Returns:
        Efficacy score (lower is better)
    """
    if route.load <= 0:
        return 0.0
    
    weighted_time = 0.0
    for node in route.visits:
        arrival = route.arrival_times.get(node, 0)
        delivery = route.deliveries.get(node, 0)
        weighted_time += arrival * delivery
    
    return weighted_time / route.load


def pareto_dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """
    Check if solution a Pareto-dominates solution b.
    
    a dominates b if a is at least as good in all objectives
    and strictly better in at least one.
    
    Args:
        a, b: Objective vectors (assumed all minimization)
        
    Returns:
        True if a dominates b
    """
    return np.all(a <= b) and np.any(a < b)


def find_pareto_front(objective_values: np.ndarray) -> List[int]:
    """
    Find indices of Pareto-optimal solutions.
    
    Args:
        objective_values: Array of shape (n_solutions, n_objectives)
        
    Returns:
        List of indices of non-dominated solutions
    """
    n = len(objective_values)
    is_dominated = [False] * n
    
    for i in range(n):
        if is_dominated[i]:
            continue
        for j in range(n):
            if i != j and not is_dominated[j]:
                if pareto_dominates(objective_values[j], objective_values[i]):
                    is_dominated[i] = True
                    break
    
    return [i for i in range(n) if not is_dominated[i]]


if __name__ == '__main__':
    # Test metrics calculation
    from .data_loader import create_sample_instance
    from .route_generator import RouteGenerator
    
    print("Testing metrics calculation...")
    
    # Create sample instance
    instance = create_sample_instance()
    
    # Generate some routes
    generator = RouteGenerator(instance)
    routes = generator.generate_routes_greedy(seed=42)
    
    print(f"\nGenerated {len(routes)} routes:")
    for route in routes:
        print(f"  {route}")
    
    # Calculate metrics
    calculator = MetricsCalculator(instance)
    metrics = calculator.calculate_all_metrics(routes)
    
    print(f"\n{metrics}")
    
    # Check feasibility
    is_feasible, violations = calculator.is_feasible(routes)
    print(f"\nFeasible: {is_feasible}")
    if violations:
        print("Violations:")
        for v in violations:
            print(f"  - {v}")
    
    # Print service levels
    print("\nService levels:")
    for node, level in sorted(metrics.service_levels.items()):
        print(f"  {node}: {level:.4f}")
