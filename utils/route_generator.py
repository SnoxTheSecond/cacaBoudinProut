"""
Route Generation Module for Disaster Relief VRP

Handles enumeration of feasible routes for the MILP formulation:
- Generate all permutations of visit sequences
- Filter by capacity constraints
- Calculate route costs and arrival times
"""

import numpy as np
from itertools import permutations, combinations
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set, Iterator
from .data_loader import VRPInstance


@dataclass
class Route:
    """
    Represents a single vehicle route.
    
    Attributes:
        id: Unique route identifier
        depot: Starting/ending depot node
        visits: Ordered list of visited demand nodes
        deliveries: Dict mapping node -> pallets delivered
        cost: Total travel time for the route
        arrival_times: Dict mapping node -> arrival time at that node
        load: Total pallets delivered on this route
    """
    id: int
    depot: str
    visits: List[str]
    deliveries: Dict[str, float]
    cost: float
    arrival_times: Dict[str, float]
    load: float
    
    def __hash__(self):
        return hash((self.depot, tuple(self.visits)))
    
    def __eq__(self, other):
        if not isinstance(other, Route):
            return False
        return self.depot == other.depot and self.visits == other.visits
    
    def __str__(self):
        visit_str = ' -> '.join([self.depot] + self.visits + [self.depot])
        return f"Route {self.id}: {visit_str} (cost={self.cost:.2f}, load={self.load:.1f})"
    
    def get_sequence(self) -> List[str]:
        """Get full node sequence including depot at start and end"""
        return [self.depot] + self.visits + [self.depot]
    
    def get_arrival_time(self, node: str) -> float:
        """Get arrival time at a specific node"""
        return self.arrival_times.get(node, float('inf'))
    
    def is_feasible(self, capacity: float) -> bool:
        """Check if route respects capacity constraint"""
        return self.load <= capacity


class RouteGenerator:
    """
    Generates all feasible routes for MILP formulation.
    
    For small-scale problems, enumerates all possible route combinations.
    Uses pruning strategies to avoid generating clearly infeasible routes.
    """
    
    def __init__(self, instance: VRPInstance):
        """
        Initialize route generator.
        
        Args:
            instance: VRP problem instance
        """
        self.instance = instance
        self.routes: List[Route] = []
        self.route_counter = 0
    
    def calculate_route_cost(self, depot: str, visits: List[str]) -> float:
        """
        Calculate total travel time for a route.
        
        Args:
            depot: Starting depot
            visits: Ordered list of nodes to visit
            
        Returns:
            Total travel time (hours)
        """
        if not visits:
            return 0.0
        
        cost = 0.0
        current = depot
        
        for node in visits:
            cost += self.instance.get_distance(current, node)
            current = node
        
        # Return to depot
        cost += self.instance.get_distance(current, depot)
        
        return cost
    
    def calculate_arrival_times(self, depot: str, visits: List[str]) -> Dict[str, float]:
        """
        Calculate arrival times at each node in the route.
        
        Arrival time = cumulative travel time + cumulative unloading time
        
        Args:
            depot: Starting depot
            visits: Ordered list of nodes to visit
            
        Returns:
            Dict mapping node -> arrival time
        """
        arrival_times = {}
        
        if not visits:
            return arrival_times
        
        current = depot
        cumulative_time = 0.0
        
        for i, node in enumerate(visits):
            # Travel time to this node
            cumulative_time += self.instance.get_distance(current, node)
            
            # Arrival time at this node (before unloading)
            arrival_times[node] = cumulative_time
            
            # Add unloading time
            cumulative_time += self.instance.unloading_time
            
            current = node
        
        return arrival_times
    
    def is_capacity_feasible(self, visits: List[str], capacity: float = None) -> bool:
        """
        Check if visiting all nodes is feasible given capacity.
        
        For enumeration, we check total demand against capacity.
        
        Args:
            visits: List of nodes to visit
            capacity: Truck capacity (uses instance default if None)
            
        Returns:
            True if total demand <= capacity
        """
        if capacity is None:
            capacity = self.instance.truck_capacity
        
        total_demand = sum(self.instance.get_demand(n) for n in visits)
        return total_demand <= capacity
    
    def create_route(self, depot: str, visits: List[str], 
                     deliveries: Dict[str, float] = None) -> Route:
        """
        Create a Route object with calculated properties.
        
        Args:
            depot: Starting depot
            visits: Ordered list of nodes to visit
            deliveries: Optional dict of deliveries (defaults to full demand)
            
        Returns:
            Route object
        """
        # Default: deliver full demand at each node
        if deliveries is None:
            deliveries = {n: self.instance.get_demand(n) for n in visits}
        
        cost = self.calculate_route_cost(depot, visits)
        arrival_times = self.calculate_arrival_times(depot, visits)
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
    
    def generate_all_routes(self, 
                            max_stops: int = None,
                            capacity: float = None,
                            depots: List[str] = None) -> List[Route]:
        """
        Generate all feasible routes by enumeration.
        
        This method enumerates all possible route combinations and filters
        by capacity constraints. Use only for small-scale problems.
        
        Args:
            max_stops: Maximum number of stops per route (None = no limit)
            capacity: Truck capacity (uses instance default if None)
            depots: List of depots to consider (uses all if None)
            
        Returns:
            List of all feasible Route objects
        """
        if capacity is None:
            capacity = self.instance.truck_capacity
        
        if depots is None:
            depots = self.instance.depots
        
        if max_stops is None:
            max_stops = self.instance.n_demand_nodes
        
        self.routes = []
        self.route_counter = 0
        demand_nodes = self.instance.demand_nodes
        
        print(f"Generating routes for {len(demand_nodes)} demand nodes from {len(depots)} depot(s)...")
        
        # Generate routes of each length
        for n_stops in range(1, min(max_stops, len(demand_nodes)) + 1):
            # Generate all combinations of n_stops nodes
            for node_combo in combinations(demand_nodes, n_stops):
                # Check capacity feasibility for this combination
                if not self.is_capacity_feasible(node_combo, capacity):
                    continue
                
                # Generate all permutations of visit order
                for visit_order in permutations(node_combo):
                    visits = list(visit_order)
                    
                    # Create route for each depot
                    for depot in depots:
                        route = self.create_route(depot, visits)
                        self.routes.append(route)
        
        print(f"Generated {len(self.routes)} feasible routes")
        return self.routes
    
    def generate_routes_with_subsets(self, 
                                     capacity: float = None,
                                     depots: List[str] = None) -> List[Route]:
        """
        Generate routes where nodes can receive partial deliveries.
        
        This creates multiple routes that might visit the same nodes
        with different delivery amounts, useful for the MILP formulation.
        
        Args:
            capacity: Truck capacity
            depots: List of depots to consider
            
        Returns:
            List of feasible Route objects
        """
        # For the partitioning formulation, we just need routes with
        # the nodes they visit - the MILP will determine y_ir values
        return self.generate_all_routes(capacity=capacity, depots=depots)
    
    def generate_routes_greedy(self, 
                               depot: str = None,
                               seed: int = None) -> List[Route]:
        """
        Generate routes using nearest-neighbor greedy heuristic.
        
        Starting from depot, repeatedly add the nearest feasible node
        until capacity is reached, then start a new route.
        
        Args:
            depot: Starting depot (uses first depot if None)
            seed: Random seed for tie-breaking
            
        Returns:
            List of Route objects covering all demand
        """
        if depot is None:
            depot = self.instance.depots[0]
        
        if seed is not None:
            np.random.seed(seed)
        
        routes = []
        unvisited = set(self.instance.demand_nodes)
        capacity = self.instance.truck_capacity
        
        while unvisited:
            current = depot
            route_visits = []
            route_load = 0
            
            while unvisited:
                # Find nearest feasible unvisited node
                best_node = None
                best_dist = float('inf')
                
                for node in unvisited:
                    demand = self.instance.get_demand(node)
                    if route_load + demand <= capacity:
                        dist = self.instance.get_distance(current, node)
                        if dist < best_dist:
                            best_dist = dist
                            best_node = node
                
                if best_node is None:
                    break
                
                route_visits.append(best_node)
                route_load += self.instance.get_demand(best_node)
                unvisited.remove(best_node)
                current = best_node
            
            if route_visits:
                route = self.create_route(depot, route_visits)
                routes.append(route)
        
        return routes
    
    def generate_routes_savings(self, depot: str = None) -> List[Route]:
        """
        Generate routes using Clarke-Wright savings algorithm.
        
        Args:
            depot: Starting depot
            
        Returns:
            List of Route objects
        """
        if depot is None:
            depot = self.instance.depots[0]
        
        capacity = self.instance.truck_capacity
        demand_nodes = self.instance.demand_nodes
        
        # Initialize: one route per demand node
        node_routes: Dict[str, List[str]] = {n: [n] for n in demand_nodes}
        node_to_route: Dict[str, str] = {n: n for n in demand_nodes}  # node -> route key
        route_loads: Dict[str, float] = {n: self.instance.get_demand(n) for n in demand_nodes}
        
        # Calculate savings
        savings = []
        for i, n1 in enumerate(demand_nodes):
            for n2 in demand_nodes[i+1:]:
                s = (self.instance.get_distance(depot, n1) + 
                     self.instance.get_distance(depot, n2) -
                     self.instance.get_distance(n1, n2))
                savings.append((s, n1, n2))
        
        # Sort by savings (descending)
        savings.sort(reverse=True, key=lambda x: x[0])
        
        # Merge routes based on savings
        for s, n1, n2 in savings:
            if s <= 0:
                break
            
            route1_key = node_to_route.get(n1)
            route2_key = node_to_route.get(n2)
            
            if route1_key is None or route2_key is None:
                continue
            
            if route1_key == route2_key:
                continue
            
            route1 = node_routes.get(route1_key, [])
            route2 = node_routes.get(route2_key, [])
            
            if not route1 or not route2:
                continue
            
            # Check capacity feasibility of merge
            combined_load = route_loads[route1_key] + route_loads[route2_key]
            if combined_load > capacity:
                continue
            
            # Check if n1 and n2 are at route endpoints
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
            
            for node in route2:
                node_to_route[node] = route1_key
        
        # Create Route objects
        routes = []
        for key, visits in node_routes.items():
            if visits:
                route = self.create_route(depot, visits)
                routes.append(route)
        
        return routes
    
    def get_route_matrix(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get route data in matrix form for MILP formulation.
        
        Returns:
            c_r: Route costs (1D array)
            a_ir: Arrival times (2D array: nodes x routes)  
            delta_ir: Binary visit indicators (2D array: nodes x routes)
        """
        n_routes = len(self.routes)
        n_nodes = len(self.instance.demand_nodes)
        
        c_r = np.zeros(n_routes)
        a_ir = np.zeros((n_nodes, n_routes))
        delta_ir = np.zeros((n_nodes, n_routes))
        
        node_to_idx = {n: i for i, n in enumerate(self.instance.demand_nodes)}
        
        for r, route in enumerate(self.routes):
            c_r[r] = route.cost
            
            for node in route.visits:
                if node in node_to_idx:
                    i = node_to_idx[node]
                    delta_ir[i, r] = 1
                    a_ir[i, r] = route.arrival_times.get(node, 0)
        
        return c_r, a_ir, delta_ir
    
    def filter_routes(self, 
                      max_cost: float = None,
                      max_stops: int = None,
                      required_nodes: Set[str] = None) -> List[Route]:
        """
        Filter generated routes by additional criteria.
        
        Args:
            max_cost: Maximum route cost
            max_stops: Maximum number of stops
            required_nodes: Set of nodes that must be visited
            
        Returns:
            Filtered list of routes
        """
        filtered = self.routes.copy()
        
        if max_cost is not None:
            filtered = [r for r in filtered if r.cost <= max_cost]
        
        if max_stops is not None:
            filtered = [r for r in filtered if len(r.visits) <= max_stops]
        
        if required_nodes is not None:
            filtered = [r for r in filtered 
                       if required_nodes.issubset(set(r.visits))]
        
        return filtered
    
    def print_routes_summary(self):
        """Print summary of generated routes"""
        print(f"\n{'='*60}")
        print(f"Route Generation Summary")
        print(f"{'='*60}")
        print(f"Total routes generated: {len(self.routes)}")
        
        if self.routes:
            costs = [r.cost for r in self.routes]
            loads = [r.load for r in self.routes]
            stops = [len(r.visits) for r in self.routes]
            
            print(f"\nCost statistics:")
            print(f"  Min: {min(costs):.2f}, Max: {max(costs):.2f}, "
                  f"Avg: {np.mean(costs):.2f}")
            
            print(f"\nLoad statistics:")
            print(f"  Min: {min(loads):.1f}, Max: {max(loads):.1f}, "
                  f"Avg: {np.mean(loads):.1f}")
            
            print(f"\nStops per route:")
            print(f"  Min: {min(stops)}, Max: {max(stops)}, "
                  f"Avg: {np.mean(stops):.1f}")
            
            # Routes by depot
            depot_counts = {}
            for route in self.routes:
                depot_counts[route.depot] = depot_counts.get(route.depot, 0) + 1
            
            print(f"\nRoutes by depot:")
            for depot, count in depot_counts.items():
                print(f"  {depot}: {count} routes")


def enumerate_routes_for_milp(instance: VRPInstance, 
                              max_stops: int = None) -> Tuple[List[Route], np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience function to enumerate routes and get MILP matrices.
    
    Args:
        instance: VRP problem instance
        max_stops: Maximum stops per route
        
    Returns:
        routes: List of Route objects
        c_r: Route costs
        a_ir: Arrival time matrix
        delta_ir: Visit indicator matrix
    """
    generator = RouteGenerator(instance)
    routes = generator.generate_all_routes(max_stops=max_stops)
    c_r, a_ir, delta_ir = generator.get_route_matrix()
    
    generator.print_routes_summary()
    
    return routes, c_r, a_ir, delta_ir


if __name__ == '__main__':
    from .data_loader import create_sample_instance
    
    # Test route generation
    print("Testing route generation with sample instance...")
    instance = create_sample_instance()
    
    generator = RouteGenerator(instance)
    
    # Test full enumeration
    print("\n1. Full enumeration:")
    routes = generator.generate_all_routes()
    generator.print_routes_summary()
    
    # Print first few routes
    print("\nFirst 10 routes:")
    for route in routes[:10]:
        print(f"  {route}")
    
    # Test greedy generation
    print("\n2. Greedy nearest-neighbor:")
    greedy_routes = generator.generate_routes_greedy(seed=42)
    print(f"Generated {len(greedy_routes)} routes")
    for route in greedy_routes:
        print(f"  {route}")
    
    # Test savings algorithm
    print("\n3. Clarke-Wright savings:")
    savings_routes = generator.generate_routes_savings()
    print(f"Generated {len(savings_routes)} routes")
    for route in savings_routes:
        print(f"  {route}")
    
    # Get matrices for MILP
    print("\n4. MILP matrices:")
    routes = generator.generate_all_routes()
    c_r, a_ir, delta_ir = generator.get_route_matrix()
    print(f"Route costs shape: {c_r.shape}")
    print(f"Arrival times shape: {a_ir.shape}")
    print(f"Visit indicators shape: {delta_ir.shape}")
