"""
MILP Solver for Disaster Relief VRP

Implements the set-partitioning formulation from Huang et al. (2012) using Pyomo.
Solves three objective variants:
- Z1: Efficiency (minimize total travel time)
- Z2: Efficacy (minimize demand-weighted arrival times)
- Z3: Equity (maximize minimum service level)
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import VRPInstance
from utils.route_generator import Route, RouteGenerator
from utils.metrics import MetricsCalculator, SolutionMetrics

try:
    from pyomo.environ import (
        ConcreteModel, Var, Objective, Constraint, ConstraintList,
        Binary, NonNegativeReals, NonNegativeIntegers, Reals,
        SolverFactory, maximize, minimize, value, TerminationCondition
    )
    PYOMO_AVAILABLE = True
except ImportError:
    PYOMO_AVAILABLE = False
    print("Warning: Pyomo not installed. Install with: pip install pyomo")

try:
    from ortools.sat.python import cp_model
    ORTOOLS_AVAILABLE = True
except ImportError:
    ORTOOLS_AVAILABLE = False


@dataclass
class MILPSolution:
    """
    Container for MILP solution results.
    
    Attributes:
        objective_value: Optimal objective value
        objective_type: Which objective was optimized ('z1', 'z2', 'z3')
        selected_routes: List of selected Route objects
        route_selections: Binary dict of route_id -> selected
        deliveries: Dict of node -> {route_id: amount}
        solve_time: Solution time in seconds
        status: Solver status
        gap: Optimality gap (if available)
        metrics: Calculated solution metrics
    """
    objective_value: float
    objective_type: str
    selected_routes: List[Route]
    route_selections: Dict[int, int]
    deliveries: Dict[str, Dict[int, float]]
    solve_time: float
    status: str
    gap: float = 0.0
    metrics: Optional[SolutionMetrics] = None
    
    def __str__(self) -> str:
        routes_str = ", ".join([f"R{r.id}" for r in self.selected_routes])
        return (f"MILP Solution ({self.objective_type}):\n"
                f"  Objective: {self.objective_value:.4f}\n"
                f"  Status: {self.status}\n"
                f"  Routes ({len(self.selected_routes)}): {routes_str}\n"
                f"  Solve time: {self.solve_time:.2f}s")


class VRPMILPSolver:
    """
    MILP solver for the disaster relief VRP using Pyomo.
    
    Implements the set-partitioning formulation from Huang et al. (2012):
    
    Decision variables:
    - x_r ∈ {0,1}: Route selection
    - y_ir ≥ 0: Pallets delivered to node i on route r
    
    Constraints:
    - (1b) Truck limit: sum_r x_r ≤ K per depot
    - (1c) Visit-delivery link: y_ir ≤ d_i * δ_ir * x_r
    - (1d) Capacity: sum_i y_ir ≤ Q * x_r
    - (1e) Demand satisfaction: sum_r y_ir = d_i for all i
    """
    
    def __init__(self, instance: VRPInstance, routes: List[Route] = None,
                 solver: str = 'glpk', time_limit: int = 300):
        """
        Initialize MILP solver.
        
        Args:
            instance: VRP problem instance
            routes: Pre-generated routes (will enumerate if None)
            solver: Solver name ('glpk', 'cbc', 'gurobi', 'cplex')
            time_limit: Time limit in seconds
        """
        if not PYOMO_AVAILABLE:
            raise ImportError("Pyomo is required for MILP solver")
        
        self.instance = instance
        self.solver_name = solver
        self.time_limit = time_limit
        
        # Generate routes if not provided
        if routes is None:
            generator = RouteGenerator(instance)
            self.routes = generator.generate_all_routes()
        else:
            self.routes = routes
        
        self.n_routes = len(self.routes)
        self.n_nodes = len(instance.demand_nodes)
        
        # Build index mappings
        self.route_to_idx = {r.id: i for i, r in enumerate(self.routes)}
        self.idx_to_route = {i: r for r, i in self.route_to_idx.items()}
        self.node_to_idx = {n: i for i, n in enumerate(instance.demand_nodes)}
        self.idx_to_node = {i: n for n, i in self.node_to_idx.items()}
        
        # Precompute matrices
        self._build_matrices()
        
        # Model and solver
        self.model = None
        self.solver = None
    
    def _build_matrices(self):
        """Build coefficient matrices for the MILP"""
        # Route costs c_r
        self.c = np.array([r.cost for r in self.routes])
        
        # Arrival times a_ir (nodes x routes)
        self.a = np.zeros((self.n_nodes, self.n_routes))
        
        # Visit indicators δ_ir (nodes x routes)
        self.delta = np.zeros((self.n_nodes, self.n_routes))
        
        # Demands d_i
        self.d = np.array([self.instance.get_demand(n) 
                          for n in self.instance.demand_nodes])
        
        # Depot-route mapping
        self.depot_routes = {depot: [] for depot in self.instance.depots}
        
        for r_idx, route in enumerate(self.routes):
            # Add to depot mapping
            if route.depot in self.depot_routes:
                self.depot_routes[route.depot].append(r_idx)
            
            # Fill matrices
            for node in route.visits:
                if node in self.node_to_idx:
                    n_idx = self.node_to_idx[node]
                    self.delta[n_idx, r_idx] = 1
                    self.a[n_idx, r_idx] = route.arrival_times.get(node, 0)
    
    def _create_base_model(self) -> ConcreteModel:
        """Create base Pyomo model with variables and constraints"""
        model = ConcreteModel()
        
        # Sets
        R = range(self.n_routes)  # Routes
        I = range(self.n_nodes)   # Demand nodes
        
        # Decision variables
        # x_r: Binary route selection
        model.x = Var(R, domain=Binary)
        
        # y_ir: Delivery amounts (continuous since pallets are divisible)
        model.y = Var(I, R, domain=NonNegativeReals)
        
        # Constraint (1b): Truck limit per depot
        model.truck_limit = ConstraintList()
        for depot in self.instance.depots:
            depot_routes = self.depot_routes.get(depot, [])
            if depot_routes:
                num_trucks = self.instance.num_trucks.get(depot, 100)
                model.truck_limit.add(
                    sum(model.x[r] for r in depot_routes) <= num_trucks
                )
        
        # Constraint (1c): Link delivery to route selection
        # y_ir ≤ d_i * δ_ir * x_r
        model.delivery_link = ConstraintList()
        for i in I:
            for r in R:
                if self.delta[i, r] > 0:
                    model.delivery_link.add(
                        model.y[i, r] <= self.d[i] * self.delta[i, r] * model.x[r]
                    )
                else:
                    # If route doesn't visit node, no delivery
                    model.delivery_link.add(model.y[i, r] == 0)
        
        # Constraint (1d): Capacity constraint
        # sum_i y_ir ≤ Q * x_r
        model.capacity = ConstraintList()
        Q = self.instance.truck_capacity
        for r in R:
            model.capacity.add(
                sum(model.y[i, r] for i in I) <= Q * model.x[r]
            )
        
        # Constraint (1e): Demand satisfaction
        # sum_r y_ir = d_i for all i
        model.demand = ConstraintList()
        for i in I:
            model.demand.add(
                sum(model.y[i, r] for r in R) == self.d[i]
            )
        
        return model
    
    def solve_z1(self, verbose: bool = True) -> MILPSolution:
        """
        Solve for Z1: Minimize total travel time (efficiency).
        
        min sum_r c_r * x_r
        
        Args:
            verbose: Print progress messages
            
        Returns:
            MILPSolution object
        """
        if verbose:
            print("Solving Z1: Efficiency (Minimize Total Travel Time)...")
        
        model = self._create_base_model()
        R = range(self.n_routes)
        
        # Objective: minimize total cost
        model.obj = Objective(
            expr=sum(self.c[r] * model.x[r] for r in R),
            sense=minimize
        )
        
        return self._solve_model(model, 'z1', verbose)
    
    def solve_z2(self, verbose: bool = True) -> MILPSolution:
        """
        Solve for Z2: Minimize demand-weighted arrival times (efficacy).
        
        min sum_i sum_r a_ir * y_ir
        
        Args:
            verbose: Print progress messages
            
        Returns:
            MILPSolution object
        """
        if verbose:
            print("Solving Z2: Efficacy (Minimize Demand-Weighted Arrivals)...")
        
        model = self._create_base_model()
        R = range(self.n_routes)
        I = range(self.n_nodes)
        
        # Objective: minimize weighted arrival times
        model.obj = Objective(
            expr=sum(self.a[i, r] * model.y[i, r] for i in I for r in R),
            sense=minimize
        )
        
        return self._solve_model(model, 'z2', verbose)
    
    def solve_z3(self, verbose: bool = True) -> MILPSolution:
        """
        Solve for Z3: Maximize minimum service level (equity).
        
        max α
        s.t. α ≤ s_i for all i
        where s_i = (1/d_i) * sum_r a_ir * y_ir
        
        This is reformulated as:
        max α
        s.t. α * d_i ≤ sum_r a_ir * y_ir for all i
        
        Args:
            verbose: Print progress messages
            
        Returns:
            MILPSolution object
        """
        if verbose:
            print("Solving Z3: Equity (Maximize Minimum Service Level)...")
        
        model = self._create_base_model()
        R = range(self.n_routes)
        I = range(self.n_nodes)
        
        # Add auxiliary variable α (service level lower bound)
        model.alpha = Var(domain=Reals, bounds=(0, None))
        
        # Constraint: α ≤ s_i = (1/d_i) * sum_r a_ir * y_ir
        # Reformulated as: α * d_i ≤ sum_r a_ir * y_ir
        model.equity = ConstraintList()
        for i in I:
            if self.d[i] > 0:
                model.equity.add(
                    model.alpha * self.d[i] <= sum(self.a[i, r] * model.y[i, r] for r in R)
                )
        
        # Objective: maximize α (which means maximize the worst service level)
        # Note: Lower service level = better service, so we're actually
        # maximizing the minimum weighted arrival time per unit demand
        # This ensures no node is disproportionately delayed
        model.obj = Objective(expr=model.alpha, sense=maximize)
        
        return self._solve_model(model, 'z3', verbose)
    
    def solve_z3_minmax(self, verbose: bool = True) -> MILPSolution:
        """
        Alternative Z3: Minimize maximum service level (min-max formulation).
        
        min β
        s.t. s_i ≤ β for all i
        
        This version minimizes the worst (highest) service level,
        ensuring the worst-served node is as good as possible.
        
        Args:
            verbose: Print progress messages
            
        Returns:
            MILPSolution object
        """
        if verbose:
            print("Solving Z3 (min-max): Minimize Maximum Service Level...")
        
        model = self._create_base_model()
        R = range(self.n_routes)
        I = range(self.n_nodes)
        
        # Add auxiliary variable β (service level upper bound)
        model.beta = Var(domain=NonNegativeReals)
        
        # Constraint: s_i ≤ β
        # (1/d_i) * sum_r a_ir * y_ir ≤ β
        # sum_r a_ir * y_ir ≤ β * d_i
        model.equity = ConstraintList()
        for i in I:
            if self.d[i] > 0:
                model.equity.add(
                    sum(self.a[i, r] * model.y[i, r] for r in R) <= model.beta * self.d[i]
                )
        
        # Objective: minimize β
        model.obj = Objective(expr=model.beta, sense=minimize)
        
        return self._solve_model(model, 'z3_minmax', verbose)
    
    def _solve_model(self, model: ConcreteModel, obj_type: str,
                     verbose: bool = True) -> MILPSolution:
        """
        Solve the Pyomo model and extract solution.
        
        Args:
            model: Pyomo ConcreteModel
            obj_type: Objective type identifier
            verbose: Print progress
            
        Returns:
            MILPSolution object
        """
        import time
        
        # Create solver
        solver = SolverFactory(self.solver_name)
        
        # Set time limit if supported
        if self.solver_name == 'glpk':
            solver.options['tmlim'] = self.time_limit
        elif self.solver_name == 'cbc':
            solver.options['seconds'] = self.time_limit
        elif self.solver_name in ['gurobi', 'gurobi_direct']:
            solver.options['TimeLimit'] = self.time_limit
        elif self.solver_name == 'cplex':
            solver.options['timelimit'] = self.time_limit
        
        # Solve
        start_time = time.time()
        try:
            results = solver.solve(model, tee=verbose)
        except Exception as e:
            print(f"Solver error: {e}")
            return MILPSolution(
                objective_value=float('inf'),
                objective_type=obj_type,
                selected_routes=[],
                route_selections={},
                deliveries={},
                solve_time=time.time() - start_time,
                status='error',
                gap=1.0
            )
        
        solve_time = time.time() - start_time
        
        # Check termination status
        status = str(results.solver.termination_condition)
        
        if results.solver.termination_condition not in [
            TerminationCondition.optimal,
            TerminationCondition.feasible
        ]:
            if verbose:
                print(f"Solver terminated with status: {status}")
            return MILPSolution(
                objective_value=float('inf'),
                objective_type=obj_type,
                selected_routes=[],
                route_selections={},
                deliveries={},
                solve_time=solve_time,
                status=status
            )
        
        # Extract solution
        objective_value = value(model.obj)
        
        # Get selected routes
        route_selections = {}
        selected_routes = []
        for r_idx in range(self.n_routes):
            x_val = value(model.x[r_idx])
            if x_val is not None and x_val > 0.5:
                route_selections[self.routes[r_idx].id] = 1
                selected_routes.append(self.routes[r_idx])
            else:
                route_selections[self.routes[r_idx].id] = 0
        
        # Get deliveries
        deliveries = {node: {} for node in self.instance.demand_nodes}
        for i, node in enumerate(self.instance.demand_nodes):
            for r_idx in range(self.n_routes):
                y_val = value(model.y[i, r_idx])
                if y_val is not None and y_val > 1e-6:
                    route_id = self.routes[r_idx].id
                    deliveries[node][route_id] = y_val
        
        # Calculate metrics
        calculator = MetricsCalculator(self.instance)
        metrics = calculator.calculate_all_metrics(selected_routes, deliveries)
        
        solution = MILPSolution(
            objective_value=objective_value,
            objective_type=obj_type,
            selected_routes=selected_routes,
            route_selections=route_selections,
            deliveries=deliveries,
            solve_time=solve_time,
            status=status,
            metrics=metrics
        )
        
        if verbose:
            print(f"\n{solution}")
            if metrics:
                print(f"\n{metrics}")
        
        return solution
    
    def solve_all(self, verbose: bool = True) -> Dict[str, MILPSolution]:
        """
        Solve all three objective variants.
        
        Args:
            verbose: Print progress
            
        Returns:
            Dict mapping objective name to solution
        """
        solutions = {}
        
        solutions['z1'] = self.solve_z1(verbose)
        solutions['z2'] = self.solve_z2(verbose)
        solutions['z3'] = self.solve_z3_minmax(verbose)
        
        return solutions
    
    def solve_weighted(self, weights: Dict[str, float],
                       verbose: bool = True) -> MILPSolution:
        """
        Solve weighted-sum scalarization of objectives.
        
        min w1*Z1 + w2*Z2 - w3*α (note: Z3 is maximized so we negate)
        
        Args:
            weights: Dict with keys 'z1', 'z2', 'z3' and weight values
            verbose: Print progress
            
        Returns:
            MILPSolution object
        """
        if verbose:
            print(f"Solving weighted objective: {weights}...")
        
        model = self._create_base_model()
        R = range(self.n_routes)
        I = range(self.n_nodes)
        
        w1 = weights.get('z1', 0)
        w2 = weights.get('z2', 0)
        w3 = weights.get('z3', 0)
        
        # Z1 term
        z1_expr = sum(self.c[r] * model.x[r] for r in R)
        
        # Z2 term
        z2_expr = sum(self.a[i, r] * model.y[i, r] for i in I for r in R)
        
        # Z3 term (using min-max formulation)
        if w3 > 0:
            model.beta = Var(domain=NonNegativeReals)
            model.equity = ConstraintList()
            for i in I:
                if self.d[i] > 0:
                    model.equity.add(
                        sum(self.a[i, r] * model.y[i, r] for r in R) <= model.beta * self.d[i]
                    )
            z3_expr = model.beta
        else:
            z3_expr = 0
        
        # Combined objective (all terms minimized)
        model.obj = Objective(
            expr=w1 * z1_expr + w2 * z2_expr + w3 * z3_expr,
            sense=minimize
        )
        
        return self._solve_model(model, f'weighted_{w1}_{w2}_{w3}', verbose)
    
    def generate_pareto_front(self, n_points: int = 10,
                              verbose: bool = True) -> List[MILPSolution]:
        """
        Generate Pareto front using weighted-sum method.
        
        Args:
            n_points: Number of points to generate
            verbose: Print progress
            
        Returns:
            List of Pareto-optimal solutions
        """
        solutions = []
        
        # Generate weight combinations
        for i in range(n_points + 1):
            for j in range(n_points + 1 - i):
                k = n_points - i - j
                
                w1 = i / n_points
                w2 = j / n_points
                w3 = k / n_points
                
                if w1 + w2 + w3 < 0.01:  # Skip zero weights
                    continue
                
                weights = {'z1': w1, 'z2': w2, 'z3': w3}
                sol = self.solve_weighted(weights, verbose=False)
                
                if sol.status in ['optimal', 'feasible']:
                    solutions.append(sol)
                
                if verbose:
                    print(f"  Weight ({w1:.2f}, {w2:.2f}, {w3:.2f}): "
                          f"obj={sol.objective_value:.2f}")
        
        return solutions


class ORToolsSolver:
    """
    Alternative solver using Google OR-Tools CP-SAT.
    
    Useful when Pyomo/GLPK is not available or for faster solving
    on certain problem types.
    """
    
    def __init__(self, instance: VRPInstance, routes: List[Route] = None,
                 time_limit: int = 300):
        """
        Initialize OR-Tools solver.
        
        Args:
            instance: VRP problem instance
            routes: Pre-generated routes
            time_limit: Time limit in seconds
        """
        if not ORTOOLS_AVAILABLE:
            raise ImportError("OR-Tools not available")
        
        self.instance = instance
        self.time_limit = time_limit
        
        if routes is None:
            generator = RouteGenerator(instance)
            self.routes = generator.generate_all_routes()
        else:
            self.routes = routes
        
        self.n_routes = len(self.routes)
        self.n_nodes = len(instance.demand_nodes)
        self.node_to_idx = {n: i for i, n in enumerate(instance.demand_nodes)}
    
    def solve_z1(self, verbose: bool = True) -> MILPSolution:
        """Solve Z1 using OR-Tools CP-SAT"""
        model = cp_model.CpModel()
        
        # Scale costs to integers
        scale = 1000
        
        # Variables
        x = [model.NewBoolVar(f'x_{r}') for r in range(self.n_routes)]
        
        # Objective: minimize total cost
        costs = [int(r.cost * scale) for r in self.routes]
        model.Minimize(sum(costs[r] * x[r] for r in range(self.n_routes)))
        
        # Constraint: cover all demand nodes
        for node in self.instance.demand_nodes:
            covering_routes = [r for r, route in enumerate(self.routes) 
                              if node in route.visits]
            model.Add(sum(x[r] for r in covering_routes) >= 1)
        
        # Truck limits
        for depot in self.instance.depots:
            depot_routes = [r for r, route in enumerate(self.routes)
                           if route.depot == depot]
            num_trucks = self.instance.num_trucks.get(depot, 100)
            model.Add(sum(x[r] for r in depot_routes) <= num_trucks)
        
        # Solve
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit
        
        import time
        start = time.time()
        status = solver.Solve(model)
        solve_time = time.time() - start
        
        if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            selected = [self.routes[r] for r in range(self.n_routes) 
                       if solver.Value(x[r]) == 1]
            obj_value = solver.ObjectiveValue() / scale
            
            calculator = MetricsCalculator(self.instance)
            metrics = calculator.calculate_all_metrics(selected)
            
            return MILPSolution(
                objective_value=obj_value,
                objective_type='z1',
                selected_routes=selected,
                route_selections={r.id: 1 for r in selected},
                deliveries={},
                solve_time=solve_time,
                status='optimal' if status == cp_model.OPTIMAL else 'feasible',
                metrics=metrics
            )
        else:
            return MILPSolution(
                objective_value=float('inf'),
                objective_type='z1',
                selected_routes=[],
                route_selections={},
                deliveries={},
                solve_time=solve_time,
                status='infeasible'
            )


def solve_small_scenario(instance: VRPInstance, 
                         solver: str = 'glpk',
                         time_limit: int = 300,
                         verbose: bool = True) -> Dict[str, MILPSolution]:
    """
    Solve small-scale scenario optimally using MILP.
    
    Args:
        instance: Small-scale VRP instance
        solver: Solver name
        time_limit: Time limit per solve
        verbose: Print progress
        
    Returns:
        Dict of solutions for Z1, Z2, Z3
    """
    # Generate all routes
    generator = RouteGenerator(instance)
    routes = generator.generate_all_routes()
    generator.print_routes_summary()
    
    # Solve MILP
    milp = VRPMILPSolver(instance, routes, solver=solver, time_limit=time_limit)
    solutions = milp.solve_all(verbose=verbose)
    
    return solutions


if __name__ == '__main__':
    from utils.data_loader import create_sample_instance
    
    print("Testing MILP solver with sample instance...")
    
    # Create sample instance
    instance = create_sample_instance()
    print(f"\nInstance: {instance.name}")
    print(f"Nodes: {instance.n_nodes}, Demand nodes: {instance.n_demand_nodes}")
    print(f"Total demand: {instance.total_demand}")
    
    # Try to solve
    try:
        solutions = solve_small_scenario(instance, solver='glpk', verbose=True)
        
        print("\n" + "="*60)
        print("SOLUTION COMPARISON")
        print("="*60)
        
        for obj_name, sol in solutions.items():
            print(f"\n{obj_name.upper()}:")
            print(f"  Objective: {sol.objective_value:.4f}")
            print(f"  Routes: {[r.id for r in sol.selected_routes]}")
            if sol.metrics:
                print(f"  Z1={sol.metrics.z1_efficiency:.2f}, "
                      f"Z2={sol.metrics.z2_efficacy:.2f}, "
                      f"Z3={sol.metrics.z3_equity:.4f}")
    
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure Pyomo and GLPK are installed:")
        print("  pip install pyomo")
        print("  # Install GLPK (Ubuntu): sudo apt-get install glpk-utils")
        print("  # Install GLPK (Mac): brew install glpk")
