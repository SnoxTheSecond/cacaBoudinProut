#!/usr/bin/env python3
"""
Disaster Relief VRP - Main Entry Point

This script provides a command-line interface for running the VRP analysis.

Usage:
    python main.py --scenario small --solver milp
    python main.py --scenario large --solver grasp
    python main.py --all
"""

import argparse
import sys
import os
from pathlib import Path

# Ensure project root is in path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils.data_loader import DataLoader, create_sample_instance, create_large_sample_instance
from utils.route_generator import RouteGenerator
from utils.metrics import MetricsCalculator
from utils.visualization import VRPVisualizer
from report.generate_report import ReportGenerator


def run_small_scenario(data_path: str = None, solver: str = 'glpk', verbose: bool = True):
    """
    Run small-scale scenario with MILP.
    
    Args:
        data_path: Path to case_data.xlsx
        solver: MILP solver to use
        verbose: Print progress
        
    Returns:
        Dict of solutions
    """
    print("\n" + "="*60)
    print("SMALL-SCALE SCENARIO (MILP)")
    print("="*60)
    
    # Load data
    if data_path and Path(data_path).exists():
        loader = DataLoader(data_path)
        instance = loader.load_small_scenario()
    else:
        print("Using sample instance")
        instance = create_sample_instance()
    
    print(f"\nInstance: {instance.name}")
    print(f"Depots: {instance.depots}")
    print(f"Demand nodes: {instance.demand_nodes}")
    print(f"Total demand: {instance.total_demand:.0f} pallets")
    
    # Try MILP solver
    try:
        from models.milp_solver import solve_small_scenario
        solutions = solve_small_scenario(instance, solver=solver, verbose=verbose)
    except Exception as e:
        print(f"\nMILP solver failed: {e}")
        print("Falling back to GRASP heuristic...")
        
        from heuristics.grasp import GRASPSolver
        grasp = GRASPSolver(instance, max_iterations=50, verbose=verbose)
        solutions = grasp.solve_all()
    
    # Print summary
    print("\n" + "-"*40)
    print("SOLUTION SUMMARY")
    print("-"*40)
    
    for name, sol in solutions.items():
        if hasattr(sol, 'metrics') and sol.metrics:
            m = sol.metrics
            print(f"\n{name.upper()}:")
            print(f"  Z1 (Efficiency): {m.z1_efficiency:.2f}")
            print(f"  Z2 (Efficacy):   {m.z2_efficacy:.2f}")
            print(f"  Z3 (Equity):     {m.z3_equity:.4f}")
            print(f"  Routes: {m.num_routes}")
    
    return solutions


def run_large_scenario(data_path: str = None, verbose: bool = True):
    """
    Run large-scale scenario with heuristics.
    
    Args:
        data_path: Path to case_data.xlsx
        verbose: Print progress
        
    Returns:
        Dict of solutions
    """
    print("\n" + "="*60)
    print("LARGE-SCALE SCENARIO (HEURISTICS)")
    print("="*60)
    
    # Load data
    if data_path and Path(data_path).exists():
        loader = DataLoader(data_path)
        instance = loader.load_large_scenario()
    else:
        print("Using sample instance")
        instance = create_large_sample_instance()
    
    print(f"\nInstance: {instance.name}")
    print(f"Depots: {instance.depots}")
    print(f"Demand nodes: {len(instance.demand_nodes)}")
    print(f"Total demand: {instance.total_demand:.0f} pallets")
    
    # Run GRASP
    from heuristics.grasp import solve_large_scenario_grasp
    print("\n1. Running GRASP...")
    grasp_solutions = solve_large_scenario_grasp(
        instance,
        max_iterations=30,
        max_time=120,
        verbose=verbose
    )
    
    # Run Two-Phase Equity
    from heuristics.equity_heuristic import solve_equity_heuristic
    print("\n2. Running Two-Phase Equity Heuristic...")
    equity_solution = solve_equity_heuristic(
        instance,
        beta_values=[0.25, 0.5, 0.75],
        verbose=verbose
    )
    
    # Combine solutions
    solutions = {}
    for name, sol in grasp_solutions.items():
        solutions[f"GRASP_{name}"] = sol
    solutions['Equity_2Phase'] = equity_solution
    
    # Print summary
    print("\n" + "-"*40)
    print("SOLUTION SUMMARY")
    print("-"*40)
    
    for name, sol in solutions.items():
        if hasattr(sol, 'metrics') and sol.metrics:
            m = sol.metrics
            print(f"\n{name}:")
            print(f"  Z1 (Efficiency): {m.z1_efficiency:.2f}")
            print(f"  Z2 (Efficacy):   {m.z2_efficacy:.2f}")
            print(f"  Z3 (Equity):     {m.z3_equity:.4f}")
            print(f"  Routes: {m.num_routes}")
    
    return solutions


def run_all(data_path: str = None, verbose: bool = True):
    """
    Run complete analysis for both scenarios.
    
    Args:
        data_path: Path to case_data.xlsx
        verbose: Print progress
    """
    print("\n" + "="*60)
    print("DISASTER RELIEF VRP - COMPLETE ANALYSIS")
    print("="*60)
    
    # Run both scenarios
    small_solutions = run_small_scenario(data_path, verbose=verbose)
    large_solutions = run_large_scenario(data_path, verbose=verbose)
    
    # Generate reports
    print("\n" + "="*60)
    print("GENERATING REPORTS")
    print("="*60)
    
    report_gen = ReportGenerator('report/output')
    
    # Extract metrics
    small_metrics = {}
    for name, sol in small_solutions.items():
        if hasattr(sol, 'metrics') and sol.metrics:
            small_metrics[name] = sol.metrics
    
    large_metrics = {}
    for name, sol in large_solutions.items():
        if hasattr(sol, 'metrics') and sol.metrics:
            large_metrics[name] = sol.metrics
    
    # Load instances for reports
    if data_path and Path(data_path).exists():
        loader = DataLoader(data_path)
        small_instance = loader.load_small_scenario()
        large_instance = loader.load_large_scenario()
    else:
        small_instance = create_sample_instance()
        large_instance = create_large_sample_instance()
    
    # Generate reports
    report_gen.generate_markdown_report(
        small_instance, small_solutions, small_metrics, 'small'
    )
    
    report_gen.generate_markdown_report(
        large_instance, large_solutions, large_metrics, 'large'
    )
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print("\nOutput files:")
    print("  📄 report/output/vrp_report_small.md")
    print("  📄 report/output/vrp_report_large.md")
    print("  📊 report/output/figures/")


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description='Disaster Relief VRP Optimizer',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --scenario small --solver glpk
  python main.py --scenario large
  python main.py --all
  python main.py --data data/case_data.xlsx --all
        """
    )
    
    parser.add_argument(
        '--scenario', '-s',
        choices=['small', 'large'],
        help='Scenario to solve'
    )
    
    parser.add_argument(
        '--solver',
        choices=['glpk', 'cbc', 'gurobi', 'cplex'],
        default='glpk',
        help='MILP solver for small scenario (default: glpk)'
    )
    
    parser.add_argument(
        '--data', '-d',
        default='data/case_data.xlsx',
        help='Path to case_data.xlsx'
    )
    
    parser.add_argument(
        '--all', '-a',
        action='store_true',
        help='Run complete analysis for both scenarios'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        default=True,
        help='Print detailed progress'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress detailed output'
    )
    
    parser.add_argument(
        '--generate-data',
        action='store_true',
        help='Generate sample data file'
    )
    
    args = parser.parse_args()
    
    verbose = not args.quiet
    
    # Generate sample data if requested
    if args.generate_data:
        from data.generate_sample_data import generate_sample_data
        generate_sample_data(args.data)
        return
    
    # Run analysis
    if args.all:
        run_all(args.data, verbose)
    elif args.scenario == 'small':
        run_small_scenario(args.data, args.solver, verbose)
    elif args.scenario == 'large':
        run_large_scenario(args.data, verbose)
    else:
        parser.print_help()
        print("\n⚠️  Please specify --scenario or --all")


if __name__ == '__main__':
    main()
