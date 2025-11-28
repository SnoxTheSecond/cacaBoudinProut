# 🚚 Disaster Relief Vehicle Routing Problem (VRP)

A comprehensive implementation for solving capacitated multi-depot VRP for disaster relief logistics, based on Huang et al. (2012) "Models for Relief Routing".

## 📋 Problem Overview

This project addresses disaster relief logistics optimization with three competing objectives:

1. **Efficiency (Z1)** — Minimize total routing time
2. **Efficacy (Z2)** — Minimize demand-weighted arrival times  
3. **Equity (Z3)** — Maximize fairness of service levels

## 🏗️ Project Structure

```
pierreNeuille/
├── main.py                    # CLI entry point
├── requirements.txt           # Dependencies
├── README.md                  # Documentation
├── notebooks/
│   └── analysis.ipynb         # Jupyter analysis notebook
├── utils/
│   ├── __init__.py
│   ├── data_loader.py         # Excel data loading, VRPInstance
│   ├── route_generator.py     # Feasible route enumeration
│   ├── metrics.py             # Z1, Z2, Z3 objective calculations
│   └── visualization.py       # Route maps, Pareto fronts
├── models/
│   ├── __init__.py
│   └── milp_solver.py         # Set-partitioning MILP (Pyomo)
├── heuristics/
│   ├── __init__.py
│   ├── local_search.py        # 2-opt, Or-opt, swap, relocate
│   ├── grasp.py               # GRASP metaheuristic
│   └── equity_heuristic.py    # Two-phase equity heuristic
├── report/
│   ├── __init__.py
│   └── generate_report.py     # Markdown/PDF report generation
└── data/
    ├── __init__.py
    └── generate_sample_data.py # Sample case_data.xlsx generator
```

## 🚀 Quick Start

### Installation

```bash
# Install Python dependencies
pip install -r requirements.txt

# Install MILP solver (required for small-scale scenario)
# Ubuntu/Debian:
sudo apt-get install glpk-utils

# macOS:
brew install glpk

# Windows: Download from https://sourceforge.net/projects/winglpk/
```

## 📖 Usage

### Command Line Interface

```bash
# Generate sample test data
python main.py --generate-data

# Run small-scale scenario (MILP - optimal solution)
python main.py --scenario small --solver glpk

# Run large-scale scenario (heuristics)
python main.py --scenario large

# Run complete analysis for both scenarios
python main.py --all

# Specify custom data file
python main.py --data path/to/case_data.xlsx --all

# Quiet mode (less output)
python main.py --scenario small --quiet
```

### Available Options

| Option | Short | Description |
|--------|-------|-------------|
| `--scenario` | `-s` | Scenario to solve: `small` or `large` |
| `--solver` | | MILP solver: `glpk`, `cbc`, `gurobi`, `cplex` |
| `--data` | `-d` | Path to case_data.xlsx |
| `--all` | `-a` | Run complete analysis |
| `--verbose` | `-v` | Detailed output (default) |
| `--quiet` | `-q` | Suppress detailed output |
| `--generate-data` | | Generate sample data file |

### Jupyter Notebook

```bash
# Run interactive analysis notebook
jupyter notebook notebooks/analysis.ipynb
```

### Python API

```python
from utils import DataLoader, create_sample_instance
from models import VRPMILPSolver, solve_small_scenario
from heuristics import GRASPSolver, solve_equity_heuristic

# Load data
instance = create_sample_instance()

# Solve with MILP (small scenario)
solutions = solve_small_scenario(instance, solver='glpk')

# Solve with GRASP (large scenario)
grasp = GRASPSolver(instance, max_iterations=50)
grasp_solutions = grasp.solve_all()

# Solve for equity
equity_solution = solve_equity_heuristic(instance, beta_values=[0.25, 0.5, 0.75])
```

## 📊 Scenarios

### Small-Scale Scenario
- Single depot
- Limited nodes (5-8 demand points)
- Solved optimally using MILP

### Large-Scale Scenario  
- Multiple depots
- All nodes (20+ demand points)
- Solved using heuristics (GRASP, two-phase equity)

## 📈 Outputs

- Optimal/near-optimal solutions for each objective
- Pareto front visualizations
- Route maps
- Comparative analysis tables
- Final recommendations

## 📚 References

- Huang, M., Smilowitz, K., & Balcik, B. (2012). Models for relief routing: Equity, efficiency and efficacy. *Transportation Research Part E*, 48(1), 2-18.

## 📝 License

MIT License
