"""
Report Generation Module for Disaster Relief VRP

Generates markdown and PDF reports with:
- Solution summaries
- Comparison tables
- Embedded visualizations
- Recommendations
"""

import os
from datetime import datetime
from typing import List, Dict, Optional, Any
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import VRPInstance
from utils.route_generator import Route
from utils.metrics import SolutionMetrics


class ReportGenerator:
    """
    Generates comprehensive reports for VRP solutions.
    """
    
    def __init__(self, output_dir: str = 'report/output'):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.figures_dir = self.output_dir / 'figures'
        self.figures_dir.mkdir(exist_ok=True)
    
    def generate_markdown_report(self,
                                  instance: VRPInstance,
                                  solutions: Dict[str, Any],
                                  metrics: Dict[str, SolutionMetrics],
                                  scenario: str = 'small',
                                  recommendation: str = None) -> str:
        """
        Generate comprehensive markdown report.
        
        Args:
            instance: VRP problem instance
            solutions: Dict of solutions (MILP or heuristic)
            metrics: Dict of metrics per solution
            scenario: 'small' or 'large'
            recommendation: Recommended solution name
            
        Returns:
            Path to generated markdown file
        """
        report = []
        
        # Header
        report.append(f"# Disaster Relief VRP Analysis Report")
        report.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\n**Scenario:** {scenario.capitalize()}-Scale")
        report.append(f"\n**Instance:** {instance.name}")
        report.append("\n---\n")
        
        # Problem Overview
        report.append("## 1. Problem Overview\n")
        report.append(f"- **Total nodes:** {instance.n_nodes}")
        report.append(f"- **Depots:** {instance.n_depots} ({', '.join(instance.depots)})")
        report.append(f"- **Demand nodes:** {instance.n_demand_nodes}")
        report.append(f"- **Total demand:** {instance.total_demand:.0f} pallets")
        report.append(f"- **Truck capacity:** {instance.truck_capacity:.0f} pallets")
        report.append(f"- **Minimum trucks needed:** {instance.min_trucks_needed()}")
        report.append(f"- **Unloading time:** {instance.unloading_time:.1f} hours")
        report.append("\n")
        
        # Demand distribution
        report.append("### Demand Distribution\n")
        report.append("| Node | Demand (pallets) |")
        report.append("|------|------------------|")
        for node in sorted(instance.demand_nodes):
            demand = instance.get_demand(node)
            report.append(f"| {node} | {demand:.0f} |")
        report.append("\n")
        
        # Objectives
        report.append("## 2. Optimization Objectives\n")
        report.append("Three competing objectives are considered:\n")
        report.append("1. **Z1 (Efficiency):** Minimize total travel time")
        report.append("2. **Z2 (Efficacy):** Minimize demand-weighted arrival times")
        report.append("3. **Z3 (Equity):** Maximize fairness (minimize max service level)")
        report.append("\n")
        
        # Solution Method
        report.append("## 3. Solution Method\n")
        if scenario == 'small':
            report.append("**MILP (Mixed-Integer Linear Programming)**\n")
            report.append("- Full route enumeration")
            report.append("- Set-partitioning formulation")
            report.append("- Exact optimal solutions")
        else:
            report.append("**Heuristic Methods**\n")
            report.append("- GRASP (Greedy Randomized Adaptive Search)")
            report.append("- Two-phase equity heuristic")
            report.append("- Local search improvement (2-opt, swap, relocate)")
        report.append("\n")
        
        # Results Comparison
        report.append("## 4. Results Comparison\n")
        report.append("### Objective Values\n")
        report.append("| Solution | Z1 (Travel Time) | Z2 (Weighted Arrival) | Z3 (Min Service) | Routes |")
        report.append("|----------|------------------|----------------------|------------------|--------|")
        
        for name, m in metrics.items():
            z1 = f"{m.z1_efficiency:.2f}"
            z2 = f"{m.z2_efficacy:.2f}"
            z3 = f"{m.z3_equity:.4f}"
            routes = f"{m.num_routes}"
            report.append(f"| {name} | {z1} | {z2} | {z3} | {routes} |")
        report.append("\n")
        
        # Best values
        best_z1 = min(m.z1_efficiency for m in metrics.values())
        best_z2 = min(m.z2_efficacy for m in metrics.values())
        best_z3 = min(m.z3_equity for m in metrics.values())
        
        report.append("**Best Values:**\n")
        for name, m in metrics.items():
            badges = []
            if m.z1_efficiency == best_z1:
                badges.append("🏆 Best Efficiency")
            if m.z2_efficacy == best_z2:
                badges.append("🏆 Best Efficacy")
            if m.z3_equity == best_z3:
                badges.append("🏆 Best Equity")
            if badges:
                report.append(f"- **{name}:** {', '.join(badges)}")
        report.append("\n")
        
        # Detailed Solution Analysis
        report.append("## 5. Detailed Solution Analysis\n")
        
        for name, sol in solutions.items():
            report.append(f"### {name}\n")
            
            m = metrics.get(name)
            if m:
                report.append(f"- **Total travel time:** {m.z1_efficiency:.2f} hours")
                report.append(f"- **Demand-weighted arrival:** {m.z2_efficacy:.2f} pallet-hours")
                report.append(f"- **Max service level:** {m.z3_equity:.4f}")
                report.append(f"- **Number of routes:** {m.num_routes}")
                report.append(f"- **Average utilization:** {m.utilization:.1%}")
                report.append(f"- **Average arrival time:** {m.avg_arrival_time:.2f} hours")
                report.append(f"- **Maximum arrival time:** {m.max_arrival_time:.2f} hours")
            
            # Route details
            routes = self._get_routes_from_solution(sol)
            if routes:
                report.append("\n**Routes:**\n")
                report.append("| Route | Depot | Visits | Load | Cost |")
                report.append("|-------|-------|--------|------|------|")
                for r in routes:
                    visits = ' → '.join(r.visits[:5])
                    if len(r.visits) > 5:
                        visits += ' → ...'
                    report.append(f"| R{r.id} | {r.depot} | {visits} | {r.load:.0f} | {r.cost:.2f} |")
            
            report.append("\n")
        
        # Service Level Analysis
        report.append("## 6. Service Level Analysis\n")
        report.append("Service level = (arrival time × delivery) / demand\n")
        report.append("Lower values indicate better service.\n\n")
        
        report.append("| Node |")
        for name in metrics.keys():
            report.append(f" {name} |")
        report.append("\n|------|")
        for _ in metrics.keys():
            report.append("--------|")
        report.append("\n")
        
        nodes = list(list(metrics.values())[0].service_levels.keys())
        for node in sorted(nodes):
            row = f"| {node} |"
            for m in metrics.values():
                level = m.service_levels.get(node, 0)
                row += f" {level:.4f} |"
            report.append(row)
        report.append("\n")
        
        # Trade-off Analysis
        report.append("## 7. Trade-off Analysis\n")
        report.append("### Key Observations\n\n")
        
        if len(metrics) >= 2:
            names = list(metrics.keys())
            m1, m2 = metrics[names[0]], metrics[names[1]]
            
            z1_diff = abs(m1.z1_efficiency - m2.z1_efficiency)
            z2_diff = abs(m1.z2_efficacy - m2.z2_efficacy)
            z3_diff = abs(m1.z3_equity - m2.z3_equity)
            
            report.append(f"1. **Efficiency vs Efficacy:** ")
            report.append(f"   The trade-off between minimizing total travel time (Z1) and ")
            report.append(f"   minimizing weighted arrival times (Z2) shows that optimizing ")
            report.append(f"   for Z1 may result in delayed service to high-demand nodes.\n")
            
            report.append(f"2. **Equity Considerations:** ")
            report.append(f"   Equity-focused solutions (Z3) may sacrifice overall efficiency ")
            report.append(f"   to ensure no single node receives disproportionately poor service.\n")
            
            report.append(f"3. **Route Structure:** ")
            report.append(f"   Efficiency-focused routes tend to be more 'hook-shaped' (visiting ")
            report.append(f"   clustered nodes), while equity-focused routes may be more 'ray-shaped' ")
            report.append(f"   (serving distant nodes early).\n")
        
        # Recommendation
        report.append("## 8. Recommendation\n")
        
        if recommendation:
            report.append(f"**Recommended Solution: {recommendation}**\n")
            rec_metrics = metrics.get(recommendation)
            if rec_metrics:
                report.append(f"\nThis solution is recommended because:\n")
                report.append(f"- Achieves Z1 = {rec_metrics.z1_efficiency:.2f} hours total travel time")
                report.append(f"- Achieves Z2 = {rec_metrics.z2_efficacy:.2f} pallet-hours weighted arrival")
                report.append(f"- Achieves Z3 = {rec_metrics.z3_equity:.4f} max service level")
                report.append(f"- Uses {rec_metrics.num_routes} vehicles with {rec_metrics.utilization:.1%} average utilization")
        else:
            report.append("Based on the analysis, we recommend considering the following:\n")
            report.append("- If **speed** is critical: Choose the Z1-optimized solution")
            report.append("- If **urgency** matters: Choose the Z2-optimized solution")
            report.append("- If **fairness** is paramount: Choose the Z3-optimized solution")
            report.append("- For **balanced** performance: Consider a weighted combination")
        
        report.append("\n")
        
        # Appendix
        report.append("## Appendix\n")
        report.append("### A. Distance Matrix\n")
        report.append("```")
        report.append("See data/case_data.xlsx for full distance matrix")
        report.append("```\n")
        
        report.append("### B. Solution Files\n")
        report.append("- Visualization plots: `report/output/figures/`")
        report.append("- Raw data: `data/`")
        report.append("- Analysis notebook: `notebooks/analysis.ipynb`")
        report.append("\n---\n")
        report.append("*Report generated by Disaster Relief VRP Optimizer*")
        
        # Write to file
        report_text = '\n'.join(report)
        output_path = self.output_dir / f'vrp_report_{scenario}.md'
        
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        print(f"Report saved to: {output_path}")
        return str(output_path)
    
    def _get_routes_from_solution(self, solution: Any) -> List[Route]:
        """Extract routes from various solution types"""
        if hasattr(solution, 'routes'):
            return solution.routes
        elif hasattr(solution, 'selected_routes'):
            return solution.selected_routes
        elif isinstance(solution, list):
            return solution
        return []
    
    def generate_summary_table(self, metrics: Dict[str, SolutionMetrics]) -> str:
        """
        Generate a summary comparison table in markdown.
        
        Args:
            metrics: Dict of metrics per solution
            
        Returns:
            Markdown table string
        """
        lines = []
        lines.append("| Metric | " + " | ".join(metrics.keys()) + " |")
        lines.append("|--------|" + "|".join(["--------"] * len(metrics)) + "|")
        
        # Z1
        row = "| Z1 (Travel Time) |"
        for m in metrics.values():
            row += f" {m.z1_efficiency:.2f} |"
        lines.append(row)
        
        # Z2
        row = "| Z2 (Weighted Arrival) |"
        for m in metrics.values():
            row += f" {m.z2_efficacy:.2f} |"
        lines.append(row)
        
        # Z3
        row = "| Z3 (Equity) |"
        for m in metrics.values():
            row += f" {m.z3_equity:.4f} |"
        lines.append(row)
        
        # Routes
        row = "| Num Routes |"
        for m in metrics.values():
            row += f" {m.num_routes} |"
        lines.append(row)
        
        # Utilization
        row = "| Utilization |"
        for m in metrics.values():
            row += f" {m.utilization:.1%} |"
        lines.append(row)
        
        return '\n'.join(lines)
    
    def generate_html_report(self,
                             instance: VRPInstance,
                             solutions: Dict[str, Any],
                             metrics: Dict[str, SolutionMetrics],
                             scenario: str = 'small') -> str:
        """
        Generate HTML report with embedded visualizations.
        
        Args:
            instance: VRP instance
            solutions: Solutions dict
            metrics: Metrics dict
            scenario: Scenario type
            
        Returns:
            Path to HTML file
        """
        # Generate markdown first
        md_path = self.generate_markdown_report(instance, solutions, metrics, scenario)
        
        # Convert to HTML using markdown library
        try:
            import markdown
            
            with open(md_path, 'r') as f:
                md_content = f.read()
            
            html_content = markdown.markdown(
                md_content,
                extensions=['tables', 'fenced_code']
            )
            
            # Wrap in HTML template
            html_template = f"""
<!DOCTYPE html>
<html>
<head>
    <title>VRP Analysis Report - {scenario.capitalize()}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; }}
        h2 {{ color: #2980b9; margin-top: 30px; }}
        h3 {{ color: #27ae60; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        code {{ background-color: #f4f4f4; padding: 2px 6px; border-radius: 3px; }}
        pre {{ background-color: #f4f4f4; padding: 15px; border-radius: 5px; overflow-x: auto; }}
    </style>
</head>
<body>
{html_content}
</body>
</html>
"""
            
            html_path = self.output_dir / f'vrp_report_{scenario}.html'
            with open(html_path, 'w') as f:
                f.write(html_template)
            
            print(f"HTML report saved to: {html_path}")
            return str(html_path)
            
        except ImportError:
            print("Warning: markdown library not installed. HTML report not generated.")
            return md_path


def generate_comparison_report(small_solutions: Dict[str, Any],
                               small_metrics: Dict[str, SolutionMetrics],
                               large_solutions: Dict[str, Any],
                               large_metrics: Dict[str, SolutionMetrics],
                               small_instance: VRPInstance,
                               large_instance: VRPInstance,
                               output_dir: str = 'report/output') -> str:
    """
    Generate combined report comparing small and large scenarios.
    
    Args:
        small_solutions, small_metrics: Small scenario results
        large_solutions, large_metrics: Large scenario results
        small_instance, large_instance: Problem instances
        output_dir: Output directory
        
    Returns:
        Path to report file
    """
    generator = ReportGenerator(output_dir)
    
    # Generate individual reports
    small_path = generator.generate_markdown_report(
        small_instance, small_solutions, small_metrics, 'small'
    )
    
    large_path = generator.generate_markdown_report(
        large_instance, large_solutions, large_metrics, 'large'
    )
    
    # Generate combined summary
    summary = []
    summary.append("# Disaster Relief VRP - Combined Analysis\n")
    summary.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    summary.append("---\n")
    
    summary.append("## Executive Summary\n")
    summary.append("This report presents optimal and near-optimal solutions for disaster ")
    summary.append("relief vehicle routing under three competing objectives.\n\n")
    
    summary.append("## Small-Scale Scenario (MILP)\n")
    summary.append(generator.generate_summary_table(small_metrics))
    summary.append("\n")
    
    summary.append("## Large-Scale Scenario (Heuristics)\n")
    summary.append(generator.generate_summary_table(large_metrics))
    summary.append("\n")
    
    summary.append("## Key Findings\n")
    summary.append("1. Efficiency (Z1) and efficacy (Z2) objectives often conflict\n")
    summary.append("2. Equity (Z3) typically requires trade-offs in both Z1 and Z2\n")
    summary.append("3. Heuristic solutions achieve near-optimal results in large instances\n")
    summary.append("\n")
    
    summary.append("## Detailed Reports\n")
    summary.append(f"- [Small Scenario Report](vrp_report_small.md)\n")
    summary.append(f"- [Large Scenario Report](vrp_report_large.md)\n")
    
    summary_text = '\n'.join(summary)
    summary_path = Path(output_dir) / 'vrp_summary.md'
    
    with open(summary_path, 'w') as f:
        f.write(summary_text)
    
    print(f"Summary saved to: {summary_path}")
    return str(summary_path)


if __name__ == '__main__':
    from utils.data_loader import create_sample_instance
    from utils.route_generator import RouteGenerator
    from utils.metrics import MetricsCalculator
    
    print("Testing report generation...")
    
    # Create sample data
    instance = create_sample_instance()
    generator = RouteGenerator(instance)
    routes = generator.generate_routes_greedy()
    
    calculator = MetricsCalculator(instance)
    metrics = calculator.calculate_all_metrics(routes)
    
    # Generate report
    report_gen = ReportGenerator()
    
    solutions = {'greedy': routes}
    all_metrics = {'greedy': metrics}
    
    path = report_gen.generate_markdown_report(
        instance, solutions, all_metrics, 'test'
    )
    
    print(f"\nReport generated: {path}")
