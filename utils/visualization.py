"""
Visualization Module for Disaster Relief VRP

Provides plotting functions for:
- Route maps (matplotlib and folium)
- Pareto fronts
- Comparison charts
- Service level distributions
- Arrival time heatmaps
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from typing import List, Dict, Tuple, Optional
import warnings

try:
    from .data_loader import VRPInstance
    from .route_generator import Route
    from .metrics import SolutionMetrics, MetricsCalculator
except ImportError:
    from data_loader import VRPInstance
    from route_generator import Route
    from metrics import SolutionMetrics, MetricsCalculator

# Color palette for routes
ROUTE_COLORS = [
    '#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00',
    '#ffff33', '#a65628', '#f781bf', '#999999', '#66c2a5',
    '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f'
]


class VRPVisualizer:
    """
    Visualization tools for VRP solutions.
    """
    
    def __init__(self, instance: VRPInstance, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer.
        
        Args:
            instance: VRP problem instance
            figsize: Default figure size
        """
        self.instance = instance
        self.figsize = figsize
        self.colors = ROUTE_COLORS
        
    def _get_coordinates(self) -> Dict[str, Tuple[float, float]]:
        """Get node coordinates, generating if needed"""
        if self.instance.coordinates:
            return self.instance.coordinates
        
        # Generate layout based on distance matrix
        # Use simple MDS-like approach
        n = self.instance.n_nodes
        coords = {}
        
        # Place depot(s) at center
        depot_x, depot_y = 0.5, 0.5
        for depot in self.instance.depots:
            coords[depot] = (depot_x, depot_y)
            depot_x += 0.1
        
        # Place other nodes in a circle
        demand_nodes = self.instance.demand_nodes
        for i, node in enumerate(demand_nodes):
            angle = 2 * np.pi * i / len(demand_nodes)
            x = 0.5 + 0.4 * np.cos(angle)
            y = 0.5 + 0.4 * np.sin(angle)
            coords[node] = (x, y)
        
        return coords
    
    def plot_instance(self, ax=None, show_demands: bool = True,
                      title: str = None) -> plt.Figure:
        """
        Plot the VRP instance (nodes and demands).
        
        Args:
            ax: Matplotlib axes (creates new figure if None)
            show_demands: Whether to show demand labels
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        coords = self._get_coordinates()
        
        # Plot demand nodes
        for node in self.instance.demand_nodes:
            x, y = coords[node]
            demand = self.instance.get_demand(node)
            size = 100 + demand * 10  # Size proportional to demand
            ax.scatter(x, y, s=size, c='steelblue', alpha=0.7, edgecolors='black')
            
            label = node
            if show_demands:
                label = f"{node}\n({demand:.0f})"
            ax.annotate(label, (x, y), textcoords="offset points",
                       xytext=(0, 10), ha='center', fontsize=9)
        
        # Plot depots
        for depot in self.instance.depots:
            x, y = coords[depot]
            ax.scatter(x, y, s=300, c='red', marker='s', edgecolors='black',
                      linewidths=2, zorder=5)
            ax.annotate(depot, (x, y), textcoords="offset points",
                       xytext=(0, 15), ha='center', fontsize=10, fontweight='bold')
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(title or f'VRP Instance: {self.instance.name}')
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def plot_routes(self, routes: List[Route], ax=None,
                    show_labels: bool = True,
                    show_demands: bool = False,
                    title: str = None,
                    highlight_routes: List[int] = None) -> plt.Figure:
        """
        Plot routes on the instance map.
        
        Args:
            routes: List of routes to plot
            ax: Matplotlib axes
            show_labels: Show node labels
            show_demands: Show demand values
            title: Plot title
            highlight_routes: List of route IDs to highlight
            
        Returns:
            Matplotlib figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        coords = self._get_coordinates()
        
        # Plot routes first (behind nodes)
        route_handles = []
        for i, route in enumerate(routes):
            color = self.colors[i % len(self.colors)]
            alpha = 0.9 if highlight_routes is None or route.id in highlight_routes else 0.3
            linewidth = 2.5 if highlight_routes is None or route.id in highlight_routes else 1.0
            
            # Get route sequence
            sequence = route.get_sequence()
            xs = [coords[n][0] for n in sequence]
            ys = [coords[n][1] for n in sequence]
            
            line, = ax.plot(xs, ys, color=color, linewidth=linewidth, alpha=alpha,
                           marker='', linestyle='-')
            
            # Add arrows to show direction
            for j in range(len(sequence) - 1):
                mid_x = (xs[j] + xs[j+1]) / 2
                mid_y = (ys[j] + ys[j+1]) / 2
                dx = xs[j+1] - xs[j]
                dy = ys[j+1] - ys[j]
                ax.annotate('', xy=(mid_x + dx*0.1, mid_y + dy*0.1),
                           xytext=(mid_x - dx*0.1, mid_y - dy*0.1),
                           arrowprops=dict(arrowstyle='->', color=color, lw=1.5),
                           alpha=alpha)
            
            route_handles.append((line, f"Route {route.id}: cost={route.cost:.1f}"))
        
        # Plot demand nodes
        for node in self.instance.demand_nodes:
            x, y = coords[node]
            demand = self.instance.get_demand(node)
            ax.scatter(x, y, s=150, c='lightblue', edgecolors='black',
                      linewidths=1.5, zorder=3)
            
            if show_labels:
                label = node
                if show_demands:
                    label = f"{node}\n({demand:.0f})"
                ax.annotate(label, (x, y), textcoords="offset points",
                           xytext=(0, 12), ha='center', fontsize=8)
        
        # Plot depots
        for depot in self.instance.depots:
            x, y = coords[depot]
            ax.scatter(x, y, s=400, c='red', marker='s', edgecolors='black',
                      linewidths=2, zorder=5)
            ax.annotate(depot, (x, y), textcoords="offset points",
                       xytext=(0, 18), ha='center', fontsize=11, fontweight='bold')
        
        # Legend
        if len(routes) <= 10:
            legend_lines = [h[0] for h in route_handles]
            legend_labels = [h[1] for h in route_handles]
            ax.legend(legend_lines, legend_labels, loc='best', fontsize=8)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(title or f'VRP Solution: {len(routes)} routes')
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def plot_comparison(self, solutions: Dict[str, List[Route]],
                        figsize: Tuple[int, int] = None) -> plt.Figure:
        """
        Plot side-by-side comparison of multiple solutions.
        
        Args:
            solutions: Dict mapping solution name -> routes
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        n_solutions = len(solutions)
        if n_solutions == 0:
            return None
        
        cols = min(n_solutions, 3)
        rows = (n_solutions + cols - 1) // cols
        
        if figsize is None:
            figsize = (6 * cols, 5 * rows)
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        if n_solutions == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for i, (name, routes) in enumerate(solutions.items()):
            self.plot_routes(routes, ax=axes[i], title=name, show_labels=True)
        
        # Hide unused axes
        for j in range(n_solutions, len(axes)):
            axes[j].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    def plot_metrics_comparison(self, metrics: Dict[str, SolutionMetrics],
                                figsize: Tuple[int, int] = (14, 5)) -> plt.Figure:
        """
        Plot bar charts comparing solution metrics.
        
        Args:
            metrics: Dict mapping solution name -> metrics
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        names = list(metrics.keys())
        z1_values = [m.z1_efficiency for m in metrics.values()]
        z2_values = [m.z2_efficacy for m in metrics.values()]
        z3_values = [m.z3_equity for m in metrics.values()]
        
        # Z1: Efficiency (lower is better)
        colors1 = ['green' if v == min(z1_values) else 'steelblue' for v in z1_values]
        axes[0].bar(names, z1_values, color=colors1, edgecolor='black')
        axes[0].set_title('Z1: Efficiency\n(Total Travel Time)', fontsize=11)
        axes[0].set_ylabel('Hours')
        axes[0].tick_params(axis='x', rotation=45)
        for i, v in enumerate(z1_values):
            axes[0].text(i, v + 0.1, f'{v:.1f}', ha='center', fontsize=9)
        
        # Z2: Efficacy (lower is better)
        colors2 = ['green' if v == min(z2_values) else 'steelblue' for v in z2_values]
        axes[1].bar(names, z2_values, color=colors2, edgecolor='black')
        axes[1].set_title('Z2: Efficacy\n(Demand-Weighted Arrival)', fontsize=11)
        axes[1].set_ylabel('Pallet-Hours')
        axes[1].tick_params(axis='x', rotation=45)
        for i, v in enumerate(z2_values):
            axes[1].text(i, v + 0.5, f'{v:.1f}', ha='center', fontsize=9)
        
        # Z3: Equity (higher is better for the original; lower service level = better)
        colors3 = ['green' if v == min(z3_values) else 'steelblue' for v in z3_values]
        axes[2].bar(names, z3_values, color=colors3, edgecolor='black')
        axes[2].set_title('Z3: Equity\n(Min Service Level)', fontsize=11)
        axes[2].set_ylabel('Service Level')
        axes[2].tick_params(axis='x', rotation=45)
        for i, v in enumerate(z3_values):
            axes[2].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def plot_pareto_front(self, metrics: Dict[str, SolutionMetrics],
                          objectives: Tuple[str, str] = ('z1', 'z2'),
                          figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
        """
        Plot 2D Pareto front.
        
        Args:
            metrics: Dict mapping solution name -> metrics
            objectives: Tuple of objective names ('z1', 'z2', 'z3')
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        obj_map = {
            'z1': ('z1_efficiency', 'Z1: Efficiency (Travel Time)'),
            'z2': ('z2_efficacy', 'Z2: Efficacy (Weighted Arrival)'),
            'z3': ('z3_equity', 'Z3: Equity (Min Service Level)')
        }
        
        x_attr, x_label = obj_map[objectives[0]]
        y_attr, y_label = obj_map[objectives[1]]
        
        names = list(metrics.keys())
        x_values = [getattr(m, x_attr) for m in metrics.values()]
        y_values = [getattr(m, y_attr) for m in metrics.values()]
        
        # Plot points
        scatter = ax.scatter(x_values, y_values, s=200, c='steelblue',
                            edgecolors='black', linewidths=2, zorder=3)
        
        # Add labels
        for i, name in enumerate(names):
            ax.annotate(name, (x_values[i], y_values[i]),
                       textcoords="offset points", xytext=(10, 10),
                       fontsize=10, fontweight='bold')
        
        # Draw Pareto front line if more than 2 points
        if len(x_values) > 1:
            # Sort by x and connect non-dominated points
            sorted_idx = np.argsort(x_values)
            pareto_x = [x_values[sorted_idx[0]]]
            pareto_y = [y_values[sorted_idx[0]]]
            
            for i in sorted_idx[1:]:
                if y_values[i] <= max(pareto_y):  # Non-dominated in y
                    pareto_x.append(x_values[i])
                    pareto_y.append(y_values[i])
            
            ax.plot(pareto_x, pareto_y, 'r--', linewidth=1.5, alpha=0.7,
                   label='Pareto Front')
        
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_title('Pareto Front Analysis', fontsize=13)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
        
        return fig
    
    def plot_3d_pareto(self, metrics: Dict[str, SolutionMetrics],
                       figsize: Tuple[int, int] = (12, 9)) -> plt.Figure:
        """
        Plot 3D Pareto front with all three objectives.
        
        Args:
            metrics: Dict mapping solution name -> metrics
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        names = list(metrics.keys())
        z1 = [m.z1_efficiency for m in metrics.values()]
        z2 = [m.z2_efficacy for m in metrics.values()]
        z3 = [m.z3_equity for m in metrics.values()]
        
        # Color by solution type
        colors = [self.colors[i % len(self.colors)] for i in range(len(names))]
        
        ax.scatter(z1, z2, z3, s=200, c=colors, edgecolors='black',
                  linewidths=1.5, depthshade=True)
        
        # Add labels
        for i, name in enumerate(names):
            ax.text(z1[i], z2[i], z3[i], f'  {name}', fontsize=9)
        
        ax.set_xlabel('Z1: Efficiency')
        ax.set_ylabel('Z2: Efficacy')
        ax.set_zlabel('Z3: Equity')
        ax.set_title('3D Pareto Front', fontsize=13)
        
        return fig
    
    def plot_service_levels(self, metrics: Dict[str, SolutionMetrics],
                            figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
        """
        Plot service level distribution for each solution.
        
        Args:
            metrics: Dict mapping solution name -> metrics
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        names = list(metrics.keys())
        n_solutions = len(names)
        nodes = list(list(metrics.values())[0].service_levels.keys())
        n_nodes = len(nodes)
        
        bar_width = 0.8 / n_solutions
        x = np.arange(n_nodes)
        
        for i, (name, m) in enumerate(metrics.items()):
            levels = [m.service_levels.get(node, 0) for node in nodes]
            offset = (i - n_solutions/2 + 0.5) * bar_width
            ax.bar(x + offset, levels, bar_width, label=name,
                  color=self.colors[i % len(self.colors)], edgecolor='black')
        
        ax.set_xlabel('Node')
        ax.set_ylabel('Service Level (Weighted Arrival / Demand)')
        ax.set_title('Service Level Comparison by Node')
        ax.set_xticks(x)
        ax.set_xticklabels(nodes, rotation=45)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        return fig
    
    def plot_arrival_heatmap(self, routes: List[Route],
                             figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
        """
        Plot heatmap of arrival times.
        
        Args:
            routes: List of routes
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        nodes = self.instance.demand_nodes
        n_routes = len(routes)
        n_nodes = len(nodes)
        
        # Build arrival time matrix
        arrival_matrix = np.zeros((n_nodes, n_routes))
        for r, route in enumerate(routes):
            for i, node in enumerate(nodes):
                if node in route.arrival_times:
                    arrival_matrix[i, r] = route.arrival_times[node]
                else:
                    arrival_matrix[i, r] = np.nan
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Mask NaN values
        masked_matrix = np.ma.masked_invalid(arrival_matrix)
        
        im = ax.imshow(masked_matrix, aspect='auto', cmap='YlOrRd')
        
        ax.set_xticks(range(n_routes))
        ax.set_xticklabels([f'R{r.id}' for r in routes])
        ax.set_yticks(range(n_nodes))
        ax.set_yticklabels(nodes)
        
        ax.set_xlabel('Route')
        ax.set_ylabel('Node')
        ax.set_title('Arrival Times Heatmap')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Arrival Time (hours)')
        
        plt.tight_layout()
        return fig
    
    def create_folium_map(self, routes: List[Route] = None,
                          center: Tuple[float, float] = None) -> 'folium.Map':
        """
        Create interactive Folium map with routes.
        
        Args:
            routes: List of routes to display
            center: Map center coordinates
            
        Returns:
            Folium Map object
        """
        try:
            import folium
        except ImportError:
            warnings.warn("Folium not installed. Install with: pip install folium")
            return None
        
        coords = self._get_coordinates()
        
        # Calculate center
        if center is None:
            all_lats = [c[0] for c in coords.values()]
            all_lons = [c[1] for c in coords.values()]
            center = (np.mean(all_lats), np.mean(all_lons))
        
        # Create map
        m = folium.Map(location=center, zoom_start=10)
        
        # Add depot markers
        for depot in self.instance.depots:
            lat, lon = coords[depot]
            folium.Marker(
                location=[lat, lon],
                popup=f"Depot: {depot}",
                icon=folium.Icon(color='red', icon='warehouse', prefix='fa')
            ).add_to(m)
        
        # Add demand node markers
        for node in self.instance.demand_nodes:
            lat, lon = coords[node]
            demand = self.instance.get_demand(node)
            folium.CircleMarker(
                location=[lat, lon],
                radius=5 + demand/5,
                popup=f"{node}: {demand:.0f} pallets",
                color='blue',
                fill=True,
                fillColor='lightblue',
                fillOpacity=0.7
            ).add_to(m)
        
        # Add routes
        if routes:
            for i, route in enumerate(routes):
                color = self.colors[i % len(self.colors)]
                sequence = route.get_sequence()
                route_coords = [[coords[n][0], coords[n][1]] for n in sequence]
                
                folium.PolyLine(
                    locations=route_coords,
                    color=color,
                    weight=3,
                    opacity=0.8,
                    popup=f"Route {route.id}: {route.cost:.1f}h"
                ).add_to(m)
        
        return m
    
    def save_all_plots(self, routes: List[Route], metrics: SolutionMetrics,
                       output_dir: str, prefix: str = 'vrp') -> List[str]:
        """
        Generate and save all plots to files.
        
        Args:
            routes: Solution routes
            metrics: Solution metrics
            output_dir: Output directory
            prefix: Filename prefix
            
        Returns:
            List of saved filenames
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        saved_files = []
        
        # Route map
        fig = self.plot_routes(routes, title='VRP Solution')
        path = os.path.join(output_dir, f'{prefix}_routes.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved_files.append(path)
        
        # Arrival heatmap
        fig = self.plot_arrival_heatmap(routes)
        path = os.path.join(output_dir, f'{prefix}_arrivals.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved_files.append(path)
        
        return saved_files


def plot_convergence(history: List[float], 
                     title: str = 'Convergence',
                     ylabel: str = 'Objective Value',
                     figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Plot algorithm convergence history.
    
    Args:
        history: List of objective values over iterations
        title: Plot title
        ylabel: Y-axis label
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(history, 'b-', linewidth=2)
    ax.fill_between(range(len(history)), history, alpha=0.3)
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    # Mark best value
    best_idx = np.argmin(history)
    best_val = history[best_idx]
    ax.axhline(y=best_val, color='g', linestyle='--', alpha=0.7,
              label=f'Best: {best_val:.2f}')
    ax.scatter([best_idx], [best_val], s=100, c='green', zorder=5)
    ax.legend()
    
    return fig


if __name__ == '__main__':
    # Test visualization
    from .data_loader import create_sample_instance
    from .route_generator import RouteGenerator
    from .metrics import MetricsCalculator
    
    print("Testing visualization...")
    
    # Create sample instance and routes
    instance = create_sample_instance()
    generator = RouteGenerator(instance)
    routes = generator.generate_routes_greedy(seed=42)
    
    # Calculate metrics
    calculator = MetricsCalculator(instance)
    metrics = calculator.calculate_all_metrics(routes)
    
    # Create visualizer
    viz = VRPVisualizer(instance)
    
    # Plot instance
    fig = viz.plot_instance(show_demands=True)
    plt.title("VRP Instance")
    plt.show()
    
    # Plot routes
    fig = viz.plot_routes(routes, show_labels=True)
    plt.show()
    
    print("Visualization tests complete!")
