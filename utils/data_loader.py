"""
Data Loading Module for Disaster Relief VRP

Handles loading and preprocessing of Excel case data including:
- Distance matrices
- Demand data
- Depot definitions
- Truck capacities and availability
- Scenario-specific subsets
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
from pathlib import Path


@dataclass
class VRPInstance:
    """
    Container for a VRP problem instance.
    
    Attributes:
        name: Instance identifier
        nodes: List of all node IDs (depots + demand points)
        depots: List of depot node IDs
        demand_nodes: List of demand node IDs
        demands: Dict mapping node_id -> demand (pallets)
        distances: 2D numpy array of travel times/distances
        node_to_idx: Dict mapping node_id -> matrix index
        idx_to_node: Dict mapping matrix index -> node_id
        truck_capacity: Capacity per truck (pallets)
        num_trucks: Available trucks per depot
        unloading_time: Time to unload at each node (hours)
        coordinates: Optional dict of node_id -> (lat, lon) for visualization
    """
    name: str
    nodes: List[str]
    depots: List[str]
    demand_nodes: List[str]
    demands: Dict[str, float]
    distances: np.ndarray
    node_to_idx: Dict[str, int]
    idx_to_node: Dict[int, str]
    truck_capacity: float = 40.0
    num_trucks: Dict[str, int] = field(default_factory=dict)
    unloading_time: float = 1.0
    coordinates: Optional[Dict[str, Tuple[float, float]]] = None
    
    @property
    def n_nodes(self) -> int:
        """Total number of nodes"""
        return len(self.nodes)
    
    @property
    def n_depots(self) -> int:
        """Number of depots"""
        return len(self.depots)
    
    @property
    def n_demand_nodes(self) -> int:
        """Number of demand nodes"""
        return len(self.demand_nodes)
    
    @property
    def total_demand(self) -> float:
        """Total demand across all nodes"""
        return sum(self.demands.values())
    
    def get_distance(self, from_node: str, to_node: str) -> float:
        """Get distance/travel time between two nodes"""
        i = self.node_to_idx[from_node]
        j = self.node_to_idx[to_node]
        return self.distances[i, j]
    
    def get_demand(self, node: str) -> float:
        """Get demand for a node (0 for depots)"""
        return self.demands.get(node, 0.0)
    
    def is_depot(self, node: str) -> bool:
        """Check if node is a depot"""
        return node in self.depots
    
    def min_trucks_needed(self) -> int:
        """Calculate minimum trucks needed to satisfy all demand"""
        return int(np.ceil(self.total_demand / self.truck_capacity))
    
    def get_subset(self, node_subset: List[str], name: str = None) -> 'VRPInstance':
        """Create a sub-instance with only specified nodes"""
        # Ensure all depots are included
        all_nodes = list(set(self.depots + node_subset))
        
        # Build new index mappings
        new_node_to_idx = {n: i for i, n in enumerate(all_nodes)}
        new_idx_to_node = {i: n for n, i in new_node_to_idx.items()}
        
        # Extract distance submatrix
        old_indices = [self.node_to_idx[n] for n in all_nodes]
        new_distances = self.distances[np.ix_(old_indices, old_indices)]
        
        # Filter demands
        new_demands = {n: self.demands.get(n, 0.0) for n in all_nodes}
        
        # Filter coordinates if available
        new_coords = None
        if self.coordinates:
            new_coords = {n: self.coordinates[n] for n in all_nodes if n in self.coordinates}
        
        return VRPInstance(
            name=name or f"{self.name}_subset",
            nodes=all_nodes,
            depots=self.depots.copy(),
            demand_nodes=[n for n in all_nodes if n not in self.depots],
            demands=new_demands,
            distances=new_distances,
            node_to_idx=new_node_to_idx,
            idx_to_node=new_idx_to_node,
            truck_capacity=self.truck_capacity,
            num_trucks=self.num_trucks.copy(),
            unloading_time=self.unloading_time,
            coordinates=new_coords
        )


class DataLoader:
    """
    Loads VRP data from Excel case files.
    
    Expected Excel structure:
    - Sheet 'Distances': Distance/travel time matrix
    - Sheet 'Demands': Node demands
    - Sheet 'Depots': Depot definitions and truck availability
    - Sheet 'Coordinates': Optional node coordinates
    - Sheet 'SmallScenario': Nodes for small-scale scenario
    - Sheet 'LargeScenario': Nodes for large-scale scenario
    """
    
    def __init__(self, filepath: str):
        """
        Initialize data loader with path to Excel file.
        
        Args:
            filepath: Path to case_data.xlsx
        """
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")
        
        self.excel_file = pd.ExcelFile(filepath)
        self._cache: Dict[str, pd.DataFrame] = {}
    
    def _load_sheet(self, sheet_name: str) -> pd.DataFrame:
        """Load and cache a sheet from the Excel file"""
        if sheet_name not in self._cache:
            if sheet_name in self.excel_file.sheet_names:
                self._cache[sheet_name] = pd.read_excel(
                    self.excel_file, 
                    sheet_name=sheet_name
                )
            else:
                raise ValueError(f"Sheet '{sheet_name}' not found in Excel file")
        return self._cache[sheet_name]
    
    def load_distances(self, sheet_name: str = 'Distances') -> Tuple[np.ndarray, List[str]]:
        """
        Load distance matrix from Excel.
        
        Returns:
            distances: 2D numpy array of distances
            nodes: List of node names in matrix order
        """
        df = self._load_sheet(sheet_name)
        
        # Assume first column contains row labels
        if df.columns[0] in ['Node', 'From', 'Location', 'ID']:
            df = df.set_index(df.columns[0])
        else:
            # Try to use first column as index anyway
            df = df.set_index(df.columns[0])
        
        nodes = list(df.index.astype(str))
        distances = df.values.astype(float)
        
        # Ensure symmetric if needed
        if not np.allclose(distances, distances.T):
            print("Warning: Distance matrix not symmetric, using minimum of (i,j) and (j,i)")
            distances = np.minimum(distances, distances.T)
        
        return distances, nodes
    
    def load_demands(self, sheet_name: str = 'Demands') -> Dict[str, float]:
        """
        Load demand data from Excel.
        
        Returns:
            demands: Dict mapping node_id -> demand
        """
        df = self._load_sheet(sheet_name)
        
        # Find columns for node ID and demand
        node_col = None
        demand_col = None
        
        for col in df.columns:
            col_lower = str(col).lower()
            if 'node' in col_lower or 'id' in col_lower or 'location' in col_lower:
                node_col = col
            if 'demand' in col_lower or 'pallet' in col_lower or 'quantity' in col_lower:
                demand_col = col
        
        if node_col is None:
            node_col = df.columns[0]
        if demand_col is None:
            demand_col = df.columns[1]
        
        demands = {}
        for _, row in df.iterrows():
            node_id = str(row[node_col])
            demand = float(row[demand_col]) if pd.notna(row[demand_col]) else 0.0
            demands[node_id] = demand
        
        return demands
    
    def load_depots(self, sheet_name: str = 'Depots') -> Tuple[List[str], Dict[str, int]]:
        """
        Load depot definitions and truck availability.
        
        Returns:
            depots: List of depot node IDs
            num_trucks: Dict mapping depot_id -> number of available trucks
        """
        df = self._load_sheet(sheet_name)
        
        # Find relevant columns
        depot_col = None
        trucks_col = None
        
        for col in df.columns:
            col_lower = str(col).lower()
            if 'depot' in col_lower or 'node' in col_lower or 'id' in col_lower:
                depot_col = col
            if 'truck' in col_lower or 'vehicle' in col_lower or 'capacity' in col_lower:
                trucks_col = col
        
        if depot_col is None:
            depot_col = df.columns[0]
        
        depots = [str(x) for x in df[depot_col].dropna().tolist()]
        
        num_trucks = {}
        if trucks_col is not None:
            for _, row in df.iterrows():
                depot_id = str(row[depot_col])
                n_trucks = int(row[trucks_col]) if pd.notna(row[trucks_col]) else 10
                num_trucks[depot_id] = n_trucks
        else:
            # Default: unlimited trucks
            for depot in depots:
                num_trucks[depot] = 100
        
        return depots, num_trucks
    
    def load_coordinates(self, sheet_name: str = 'Coordinates') -> Optional[Dict[str, Tuple[float, float]]]:
        """
        Load node coordinates for visualization.
        
        Returns:
            coordinates: Dict mapping node_id -> (lat, lon) or None if not available
        """
        if sheet_name not in self.excel_file.sheet_names:
            return None
        
        df = self._load_sheet(sheet_name)
        
        # Find columns
        node_col = lat_col = lon_col = None
        for col in df.columns:
            col_lower = str(col).lower()
            if 'node' in col_lower or 'id' in col_lower:
                node_col = col
            if 'lat' in col_lower or 'y' == col_lower:
                lat_col = col
            if 'lon' in col_lower or 'lng' in col_lower or 'x' == col_lower:
                lon_col = col
        
        if node_col is None or lat_col is None or lon_col is None:
            return None
        
        coords = {}
        for _, row in df.iterrows():
            node_id = str(row[node_col])
            lat = float(row[lat_col])
            lon = float(row[lon_col])
            coords[node_id] = (lat, lon)
        
        return coords
    
    def load_scenario_nodes(self, scenario: str) -> List[str]:
        """
        Load nodes for a specific scenario.
        
        Args:
            scenario: 'small' or 'large'
            
        Returns:
            nodes: List of demand node IDs for the scenario
        """
        sheet_name = 'SmallScenario' if scenario.lower() == 'small' else 'LargeScenario'
        
        if sheet_name not in self.excel_file.sheet_names:
            # Return all non-depot nodes as fallback
            demands = self.load_demands()
            depots, _ = self.load_depots()
            return [n for n in demands.keys() if n not in depots]
        
        df = self._load_sheet(sheet_name)
        
        # Get first column as node list
        node_col = df.columns[0]
        return [str(x) for x in df[node_col].dropna().tolist()]
    
    def load_instance(self, 
                      name: str = 'main',
                      truck_capacity: float = 40.0,
                      unloading_time: float = 1.0) -> VRPInstance:
        """
        Load complete VRP instance from Excel file.
        
        Args:
            name: Instance name
            truck_capacity: Truck capacity in pallets
            unloading_time: Unloading time at each node in hours
            
        Returns:
            VRPInstance object
        """
        # Load all components
        distances, nodes = self.load_distances()
        demands = self.load_demands()
        depots, num_trucks = self.load_depots()
        coordinates = self.load_coordinates()
        
        # Ensure demands exist for all nodes
        for node in nodes:
            if node not in demands:
                demands[node] = 0.0
        
        # Set depot demands to 0
        for depot in depots:
            demands[depot] = 0.0
        
        # Build index mappings
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        idx_to_node = {i: n for n, i in node_to_idx.items()}
        
        # Identify demand nodes
        demand_nodes = [n for n in nodes if n not in depots]
        
        return VRPInstance(
            name=name,
            nodes=nodes,
            depots=depots,
            demand_nodes=demand_nodes,
            demands=demands,
            distances=distances,
            node_to_idx=node_to_idx,
            idx_to_node=idx_to_node,
            truck_capacity=truck_capacity,
            num_trucks=num_trucks,
            unloading_time=unloading_time,
            coordinates=coordinates
        )
    
    def load_small_scenario(self, 
                            truck_capacity: float = 40.0,
                            unloading_time: float = 1.0) -> VRPInstance:
        """Load small-scale scenario instance"""
        main_instance = self.load_instance('small', truck_capacity, unloading_time)
        scenario_nodes = self.load_scenario_nodes('small')
        return main_instance.get_subset(scenario_nodes, 'small_scenario')
    
    def load_large_scenario(self,
                            truck_capacity: float = 40.0,
                            unloading_time: float = 1.0) -> VRPInstance:
        """Load large-scale scenario instance"""
        main_instance = self.load_instance('large', truck_capacity, unloading_time)
        scenario_nodes = self.load_scenario_nodes('large')
        return main_instance.get_subset(scenario_nodes, 'large_scenario')


def create_sample_instance() -> VRPInstance:
    """
    Create a sample VRP instance for testing when no Excel file is available.
    
    Returns:
        VRPInstance: A sample problem instance
    """
    # Define nodes
    nodes = ['D1', 'N1', 'N2', 'N3', 'N4', 'N5', 'N6']
    depots = ['D1']
    demand_nodes = ['N1', 'N2', 'N3', 'N4', 'N5', 'N6']
    
    # Define demands (pallets)
    demands = {
        'D1': 0,
        'N1': 15,
        'N2': 20,
        'N3': 10,
        'N4': 25,
        'N5': 18,
        'N6': 12
    }
    
    # Define distance matrix (travel times in hours)
    # Symmetric, satisfies triangle inequality
    distances = np.array([
        #  D1    N1    N2    N3    N4    N5    N6
        [0.0,  1.5,  2.0,  2.5,  3.0,  1.8,  2.2],  # D1
        [1.5,  0.0,  1.0,  2.0,  2.5,  1.2,  1.8],  # N1
        [2.0,  1.0,  0.0,  1.5,  2.0,  1.5,  1.0],  # N2
        [2.5,  2.0,  1.5,  0.0,  1.0,  2.0,  1.5],  # N3
        [3.0,  2.5,  2.0,  1.0,  0.0,  2.5,  2.0],  # N4
        [1.8,  1.2,  1.5,  2.0,  2.5,  0.0,  1.3],  # N5
        [2.2,  1.8,  1.0,  1.5,  2.0,  1.3,  0.0],  # N6
    ])
    
    # Index mappings
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    idx_to_node = {i: n for n, i in node_to_idx.items()}
    
    # Coordinates for visualization (fictional)
    coordinates = {
        'D1': (35.0, -80.0),
        'N1': (35.5, -79.5),
        'N2': (35.3, -79.0),
        'N3': (34.8, -79.2),
        'N4': (34.5, -79.0),
        'N5': (35.6, -80.2),
        'N6': (35.2, -79.3)
    }
    
    return VRPInstance(
        name='sample',
        nodes=nodes,
        depots=depots,
        demand_nodes=demand_nodes,
        demands=demands,
        distances=distances,
        node_to_idx=node_to_idx,
        idx_to_node=idx_to_node,
        truck_capacity=40.0,
        num_trucks={'D1': 10},
        unloading_time=1.0,
        coordinates=coordinates
    )


def create_large_sample_instance() -> VRPInstance:
    """
    Create a larger sample VRP instance for testing heuristics.
    
    Returns:
        VRPInstance: A larger sample problem instance with 2 depots
    """
    np.random.seed(42)
    
    # Define nodes - 2 depots + 20 demand nodes
    depots = ['D1', 'D2']
    demand_nodes = [f'N{i}' for i in range(1, 21)]
    nodes = depots + demand_nodes
    n = len(nodes)
    
    # Generate random coordinates
    coordinates = {}
    # Depots at opposite corners
    coordinates['D1'] = (35.0, -80.0)
    coordinates['D2'] = (34.0, -79.0)
    
    # Demand nodes scattered
    for node in demand_nodes:
        lat = 34.0 + np.random.rand() * 1.5
        lon = -80.5 + np.random.rand() * 2.0
        coordinates[node] = (lat, lon)
    
    # Generate distance matrix based on coordinates
    distances = np.zeros((n, n))
    for i, n1 in enumerate(nodes):
        for j, n2 in enumerate(nodes):
            if i != j:
                lat1, lon1 = coordinates[n1]
                lat2, lon2 = coordinates[n2]
                # Approximate travel time (hours)
                dist = np.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2)
                distances[i, j] = dist * 2  # Scale to reasonable travel times
    
    # Generate demands
    demands = {d: 0 for d in depots}
    for node in demand_nodes:
        demands[node] = np.random.randint(5, 30)
    
    # Index mappings
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    idx_to_node = {i: n for n, i in node_to_idx.items()}
    
    return VRPInstance(
        name='large_sample',
        nodes=nodes,
        depots=depots,
        demand_nodes=demand_nodes,
        demands=demands,
        distances=distances,
        node_to_idx=node_to_idx,
        idx_to_node=idx_to_node,
        truck_capacity=40.0,
        num_trucks={'D1': 15, 'D2': 15},
        unloading_time=1.0,
        coordinates=coordinates
    )


if __name__ == '__main__':
    # Test with sample instance
    print("Creating sample VRP instance...")
    instance = create_sample_instance()
    print(f"Instance: {instance.name}")
    print(f"Nodes: {instance.n_nodes} ({instance.n_depots} depots, {instance.n_demand_nodes} demand nodes)")
    print(f"Total demand: {instance.total_demand} pallets")
    print(f"Truck capacity: {instance.truck_capacity} pallets")
    print(f"Min trucks needed: {instance.min_trucks_needed()}")
    print(f"\nDemands: {instance.demands}")
    print(f"\nDistance matrix:\n{instance.distances}")
