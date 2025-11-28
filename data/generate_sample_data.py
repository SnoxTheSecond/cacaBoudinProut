"""
Sample Data Generator for Disaster Relief VRP

Creates a sample case_data.xlsx file with realistic disaster relief data
for testing when the actual case study data is not available.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_sample_data(output_path: str = 'data/case_data.xlsx',
                         seed: int = 42):
    """
    Generate sample VRP data in Excel format.
    
    Creates sheets:
    - Distances: Travel time matrix
    - Demands: Node demands
    - Depots: Depot definitions
    - Coordinates: Node locations
    - SmallScenario: Nodes for small scenario
    - LargeScenario: Nodes for large scenario
    
    Args:
        output_path: Path for output Excel file
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)
    
    # Define network structure
    depots = ['Depot_A', 'Depot_B']
    
    # Demand nodes - mix of cities/towns affected by disaster
    small_nodes = ['Shelter_1', 'Shelter_2', 'Shelter_3', 'Hospital_1', 
                   'School_1', 'Community_Center']
    
    additional_nodes = [
        'Shelter_4', 'Shelter_5', 'Hospital_2', 'School_2', 'School_3',
        'Church_1', 'Stadium', 'Mall', 'Fire_Station', 'Police_HQ',
        'Town_Hall', 'Library', 'Park_Camp', 'Beach_Camp'
    ]
    
    all_demand_nodes = small_nodes + additional_nodes
    all_nodes = depots + all_demand_nodes
    n_nodes = len(all_nodes)
    
    # Generate coordinates (approximate NC coastal region)
    coordinates = {}
    
    # Depots positioned strategically
    coordinates['Depot_A'] = (35.2, -77.5)  # Near Greenville, NC
    coordinates['Depot_B'] = (34.7, -76.8)  # Near Morehead City, NC
    
    # Demand nodes scattered in disaster zone
    base_lat, base_lon = 34.8, -77.2
    for i, node in enumerate(all_demand_nodes):
        lat = base_lat + np.random.uniform(-0.5, 0.5)
        lon = base_lon + np.random.uniform(-0.6, 0.6)
        coordinates[node] = (lat, lon)
    
    # Generate distance matrix (travel times in hours)
    # Using approximate driving times based on distances
    distances = np.zeros((n_nodes, n_nodes))
    
    for i, n1 in enumerate(all_nodes):
        for j, n2 in enumerate(all_nodes):
            if i != j:
                lat1, lon1 = coordinates[n1]
                lat2, lon2 = coordinates[n2]
                
                # Approximate distance in degrees
                dist = np.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2)
                
                # Convert to travel time (assume ~40 mph average with disaster conditions)
                # 1 degree ≈ 69 miles
                miles = dist * 69
                hours = miles / 40
                
                # Add some random variation for road conditions
                hours *= np.random.uniform(0.9, 1.3)
                
                distances[i, j] = round(hours, 2)
    
    # Ensure symmetry
    distances = (distances + distances.T) / 2
    
    # Generate demands (pallets needed)
    demands = {}
    for node in depots:
        demands[node] = 0
    
    for node in all_demand_nodes:
        # Shelters and hospitals have higher demand
        if 'Shelter' in node or 'Hospital' in node:
            demand = np.random.randint(15, 35)
        elif 'School' in node or 'Stadium' in node:
            demand = np.random.randint(10, 25)
        else:
            demand = np.random.randint(5, 20)
        demands[node] = demand
    
    # Create DataFrames
    
    # 1. Distances sheet
    dist_df = pd.DataFrame(
        distances,
        index=all_nodes,
        columns=all_nodes
    )
    dist_df.index.name = 'From/To'
    
    # 2. Demands sheet
    demand_df = pd.DataFrame({
        'Node': list(demands.keys()),
        'Demand_Pallets': list(demands.values())
    })
    
    # 3. Depots sheet
    depot_df = pd.DataFrame({
        'Depot_ID': depots,
        'Trucks_Available': [15, 12],
        'Description': ['Main Distribution Center', 'Secondary Hub']
    })
    
    # 4. Coordinates sheet
    coord_df = pd.DataFrame({
        'Node': list(coordinates.keys()),
        'Latitude': [c[0] for c in coordinates.values()],
        'Longitude': [c[1] for c in coordinates.values()]
    })
    
    # 5. Small scenario (first depot + 6 nodes)
    small_df = pd.DataFrame({
        'Node': small_nodes
    })
    
    # 6. Large scenario (all nodes)
    large_df = pd.DataFrame({
        'Node': all_demand_nodes
    })
    
    # Write to Excel
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        dist_df.to_excel(writer, sheet_name='Distances')
        demand_df.to_excel(writer, sheet_name='Demands', index=False)
        depot_df.to_excel(writer, sheet_name='Depots', index=False)
        coord_df.to_excel(writer, sheet_name='Coordinates', index=False)
        small_df.to_excel(writer, sheet_name='SmallScenario', index=False)
        large_df.to_excel(writer, sheet_name='LargeScenario', index=False)
    
    print(f"Sample data generated: {output_path}")
    print(f"  - {len(depots)} depots")
    print(f"  - {len(all_demand_nodes)} demand nodes")
    print(f"  - Total demand: {sum(demands.values())} pallets")
    print(f"  - Small scenario: {len(small_nodes)} nodes")
    print(f"  - Large scenario: {len(all_demand_nodes)} nodes")
    
    return output_path


def generate_simple_test_data(output_path: str = 'data/test_data.xlsx'):
    """
    Generate simple test data for unit testing.
    
    Creates a small 1-depot, 4-node problem.
    """
    np.random.seed(123)
    
    nodes = ['D1', 'N1', 'N2', 'N3', 'N4']
    
    # Simple distance matrix
    distances = np.array([
        [0.0, 1.0, 2.0, 1.5, 2.5],
        [1.0, 0.0, 1.0, 2.0, 1.5],
        [2.0, 1.0, 0.0, 1.0, 2.0],
        [1.5, 2.0, 1.0, 0.0, 1.0],
        [2.5, 1.5, 2.0, 1.0, 0.0]
    ])
    
    demands = {'D1': 0, 'N1': 10, 'N2': 15, 'N3': 12, 'N4': 8}
    
    coordinates = {
        'D1': (0, 0),
        'N1': (1, 0),
        'N2': (2, 1),
        'N3': (1, 2),
        'N4': (0, 1)
    }
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Distances
        pd.DataFrame(distances, index=nodes, columns=nodes).to_excel(
            writer, sheet_name='Distances'
        )
        
        # Demands
        pd.DataFrame({
            'Node': list(demands.keys()),
            'Demand': list(demands.values())
        }).to_excel(writer, sheet_name='Demands', index=False)
        
        # Depots
        pd.DataFrame({
            'Depot': ['D1'],
            'Trucks': [10]
        }).to_excel(writer, sheet_name='Depots', index=False)
        
        # Coordinates
        pd.DataFrame({
            'Node': list(coordinates.keys()),
            'X': [c[0] for c in coordinates.values()],
            'Y': [c[1] for c in coordinates.values()]
        }).to_excel(writer, sheet_name='Coordinates', index=False)
        
        # Scenarios
        pd.DataFrame({'Node': ['N1', 'N2', 'N3', 'N4']}).to_excel(
            writer, sheet_name='SmallScenario', index=False
        )
        pd.DataFrame({'Node': ['N1', 'N2', 'N3', 'N4']}).to_excel(
            writer, sheet_name='LargeScenario', index=False
        )
    
    print(f"Test data generated: {output_path}")
    return output_path


if __name__ == '__main__':
    import sys
    import os
    
    # Get project root
    project_root = Path(__file__).parent.parent
    os.chdir(project_root)
    
    # Generate sample data
    generate_sample_data('data/case_data.xlsx')
    generate_simple_test_data('data/test_data.xlsx')
    
    print("\nData files ready for analysis!")
