import argparse
import os
import time
import psutil
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from typing import Any, List
import importlib.util
import sys
import inspect


def calculate_path_length(path: np.ndarray) -> float:
    """Calculate the total length of a path."""
    if path is None or len(path) < 2:
        return 0.0
    return np.sum(np.linalg.norm(path[1:] - path[:-1], axis=1))


def calculate_path_clearance(path: np.ndarray, obstacles: List[Any]) -> float:
    """Calculate the mean distance from path points to their nearest obstacle."""

    def distance_to_obstacle(point: np.ndarray, obstacle: Any) -> float:
        """Calculate the distance from a point to an obstacle."""
        if isinstance(obstacle, np.ndarray):  # Box obstacle
            x, y, z = point
            ox_min, oy_min, oz_min, ox_max, oy_max, oz_max = obstacle
            dx = max(ox_min - x, 0, x - ox_max)
            dy = max(oy_min - y, 0, y - oy_max)
            dz = max(oz_min - z, 0, z - oz_max)
            return np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        elif isinstance(obstacle, dict):  # Dynamic obstacle
            return np.linalg.norm(point - obstacle['position']) - obstacle['radius']
        else:  # Static spherical obstacle
            center, radius = obstacle
            return np.linalg.norm(point - np.array(center)) - radius

    if path is None:
        return 0.0

    clearances = []
    for point in path:
        min_clearance = float('inf')
        for obs in obstacles:
            min_clearance = min(min_clearance, distance_to_obstacle(point, obs))
        clearances.append(min_clearance)
    return np.mean(clearances)


def calculate_path_smoothness(path: np.ndarray) -> float:
    """Calculate the smoothness of the path as a percentage."""
    if path is None or len(path) < 3:
        return 0.0

    # Calculate angles between consecutive segments
    angles = []
    for i in range(1, len(path) - 1):
        v1 = path[i] - path[i - 1]
        v2 = path[i + 1] - path[i]
        # Normalize vectors
        v1 = v1 / (np.linalg.norm(v1) + 1e-6)
        v2 = v2 / (np.linalg.norm(v2) + 1e-6)
        # Calculate angle in radians
        angle = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
        angles.append(angle)

    # Convert angles to smoothness percentage
    # 0 degrees (parallel segments) = 100% smooth
    # 180 degrees (complete reversal) = 0% smooth
    angles = np.array(angles)
    smoothness = 100 * (1 - np.mean(angles) / np.pi)

    return smoothness


def calculate_path_efficiency(path: np.ndarray) -> float:
    """Calculate path efficiency as percentage (direct distance / path length)"""
    if path is None or len(path) < 2:
        return 0.0

    # Calculate direct distance from start to goal
    direct_distance = np.linalg.norm(path[-1] - path[0])
    # Calculate actual path length
    path_length = calculate_path_length(path)

    if path_length == 0:
        return 0.0

    # Calculate efficiency as percentage
    efficiency = (direct_distance / path_length) * 100

    return min(efficiency, 100.0)  # Cap at 100%


def visualize_path(bounds: np.ndarray, obstacles: List[Any], path: np.ndarray,
                   start: np.ndarray, goal: np.ndarray) -> None:
    """Visualize the path in a 3D environment."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Set bounds
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_zlim(bounds[2])

    # Plot obstacles
    for obs in obstacles:
        if isinstance(obs, np.ndarray):  # Box obstacle
            ox_min, oy_min, oz_min, ox_max, oy_max, oz_max = obs
            vertices = [
                # Bottom face
                [(ox_min, oy_min, oz_min), (ox_max, oy_min, oz_min),
                 (ox_max, oy_max, oz_min), (ox_min, oy_max, oz_min)],
                # Top face
                [(ox_min, oy_min, oz_max), (ox_max, oy_min, oz_max),
                 (ox_max, oy_max, oz_max), (ox_min, oy_max, oz_max)],
                # Side faces
                [(ox_min, oy_min, oz_min), (ox_max, oy_min, oz_min),
                 (ox_max, oy_min, oz_max), (ox_min, oy_min, oz_max)],
                [(ox_max, oy_min, oz_min), (ox_max, oy_max, oz_min),
                 (ox_max, oy_max, oz_max), (ox_max, oy_min, oz_max)],
                [(ox_max, oy_max, oz_min), (ox_min, oy_max, oz_min),
                 (ox_min, oy_max, oz_max), (ox_max, oy_max, oz_max)],
                [(ox_min, oy_max, oz_min), (ox_min, oy_min, oz_min),
                 (ox_min, oy_min, oz_max), (ox_min, oy_max, oz_max)]
            ]
            ax.add_collection3d(Poly3DCollection(vertices,
                                                 facecolors='gray',
                                                 alpha=0.3,
                                                 linewidth=1,
                                                 edgecolor='black'))

    # Plot path
    if path is not None and len(path) > 0:
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], path[:, 2], 'b-',
                linewidth=2, label='Path')

    # Plot start and goal points
    ax.scatter(start[0], start[1], start[2],
               c='green', s=100, label='Start')
    ax.scatter(goal[0], goal[1], goal[2],
               c='red', s=100, label='Goal')

    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title('UAV Path Planning in 3D Environment')
    ax.legend()
    plt.show()


def load_algorithm(file_path: str) -> Any:
    """Dynamically load the algorithm module and find the planner class."""
    try:
        # Load the module
        spec = importlib.util.spec_from_file_location("algorithm", file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module from {file_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["algorithm"] = module
        spec.loader.exec_module(module)

        # Find the first class that has plan_path method
        for name, obj in inspect.getmembers(module):
            if inspect.isclass(obj) and hasattr(obj, 'plan_path'):
                return obj

        raise AttributeError("No suitable path planning class found in the module")
    except Exception as e:
        print(f"Error loading algorithm: {str(e)}")
        return None


# scenario number: (bounds, box obstacles, start, goal)
SCENARIOS = {
    1: (
        [[0, 50], [0, 50], [0, 10]],
        [
            [20, 20, 0, 25, 25, 10],
            [30, 15, 0, 35, 20, 10],
            [10, 30, 0, 15, 35, 10],
            [5, 15, 0, 8, 40, 8],
            [25, 35, 2, 30, 45, 7],
            [35, 25, 0, 45, 28, 6],
            [15, 5, 0, 35, 8, 5],
            [40, 35, 0, 43, 45, 9],
            [18, 18, 6, 22, 22, 10],
            [28, 28, 4, 32, 32, 8],
            [12, 25, 3, 16, 28, 7],
            [38, 12, 2, 42, 16, 6],
        ],
        [2., 2., 2.],
        [47., 33., 5.],
    ),
    2: (
        [[-15, 15], [-15, 15], [0, 15]],
        [
            [-8, -8, 0, -6, -6, 9],
            [4, 4, 0, 6, 6, 10],
            [-3, 3, 0, -1, 5, 8],
            [0, -5, 0, 2, -3, 9.5],
            [-4, -2, 0, -2, 0, 8.5],
            [8, 8, 0, 10, 10, 9.8],
            [-10, 5, 0, -8, 7, 8.7],
            [6, -8, 0, 8, -6, 9.2],
            [7, -3, 0, 9, -1, 8.8],
            [-7, -4, 0, -5, -2, 9.7],
            [1, 1, 0, 3, 3, 9.4],
            [-9, 0, 0, -7, 2, 8.9],
            [5, -7, 0, 7, -5, 9.1],
            [-2, -7, 0, 0, -5, 8.6],
            [3, 6, 0, 5, 8, 9.3],
        ],
        [-12., -12., 1.],
        [12., 12., 5.],
    ),
}
# Scenario 3 is scenario 2 with only its first seven buildings.
SCENARIOS[3] = (SCENARIOS[2][0], SCENARIOS[2][1][:7], *SCENARIOS[2][2:])


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a 3D path planner.")
    parser.add_argument("scenario", type=int, choices=sorted(SCENARIOS))
    parser.add_argument("--algorithm", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "Improved_Dijkstra.py"),
                        help="file with a class that takes start, goal, bounds, obstacles and has plan_path()")
    parser.add_argument("--no-plot", action="store_true", help="print metrics only")
    args = parser.parse_args()

    PlannerClass = load_algorithm(args.algorithm)
    if PlannerClass is None:
        raise SystemExit(1)

    bounds, obstacles, start, goal = map(np.array, SCENARIOS[args.scenario])
    process = psutil.Process()
    initial_memory = process.memory_info().rss
    start_cpu = time.process_time()
    start_time = time.perf_counter()

    planner = PlannerClass(start=start, goal=goal, bounds=bounds, obstacles=obstacles)
    path = planner.plan_path()

    elapsed = time.perf_counter() - start_time
    cpu_usage = (time.process_time() - start_cpu) / elapsed / os.cpu_count() * 100
    memory_usage = (process.memory_info().rss - initial_memory) / (1024 * 1024)
    has_path = path is not None and len(path) > 0
    reached_goal = has_path and np.allclose(path[-1], goal)

    print("\nPath Planning Metrics:")
    print(f"Goal Reached: {'Yes' if reached_goal else 'No'}")
    if has_path:
        print(f"Path Length (m): {calculate_path_length(path):.2f}")
        print(f"Mean Path Clearance (m): {calculate_path_clearance(path, obstacles):.2f}")
        print(f"Path Smoothness (%): {calculate_path_smoothness(path):.2f}")
        print(f"Path Efficiency (%): {calculate_path_efficiency(path):.2f}")
    print(f"CPU Usage (%): {cpu_usage:.2f}")
    print(f"Computational Time (s): {elapsed:.3f}")
    print(f"Memory Usage (MB): {memory_usage:.2f}")
    if hasattr(planner, 'nodes'):
        print(f"Iterations: {len(planner.nodes)}")

    if has_path and not args.no_plot:
        visualize_path(bounds, obstacles, path, start, goal)


if __name__ == "__main__":
    main()
