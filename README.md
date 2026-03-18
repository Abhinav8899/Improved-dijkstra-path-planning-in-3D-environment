# Improved Dijkstra (A*) Path Planner

A high-efficiency 3D path planning implementation utilizing an **Improved Dijkstra** (A*) search strategy. Unlike sampling-based methods, this planner performs a structured grid search to guarantee the mathematically shortest path between coordinates while navigating 3D obstacles.

## 🛠 Key Features
* **Optimal Pathfinding:** Guarantees the shortest path by utilizing a Priority Queue (Min-Heap) and Euclidean heuristics.
* **3D Voxel Search:** Operates in a 3D grid with configurable resolution (default 0.5m) for fine-tuned navigation.
* **18-Degree Movement:** Supports cardinal and diagonal movements (18 directions) for smoother, more natural trajectories.
* **Collision Safety:** Integrated box and spherical obstacle detection with customizable safety margins.
* **Partial Path Recovery:** If a full path to the goal is unreachable, the planner returns the best possible partial path based on proximity to the target.

## 🚀 Getting Started

### Prerequisites
* Python 3.x
* NumPy

```bash
pip install numpy
```

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Abhinav8899/Improved-dijkstra-path-planning-in-3D-environment.git
   cd Improved-dijkstra-path-planning-in-3D-environment
   ```

 📊 Performance Benchmarking

This repository includes three pre-configured benchmark scenarios to evaluate the algorithm's performance in 3D environments. These scripts measure **execution time**, **node expansion**, and **path optimality**.

### How to Run
Execute the benchmarks directly from your terminal:

```bash
# Scenario 1: Basic environment with low obstacle density
python benchmarksingle1.py

# Scenario 2: Moderate complexity with intersecting obstacles
python benchmarksingle2.py

# Scenario 3: High-complexity stress test with dense 3D obstacle fields
python benchmarksingle3.py
```

## 🤝 Contributing
Feel free to fork this repository and submit pull requests. For major changes, please open an issue first to discuss what you would like to change.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
