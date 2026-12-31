# Improved Dijkstra (A*) Path Planner

A high-efficiency 3D path planning implementation utilizing an **Improved Dijkstra** (A*) search strategy. Unlike sampling-based methods, this planner performs a structured grid search to find the shortest path on the grid while navigating 3D obstacles.

## 🛠 Key Features
* **Optimal Pathfinding:** Finds the shortest grid path using a Priority Queue (Min-Heap) and Euclidean heuristics.
* **3D Voxel Search:** Operates in a 3D grid with configurable resolution (default 0.5m) for fine-tuned navigation.
* **18-Direction Movement:** Supports cardinal and diagonal movements (18 directions) for smoother, more natural trajectories.
* **Collision Safety:** Integrated box and spherical obstacle detection with customizable safety margins.
* **Partial Path Recovery:** If a full path to the goal is unreachable, the planner returns the best possible partial path based on proximity to the target.

## 🚀 Getting Started

### Prerequisites
* Python 3.x
* NumPy (planner)
* Matplotlib and psutil (benchmarks)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Abhinav8899/Improved-dijkstra-path-planning-in-3D-environment.git
   cd Improved-dijkstra-path-planning-in-3D-environment
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 📁 Project Structure

| File | Purpose |
|---|---|
| `Improved_Dijkstra.py` | The planner (`DijkstraPlanner`) |
| `benchmark.py` | Benchmark scenarios, metrics and 3D plot |
| `test_planner.py` | Planner tests |

## 📊 Performance Benchmarking

`benchmark.py` measures **execution time**, **node expansion**, and **path quality** in three scenarios.

```bash
python benchmark.py 1   # 50 x 50 x 10 space, 12 mixed and floating obstacles
python benchmark.py 2   # 30 x 30 x 15 urban space, 15 buildings
python benchmark.py 3   # Same urban space, 7 buildings
```

Add `--no-plot` to print metrics only, or `--algorithm path/to/planner.py` to benchmark another planner.

## 🧪 Tests

```bash
python -m unittest
```

## 🤝 Contributing
Feel free to fork this repository and submit pull requests. For major changes, please open an issue first to discuss what you would like to change.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
