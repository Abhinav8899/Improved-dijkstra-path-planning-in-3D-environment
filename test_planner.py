import unittest

import numpy as np

from Improved_Dijkstra import DijkstraPlanner

BOUNDS = np.array([[0, 6], [0, 6], [0, 6]])
START = np.array([1.0, 1.0, 1.0])


class PlannerTest(unittest.TestCase):
    def test_reaches_goal_around_obstacle(self):
        goal = np.array([5.0, 5.0, 5.0])
        planner = DijkstraPlanner(START, goal, BOUNDS, [np.array([2, 2, 0, 4, 4, 6])])
        path = planner.plan_path()
        np.testing.assert_array_equal(path[0], START)
        np.testing.assert_array_equal(path[-1], goal)
        self.assertFalse(any(planner.check_collision(p) for p in path))

    def test_unreachable_goal_returns_partial_path_without_goal(self):
        goal = np.array([4.0, 4.0, 4.0])
        planner = DijkstraPlanner(START, goal, BOUNDS, [np.array([3, 3, 3, 5, 5, 5])])
        path = planner.plan_path()
        np.testing.assert_array_equal(path[0], START)
        self.assertFalse(np.array_equal(path[-1], goal))
        self.assertFalse(any(planner.check_collision(p) for p in path))


if __name__ == "__main__":
    unittest.main()
