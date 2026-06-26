"""A coarse 2-D occupancy grid + A* planner for Spot's ground navigation.

Tree trunks (inflated by the robot's half-width plus a safety margin) are
rasterised onto the grid. ``astar`` searches it with an 8-connected grid
search, and a simple greedy line-of-sight pass ("string pulling") then
prunes the raw cell-by-cell path down to the handful of waypoints that
actually matter, instead of forcing the robot to crawl along
diagonally-stepped grid cells.
"""

import heapq
import math


class OccupancyGrid:
    def __init__(self, x_min, x_max, y_min, y_max, cell_size=0.6):
        self.x_min, self.y_min = x_min, y_min
        self.cell_size = cell_size
        self.cols = max(1, int((x_max - x_min) / cell_size) + 1)
        self.rows = max(1, int((y_max - y_min) / cell_size) + 1)
        self.blocked = [[False] * self.cols for _ in range(self.rows)]

    def _cell(self, x, y):
        c = int((x - self.x_min) / self.cell_size)
        r = int((y - self.y_min) / self.cell_size)
        return r, c

    def _in_bounds(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    def add_obstacle(self, ox, oy, radius):
        cell_radius = int(math.ceil(radius / self.cell_size)) + 1
        cr, cc = self._cell(ox, oy)
        for dr in range(-cell_radius, cell_radius + 1):
            for dc in range(-cell_radius, cell_radius + 1):
                r, c = cr + dr, cc + dc
                if not self._in_bounds(r, c):
                    continue
                wx = self.x_min + c * self.cell_size
                wy = self.y_min + r * self.cell_size
                if (wx - ox) ** 2 + (wy - oy) ** 2 <= radius ** 2:
                    self.blocked[r][c] = True

    def is_free(self, x, y):
        r, c = self._cell(x, y)
        return self._in_bounds(r, c) and not self.blocked[r][c]

    def _segment_free(self, x0, y0, x1, y1, step=None):
        step = step or self.cell_size * 0.5
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(dist / step))
        for i in range(n + 1):
            t = i / n
            if not self.is_free(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t):
                return False
        return True

    # ------------------------------------------------------------------
    def astar(self, start, goal):
        sr, sc = self._cell(*start)
        gr, gc = self._cell(*goal)
        if not self._in_bounds(sr, sc) or not self._in_bounds(gr, gc):
            return None
        if self.blocked[gr][gc]:
            # Goal sits inside a (slightly) inflated cell -- nudge isn't
            # worth the complexity here; the caller picks standoff points
            # that should already clear this, so just bail and let it
            # fall back to a direct line.
            return None

        def h(r, c):
            return math.hypot(r - gr, c - gc)

        open_heap = [(h(sr, sc), 0.0, (sr, sc))]
        came_from = {(sr, sc): None}
        best_cost = {(sr, sc): 0.0}
        neighbours = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                      (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
                      (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]

        found = False
        while open_heap:
            _, cost, node = heapq.heappop(open_heap)
            if cost > best_cost.get(node, float('inf')):
                continue
            if node == (gr, gc):
                found = True
                break
            r, c = node
            for dr, dc, w in neighbours:
                nr, nc = r + dr, c + dc
                if not self._in_bounds(nr, nc) or self.blocked[nr][nc]:
                    continue
                new_cost = cost + w
                if new_cost < best_cost.get((nr, nc), float('inf')):
                    best_cost[(nr, nc)] = new_cost
                    came_from[(nr, nc)] = node
                    heapq.heappush(open_heap, (new_cost + h(nr, nc), new_cost, (nr, nc)))

        if not found:
            return None

        cells = []
        node = (gr, gc)
        while node is not None:
            cells.append(node)
            node = came_from[node]
        cells.reverse()

        waypoints = [(self.x_min + c * self.cell_size, self.y_min + r * self.cell_size)
                     for r, c in cells]
        waypoints[0] = start
        waypoints[-1] = goal
        return self._smooth(waypoints)

    def _smooth(self, waypoints):
        """Greedy string-pulling: from each kept waypoint, jump straight
        to the furthest later waypoint still reachable in a straight,
        obstacle-free line."""
        if len(waypoints) <= 2:
            return waypoints
        n = len(waypoints)
        result = [waypoints[0]]
        i = 0
        while i < n - 1:
            j = n - 1
            while j > i + 1 and not self._segment_free(
                    waypoints[i][0], waypoints[i][1], waypoints[j][0], waypoints[j][1]):
                j -= 1
            result.append(waypoints[j])
            i = j
        return result
