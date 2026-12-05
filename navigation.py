"""Shortest collision-free routes around inflated boxes in the known scene map."""
import heapq

import mujoco
import numpy as np


def plan_route(model, data, start, goal, clearance=0.4, ignored_geom=None):
    rectangles = []
    for geom in range(model.ngeom):
        if model.geom_group[geom] != 5 or geom == ignored_geom:
            continue
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("Route planning currently supports box obstacles")
        extent = np.abs(data.geom_xmat[geom].reshape(3, 3)) @ model.geom_size[geom]
        centre = data.geom_xpos[geom, :2]
        rectangles.append((centre - extent[:2] - clearance, centre + extent[:2] + clearance))

    def visible(a, b):
        for low, high in rectangles:
            entry, leave = 0.0, 1.0
            for axis in range(2):
                delta = b[axis] - a[axis]
                if abs(delta) < 1e-10:
                    if not low[axis] + 1e-6 < a[axis] < high[axis] - 1e-6:
                        entry, leave = 1.0, 0.0
                        break
                else:
                    crossings = sorted(((low[axis] + 1e-6 - a[axis]) / delta,
                                        (high[axis] - 1e-6 - a[axis]) / delta))
                    entry = max(entry, crossings[0])
                    leave = min(leave, crossings[1])
            if entry < leave:
                return False
        return True

    nodes = [np.asarray(start).copy(), np.asarray(goal).copy()]
    for low, high in rectangles:
        # Leave room for the walking policy's turning arc at each corner.
        nodes.extend(np.array([x, y]) for x in (low[0] - 0.7, high[0] + 0.7)
                     for y in (low[1] - 0.7, high[1] + 0.7))
    costs = {0: 0.0}
    parents = {}
    pending = [(0.0, 0)]
    while pending:
        cost, current = heapq.heappop(pending)
        if cost > costs[current]:
            continue
        if current == 1:
            route = []
            while current != 0:
                route.append(nodes[current])
                current = parents[current]
            return route[::-1]
        for neighbor, point in enumerate(nodes):
            candidate = cost + float(np.linalg.norm(point - nodes[current]))
            if candidate < costs.get(neighbor, float("inf")) and visible(nodes[current], point):
                costs[neighbor] = candidate
                parents[neighbor] = current
                heapq.heappush(pending, (candidate, neighbor))
    return []
