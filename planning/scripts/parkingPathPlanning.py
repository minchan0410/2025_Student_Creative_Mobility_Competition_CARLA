#!/usr/bin/env python3
import heapq
import math
import os
import sys
import threading
import time

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.msg import OccupancyGrid, Path
from scipy.spatial import cKDTree
from visualization_msgs.msg import Marker, MarkerArray

SCRIPT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIRECTORY not in sys.path:
    sys.path.insert(0, SCRIPT_DIRECTORY)

import reeds_shepp as rs_curve


FREE_MARKER_TOPIC = "/ego_vehicle/svm_ParkingSpace_markers"
OCC_TOPICS = ["/occ_map", "/ego_vehicle/occ_map"]
PATH_TOPIC = "/parking_path"
FRAME_ID = "ego_vehicle"
PLAN_HZ = 1.0

# The search grid can be coarse because Reeds-Shepp connects exactly to the goal.
XY_RESOLUTION = 0.20
YAW_RESOLUTION = math.radians(10.0)
MOTION_LENGTH = 0.40
PATH_STEP = 0.10
STEER_SAMPLE_COUNT = 11
MAX_EXPANSIONS = 30000
MAX_PLANNING_TIME = 20.0

GOAL_POSITION_TOLERANCE = 0.10
GOAL_YAW_TOLERANCE = math.radians(5.0)
MIN_FORWARD_DISTANCE = 0.30
MIN_REVERSE_DISTANCE = 0.30
GOAL_REPLAN_DISTANCE = 0.05
GOAL_REPLAN_YAW = math.radians(2.0)

# vehicle.micro.microlino values measured from the running CARLA vehicle.
WHEEL_BASE = 1.5247
MAX_STEER = math.radians(50.0)
MAX_CURVATURE = math.tan(MAX_STEER) / WHEEL_BASE
VEHICLE_FRONT = 1.1037
VEHICLE_REAR = 1.1037
VEHICLE_HALF_WIDTH = 0.7405
SAFETY_MARGIN = 0.05

OCCUPIED_THRESHOLD = 50
UNKNOWN_IS_OCCUPIED = False

REVERSE_COST = 1.05
DIRECTION_CHANGE_COST = 1.5
STEER_COST = 0.10
STEER_CHANGE_COST = 0.20
HEURISTIC_WEIGHT = 2.0
YAW_HEURISTIC_COST = 0.20

FORWARD = 1
REVERSE = -1

APPROACH_FORWARD = 0
REVERSE_RIGHT = 1
REVERSE_LEFT = 2
FINAL_FORWARD = 3
FINAL_PHASE = FINAL_FORWARD

PHASE_NAMES = (
    "forward",
    "reverse-right",
    "reverse-left",
    "final-forward",
)
PHASE_MIN_DISTANCE = (0.40, 0.40, 0.40, 0.30)
PHASE_MAX_DISTANCE = (8.00, 8.00, 8.00, 4.00)
PHASE_CHANGE_COST = 0.05


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def quaternion_to_yaw(quaternion):
    return normalize_angle(2.0 * math.atan2(quaternion.z, quaternion.w))


def yaw_to_quaternion(yaw):
    return Quaternion(
        x=0.0,
        y=0.0,
        z=math.sin(yaw * 0.5),
        w=math.cos(yaw * 0.5),
    )


def direction_mask(forward_distance, reverse_distance):
    mask = 0
    if forward_distance >= MIN_FORWARD_DISTANCE:
        mask |= 1
    if reverse_distance >= MIN_REVERSE_DISTANCE:
        mask |= 2
    return mask


def motion_commands(phase):
    if phase == APPROACH_FORWARD:
        return [(0.0, FORWARD)]

    if phase == REVERSE_RIGHT:
        return [
            (-ratio * MAX_STEER, REVERSE)
            for ratio in (1.0, 0.8, 0.6, 0.4, 0.2)
        ]

    if phase == REVERSE_LEFT:
        return [
            (ratio * MAX_STEER, REVERSE)
            for ratio in (0.2, 0.4, 0.6, 0.8, 1.0)
        ]

    commands = []
    for index in range(STEER_SAMPLE_COUNT):
        ratio = -1.0 + 2.0 * index / float(STEER_SAMPLE_COUNT - 1)
        commands.append((ratio * MAX_STEER, FORWARD))
    return commands


class SearchNode:
    __slots__ = (
        "x",
        "y",
        "yaw",
        "cost",
        "parent",
        "trajectory",
        "steer",
        "direction",
        "forward_distance",
        "reverse_distance",
        "mask",
        "phase",
        "phase_distance",
    )

    def __init__(
        self,
        x,
        y,
        yaw,
        cost,
        parent,
        trajectory,
        steer,
        direction,
        forward_distance,
        reverse_distance,
        phase,
        phase_distance,
    ):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.cost = cost
        self.parent = parent
        self.trajectory = trajectory
        self.steer = steer
        self.direction = direction
        self.forward_distance = forward_distance
        self.reverse_distance = reverse_distance
        self.mask = direction_mask(forward_distance, reverse_distance)
        self.phase = phase
        self.phase_distance = phase_distance


class GridMap:
    """Immutable occupancy-grid snapshot used by one planning run."""

    def __init__(self, message):
        self.frame_id = message.header.frame_id or FRAME_ID
        self.stamp = message.header.stamp
        self.resolution = float(message.info.resolution)
        self.width = int(message.info.width)
        self.height = int(message.info.height)
        self.origin_x = float(message.info.origin.position.x)
        self.origin_y = float(message.info.origin.position.y)
        self.max_x = self.origin_x + self.width * self.resolution
        self.max_y = self.origin_y + self.height * self.resolution

        self.data = np.asarray(message.data, dtype=np.int16).reshape(
            self.height,
            self.width,
        ).copy()
        occupied = self.data >= OCCUPIED_THRESHOLD
        if UNKNOWN_IS_OCCUPIED:
            occupied |= self.data < 0

        rows, columns = np.nonzero(occupied)
        if len(columns) == 0:
            self.obstacle_points = np.empty((0, 2), dtype=float)
            self.obstacle_tree = None
        else:
            obstacle_x = self.origin_x + (columns + 0.5) * self.resolution
            obstacle_y = self.origin_y + (rows + 0.5) * self.resolution
            self.obstacle_points = np.column_stack((obstacle_x, obstacle_y))
            self.obstacle_tree = cKDTree(self.obstacle_points)

    def world_to_cell(self, x, y):
        column = int(math.floor((x - self.origin_x) / self.resolution))
        row = int(math.floor((y - self.origin_y) / self.resolution))
        return column, row

    def inside(self, x, y):
        return (
            self.origin_x <= x < self.max_x
            and self.origin_y <= y < self.max_y
        )

    def pose_collides(self, x, y, yaw):
        cell_padding = 0.5 * math.sqrt(2.0) * self.resolution
        front = VEHICLE_FRONT + SAFETY_MARGIN + cell_padding
        rear = VEHICLE_REAR + SAFETY_MARGIN + cell_padding
        half_width = VEHICLE_HALF_WIDTH + SAFETY_MARGIN + cell_padding

        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        for local_x in (-rear, front):
            for local_y in (-half_width, half_width):
                corner_x = x + cosine * local_x - sine * local_y
                corner_y = y + sine * local_x + cosine * local_y
                if not self.inside(corner_x, corner_y):
                    return True

        if self.obstacle_tree is None:
            return False

        radius = math.hypot(max(front, rear), half_width)
        indices = self.obstacle_tree.query_ball_point((x, y), radius)
        if not indices:
            return False

        points = self.obstacle_points[indices]
        delta_x = points[:, 0] - x
        delta_y = points[:, 1] - y
        local_x = cosine * delta_x + sine * delta_y
        local_y = -sine * delta_x + cosine * delta_y
        inside_length = (local_x >= -rear) & (local_x <= front)
        inside_width = np.abs(local_y) <= half_width
        return bool(np.any(inside_length & inside_width))

    def trajectory_collides(self, trajectory):
        for x, y, yaw, _direction in trajectory:
            if self.pose_collides(x, y, yaw):
                return True
        return False

    def holonomic_costs(self, goal):
        """2-D Dijkstra distance gives Hybrid A* an obstacle-aware heuristic."""
        costs = np.full((self.height, self.width), np.inf, dtype=float)
        goal_column, goal_row = self.world_to_cell(goal[0], goal[1])
        if not (0 <= goal_column < self.width and 0 <= goal_row < self.height):
            return costs

        blocked = self.data >= OCCUPIED_THRESHOLD
        if UNKNOWN_IS_OCCUPIED:
            blocked |= self.data < 0
        blocked[goal_row, goal_column] = False

        queue = [(0.0, goal_column, goal_row)]
        costs[goal_row, goal_column] = 0.0
        neighbours = (
            (-1, -1, math.sqrt(2.0)),
            (0, -1, 1.0),
            (1, -1, math.sqrt(2.0)),
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (-1, 1, math.sqrt(2.0)),
            (0, 1, 1.0),
            (1, 1, math.sqrt(2.0)),
        )

        while queue:
            current_cost, column, row = heapq.heappop(queue)
            if current_cost > costs[row, column]:
                continue

            for delta_column, delta_row, step_cost in neighbours:
                next_column = column + delta_column
                next_row = row + delta_row
                if not (
                    0 <= next_column < self.width
                    and 0 <= next_row < self.height
                ):
                    continue
                if blocked[next_row, next_column]:
                    continue

                next_cost = current_cost + step_cost * self.resolution
                if next_cost >= costs[next_row, next_column]:
                    continue
                costs[next_row, next_column] = next_cost
                heapq.heappush(
                    queue,
                    (next_cost, next_column, next_row),
                )

        return costs


class ParkingPathPlanner:
    def __init__(self):
        self.state_lock = threading.Lock()
        self.planning_lock = threading.Lock()
        self.free_goals = []
        self.grid_messages = {}
        self.grid_receive_times = {}
        self.last_path_visible = False
        self.last_plan_start = float("-inf")
        self.cached_path = None
        self.cached_goal = None
        self.cached_frame_id = FRAME_ID

        self.path_publisher = rospy.Publisher(
            PATH_TOPIC,
            Path,
            queue_size=1,
            latch=True,
        )
        self.marker_subscriber = rospy.Subscriber(
            FREE_MARKER_TOPIC,
            MarkerArray,
            self.marker_callback,
            queue_size=1,
        )
        self.occupancy_subscribers = []
        for topic in OCC_TOPICS:
            subscriber = rospy.Subscriber(
                topic,
                OccupancyGrid,
                self.occupancy_callback,
                callback_args=topic,
                queue_size=1,
            )
            self.occupancy_subscribers.append(subscriber)

        self.timer = rospy.Timer(
            rospy.Duration(1.0 / PLAN_HZ),
            self.plan_timer,
        )
        rospy.loginfo(
            "parkingPathPlanning: markers=%s occ=%s path=%s",
            FREE_MARKER_TOPIC,
            OCC_TOPICS,
            PATH_TOPIC,
        )

    def marker_callback(self, message):
        goals = []
        for marker in message.markers:
            if marker.action == Marker.DELETEALL:
                goals = []
                continue
            if marker.action == Marker.DELETE:
                continue
            if marker.ns != "parking_free" or marker.type != Marker.SPHERE:
                continue
            goals.append(
                (
                    float(marker.pose.position.x),
                    float(marker.pose.position.y),
                    quaternion_to_yaw(marker.pose.orientation),
                )
            )

        with self.state_lock:
            self.free_goals = goals

    def occupancy_callback(self, message, topic):
        with self.state_lock:
            self.grid_messages[topic] = message
            self.grid_receive_times[topic] = time.monotonic()

    def current_input_snapshot(self):
        with self.state_lock:
            goals = list(self.free_goals)
            now = time.monotonic()

            selected_topic = None
            for topic in OCC_TOPICS:
                if topic not in self.grid_messages:
                    continue
                age = now - self.grid_receive_times[topic]
                if age <= 1.0:
                    selected_topic = topic
                    break

            if selected_topic is None:
                return goals, None, None
            return goals, self.grid_messages[selected_topic], selected_topic

    def plan_timer(self, _event):
        if not self.planning_lock.acquire(False):
            return

        try:
            wall_time = time.monotonic()
            if wall_time - self.last_plan_start < 1.0 / PLAN_HZ:
                return
            self.last_plan_start = wall_time

            goals, grid_message, grid_topic = self.current_input_snapshot()
            if not goals:
                self.clear_cached_path()
                self.publish_empty_path()
                return
            if grid_message is None:
                rospy.logwarn_throttle(
                    2.0,
                    "parkingPathPlanning: waiting for /occ_map",
                )
                self.publish_empty_path()
                return

            goal = min(goals, key=lambda item: math.hypot(item[0], item[1]))
            if self.cached_path is not None and self.goal_is_stable(goal):
                self.publish_path(self.cached_path, self.cached_frame_id)
                rospy.loginfo_throttle(
                    5.0,
                    "parkingPathPlanning: keeping fixed parallel-parking path",
                )
                return

            grid = GridMap(grid_message)
            start_time = time.monotonic()
            result = self.hybrid_a_star(goal, grid, start_time)
            elapsed = time.monotonic() - start_time

            if result is None:
                rospy.logwarn(
                    "parkingPathPlanning: no path in %.2f s using %s",
                    elapsed,
                    grid_topic,
                )
                self.clear_cached_path()
                self.publish_empty_path()
                return

            path, expansions = result
            metrics = self.path_metrics(path, goal)
            rospy.loginfo(
                "parkingPathPlanning: %.2f s, expanded=%d, poses=%d, "
                "forward=%.2f m, reverse=%.2f m, shifts=%s, "
                "goal_error=%.3f m/%.2f deg, "
                "manoeuvre=F/R-right/R-left/F, map=%s",
                elapsed,
                expansions,
                len(path),
                metrics["forward_distance"],
                metrics["reverse_distance"],
                metrics["direction_text"],
                metrics["position_error"],
                math.degrees(metrics["yaw_error"]),
                grid_topic,
            )
            self.cached_path = path
            self.cached_goal = goal
            self.cached_frame_id = grid.frame_id
            self.publish_path(path, grid.frame_id)
        finally:
            self.planning_lock.release()

    def goal_is_stable(self, goal):
        if self.cached_goal is None:
            return False
        position_change = math.hypot(
            goal[0] - self.cached_goal[0],
            goal[1] - self.cached_goal[1],
        )
        yaw_change = abs(normalize_angle(goal[2] - self.cached_goal[2]))
        return (
            position_change < GOAL_REPLAN_DISTANCE
            and yaw_change < GOAL_REPLAN_YAW
        )

    def clear_cached_path(self):
        self.cached_path = None
        self.cached_goal = None

    def hybrid_a_star(self, goal, grid, start_time):
        if grid.pose_collides(0.0, 0.0, 0.0):
            rospy.logwarn("parkingPathPlanning: start pose is occupied")
            return None
        if grid.pose_collides(goal[0], goal[1], goal[2]):
            rospy.logwarn("parkingPathPlanning: goal pose is occupied")
            return None

        heuristic_map = grid.holonomic_costs(goal)
        start = SearchNode(
            0.0,
            0.0,
            0.0,
            0.0,
            None,
            [],
            0.0,
            0,
            0.0,
            0.0,
            APPROACH_FORWARD,
            0.0,
        )
        nodes = [start]
        start_key = self.node_key(start)
        best_cost = {start_key: 0.0}
        closed = set()
        queue = [(self.heuristic(start, goal, grid, heuristic_map), 0)]
        expansions = 0

        while queue and expansions < MAX_EXPANSIONS:
            if time.monotonic() - start_time >= MAX_PLANNING_TIME:
                break

            _priority, node_id = heapq.heappop(queue)
            current = nodes[node_id]
            current_key = self.node_key(current)
            if current_key in closed:
                continue
            closed.add(current_key)
            expansions += 1

            if current.phase == FINAL_PHASE:
                position_error = math.hypot(
                    current.x - goal[0],
                    current.y - goal[1],
                )
                yaw_error = abs(normalize_angle(current.yaw - goal[2]))
                if (
                    current.phase_distance >= PHASE_MIN_DISTANCE[FINAL_PHASE]
                    and position_error <= GOAL_POSITION_TOLERANCE
                    and yaw_error <= GOAL_YAW_TOLERANCE
                ):
                    return self.reconstruct_path(nodes, node_id), expansions

            analytic_path = self.analytic_connection(
                current,
                nodes,
                node_id,
                goal,
                grid,
            )
            if analytic_path is not None:
                metrics = self.path_metrics(analytic_path, goal)
                if (
                    metrics["position_error"] <= GOAL_POSITION_TOLERANCE
                    and metrics["yaw_error"] <= GOAL_YAW_TOLERANCE
                    and metrics["forward_distance"] >= MIN_FORWARD_DISTANCE
                    and metrics["reverse_distance"] >= MIN_REVERSE_DISTANCE
                ):
                    return analytic_path, expansions

            transition_node = self.advance_phase(current, node_id)
            if transition_node is not None:
                self.push_node(
                    transition_node,
                    nodes,
                    best_cost,
                    closed,
                    queue,
                    goal,
                    grid,
                    heuristic_map,
                )

            for steer, direction in motion_commands(current.phase):
                next_node = self.simulate_motion(
                    current,
                    node_id,
                    steer,
                    direction,
                    grid,
                )
                if next_node is None:
                    continue

                self.push_node(
                    next_node,
                    nodes,
                    best_cost,
                    closed,
                    queue,
                    goal,
                    grid,
                    heuristic_map,
                )

        rospy.logwarn(
            "parkingPathPlanning: search stopped after %d expansions",
            expansions,
        )
        return None

    def node_key(self, node):
        return (
            round(node.x / XY_RESOLUTION),
            round(node.y / XY_RESOLUTION),
            round(normalize_angle(node.yaw) / YAW_RESOLUTION),
            node.direction,
            node.mask,
            node.phase,
            round(node.phase_distance / MOTION_LENGTH),
        )

    def push_node(
        self,
        node,
        nodes,
        best_cost,
        closed,
        queue,
        goal,
        grid,
        heuristic_map,
    ):
        key = self.node_key(node)
        if key in closed:
            return
        if node.cost >= best_cost.get(key, float("inf")):
            return

        best_cost[key] = node.cost
        nodes.append(node)
        node_id = len(nodes) - 1
        priority = node.cost + self.heuristic(
            node,
            goal,
            grid,
            heuristic_map,
        )
        heapq.heappush(queue, (priority, node_id))

    def advance_phase(self, current, parent_id):
        if current.phase >= FINAL_PHASE:
            return None
        if current.phase_distance < PHASE_MIN_DISTANCE[current.phase]:
            return None

        return SearchNode(
            current.x,
            current.y,
            current.yaw,
            current.cost + PHASE_CHANGE_COST,
            parent_id,
            [],
            current.steer,
            current.direction,
            current.forward_distance,
            current.reverse_distance,
            current.phase + 1,
            0.0,
        )

    def simulate_motion(self, current, parent_id, steer, direction, grid):
        if (
            current.phase_distance + MOTION_LENGTH
            > PHASE_MAX_DISTANCE[current.phase] + 1e-9
        ):
            return None

        x = current.x
        y = current.y
        yaw = current.yaw
        trajectory = []
        travelled = 0.0

        while travelled < MOTION_LENGTH - 1e-9:
            distance = min(PATH_STEP, MOTION_LENGTH - travelled)
            # Bicycle model: curvature = tan(steer) / wheelbase.
            yaw_change = (
                direction * distance / WHEEL_BASE * math.tan(steer)
            )
            middle_yaw = yaw + 0.5 * yaw_change
            x += direction * distance * math.cos(middle_yaw)
            y += direction * distance * math.sin(middle_yaw)
            yaw = normalize_angle(yaw + yaw_change)
            travelled += distance

            pose = (x, y, yaw, direction)
            if grid.pose_collides(x, y, yaw):
                return None
            trajectory.append(pose)

        cost = current.cost
        distance_cost = travelled if direction == FORWARD else travelled * REVERSE_COST
        cost += distance_cost
        if current.direction != 0 and current.direction != direction:
            cost += DIRECTION_CHANGE_COST
        cost += travelled * STEER_COST * abs(steer) / MAX_STEER
        cost += STEER_CHANGE_COST * abs(steer - current.steer) / MAX_STEER

        forward_distance = current.forward_distance
        reverse_distance = current.reverse_distance
        if direction == FORWARD:
            forward_distance += travelled
        else:
            reverse_distance += travelled

        return SearchNode(
            x,
            y,
            yaw,
            cost,
            parent_id,
            trajectory,
            steer,
            direction,
            forward_distance,
            reverse_distance,
            current.phase,
            current.phase_distance + travelled,
        )

    def analytic_connection(self, current, nodes, node_id, goal, grid):
        if current.phase != FINAL_PHASE:
            return None

        try:
            candidates = rs_curve.calc_all_paths(
                current.x,
                current.y,
                current.yaw,
                goal[0],
                goal[1],
                goal[2],
                MAX_CURVATURE,
                step_size=PATH_STEP,
            )
        except (AssertionError, ValueError, ZeroDivisionError):
            return None

        ranked_candidates = []
        for candidate in candidates:
            # Final correction may move forward only; reversing again would
            # violate the fixed parallel-parking manoeuvre order.
            if any(length < -1e-6 for length in candidate.lengths):
                continue

            final_forward_distance = current.phase_distance + sum(
                abs(length) for length in candidate.lengths
            )
            if final_forward_distance < PHASE_MIN_DISTANCE[FINAL_PHASE]:
                continue

            forward_distance = current.forward_distance
            reverse_distance = current.reverse_distance
            for length in candidate.lengths:
                if length >= 0.0:
                    forward_distance += abs(length)
                else:
                    reverse_distance += abs(length)

            if (
                forward_distance < MIN_FORWARD_DISTANCE
                or reverse_distance < MIN_REVERSE_DISTANCE
            ):
                continue

            candidate_cost = self.reeds_shepp_cost(current, candidate)
            ranked_candidates.append((candidate_cost, candidate))

        ranked_candidates.sort(key=lambda item: item[0])
        for _cost, candidate in ranked_candidates:
            analytic_trajectory = []
            previous_direction = current.direction
            for x, y, yaw, raw_direction in zip(
                candidate.x,
                candidate.y,
                candidate.yaw,
                candidate.directions,
            ):
                direction = FORWARD if raw_direction >= 0 else REVERSE
                if raw_direction == 0 and previous_direction != 0:
                    direction = previous_direction
                previous_direction = direction
                analytic_trajectory.append(
                    (float(x), float(y), normalize_angle(float(yaw)), direction)
                )

            if grid.trajectory_collides(analytic_trajectory):
                continue

            path = self.reconstruct_path(nodes, node_id)
            if analytic_trajectory:
                first = analytic_trajectory[0]
                last = path[-1]
                if math.hypot(first[0] - last[0], first[1] - last[1]) < 1e-6:
                    analytic_trajectory = analytic_trajectory[1:]
            path.extend(analytic_trajectory)
            return path

        return None

    def reeds_shepp_cost(self, current, candidate):
        cost = current.cost
        previous_direction = current.direction
        previous_steer = current.steer

        for length, curve_type in zip(candidate.lengths, candidate.ctypes):
            direction = FORWARD if length >= 0.0 else REVERSE
            distance = abs(length)
            cost += distance if direction == FORWARD else distance * REVERSE_COST
            if previous_direction != 0 and previous_direction != direction:
                cost += DIRECTION_CHANGE_COST

            if curve_type == "L":
                steer = MAX_STEER
            elif curve_type == "R":
                steer = -MAX_STEER
            else:
                steer = 0.0
            cost += distance * STEER_COST * abs(steer) / MAX_STEER
            cost += STEER_CHANGE_COST * abs(steer - previous_steer) / MAX_STEER
            previous_direction = direction
            previous_steer = steer

        return cost

    def heuristic(self, node, goal, grid, heuristic_map):
        straight_distance = math.hypot(node.x - goal[0], node.y - goal[1])
        column, row = grid.world_to_cell(node.x, node.y)
        obstacle_distance = straight_distance
        if 0 <= column < grid.width and 0 <= row < grid.height:
            map_cost = heuristic_map[row, column]
            if math.isfinite(map_cost):
                obstacle_distance = max(straight_distance, map_cost)

        yaw_error = abs(normalize_angle(node.yaw - goal[2]))
        return (
            HEURISTIC_WEIGHT * obstacle_distance
            + YAW_HEURISTIC_COST * yaw_error
        )

    def reconstruct_path(self, nodes, node_id):
        segments = []
        while node_id is not None:
            node = nodes[node_id]
            if node.trajectory:
                segments.append(node.trajectory)
            node_id = node.parent

        path = [(0.0, 0.0, 0.0, 0)]
        for segment in reversed(segments):
            path.extend(segment)
        return path

    def path_metrics(self, path, goal):
        forward_distance = 0.0
        reverse_distance = 0.0
        directions = []

        for index in range(1, len(path)):
            previous = path[index - 1]
            current = path[index]
            distance = math.hypot(
                current[0] - previous[0],
                current[1] - previous[1],
            )
            direction = current[3]
            if direction == FORWARD:
                forward_distance += distance
            elif direction == REVERSE:
                reverse_distance += distance

            if direction in (FORWARD, REVERSE):
                if not directions or directions[-1] != direction:
                    directions.append(direction)

        end = path[-1]
        position_error = math.hypot(end[0] - goal[0], end[1] - goal[1])
        yaw_error = abs(normalize_angle(end[2] - goal[2]))
        direction_text = "-".join(
            "F" if direction == FORWARD else "R"
            for direction in directions
        )
        return {
            "forward_distance": forward_distance,
            "reverse_distance": reverse_distance,
            "position_error": position_error,
            "yaw_error": yaw_error,
            "direction_text": direction_text or "none",
        }

    def publish_empty_path(self):
        message = Path()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = FRAME_ID
        self.path_publisher.publish(message)
        self.last_path_visible = False

    def publish_path(self, path, frame_id):
        message = Path()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = frame_id or FRAME_ID

        for x, y, yaw, _direction in path:
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0
            pose.pose.orientation = yaw_to_quaternion(yaw)
            message.poses.append(pose)

        self.path_publisher.publish(message)
        self.last_path_visible = True


def main():
    rospy.init_node("parking_path_planning")
    ParkingPathPlanner()
    rospy.spin()


if __name__ == "__main__":
    main()
