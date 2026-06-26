"""Spot firefighter controller.

State machine: STAND -> PATROL -> APPROACH -> DROP -> PATROL -> ... -> RETURN -> DONE

On top of the original quasi-static balance controller and walking gait,
this adds:
  - real-time terrain-following (bilinear ElevationGrid sampling via
    ``terrain.py``, with slope-based speed reduction and a clamped
    vertical rate so Spot's body actually follows the ground instead of
    floating or clipping through it),
  - obstacle avoidance around tree trunks using an inflated occupancy
    grid + A* with line-of-sight smoothing (``astar.py``),
  - standoff-point targeting (stop at trunk-radius + clearance, not at
    the tree's raw coordinate),
  - Spot's own camera-based fire detection (independent of the
    supervisor-broadcast coordinates, used as a visual confirmation
    step),
  - a mission timer that sends Spot back to its start position, and
  - file-based multi-robot coordination so Spot and the two Mavic
    drones don't all converge on the same burning tree.

Spot is a Supervisor, so its own position is still taken directly from
its translation field rather than from a dedicated localisation sensor
(legged odometry/GPS noise modelling is out of scope here); that part of
the original design is kept as-is.
"""

import json
import math
import os

from controller import Supervisor

from terrain import TerrainGrid
from astar import OccupancyGrid
import fire_coordination

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

COMMON_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ACTIVE_BLAZES_PATH = os.path.join(COMMON_DIR, 'fire_targets.json')


class Spot(Supervisor):
    NUMBER_OF_JOINTS = 12
    NUMBER_OF_CAMERAS = 5
    PATROL_START_TIME = 8.0
    MISSION_BUDGET = 480.0  # seconds before Spot heads back to base

    # Balance PD gains -- tuned aggressively so corrections actually matter
    ROLL_KP  = 0.45
    ROLL_KD  = 0.06
    PITCH_KP = 0.40
    PITCH_KD = 0.05

    # If tilt exceeds this (radians ~40 deg) we do an emergency brace
    EMERGENCY_THRESHOLD = 0.70
    RECOVERY_TIMEOUT = 4.0  # seconds of continuous bracing before attempting to reset to a standing pose

    # Navigation / terrain-following tuning
    PATROL_SPEED       = 0.18   # m/s, matches the original bounce speed
    ARRIVE_EPS         = 0.30   # m, waypoint arrival tolerance
    ROBOT_HALF_WIDTH   = 0.35   # m, used to inflate obstacles
    SAFETY_MARGIN      = 0.10   # m, extra clearance on top of half-width
    STANDOFF_CLEARANCE = -2.5   # m, stand-off distance beyond trunk radius
    CELL_SIZE          = 0.6    # m, A* grid resolution
    MAX_CLIMB_RATE     = 1.5    # m/s, vertical-velocity clearance control
    SLOPE_SENSITIVITY  = 2.0    # how hard slope throttles forward speed
    MIN_SPEED_FACTOR   = 0.35
    GAIT_OMEGA_BASE    = 2.0 * math.pi * 0.65 
    PLAN_DOMAIN        = (0.0, 30.0, 0.0, 30.0)  # matches the ElevationGrid extent
    SAFE_BOUNDS        = (1.5, 28.5, 1.5, 28.5)  # hard clamp: never step outside this, no matter what
    BOUNDARY_MARGIN    = 1.5    # m, how close to the edge before Spot "notices" and turns back
    BOUNDARY_MARGIN    = 1.5    # m, how close to the edge before Spot "notices" and turns back
    CATASTROPHIC_CLEARANCE = -0.30  # m below local ground → trigger full reset

    STATE_STAND    = "STAND"
    STATE_PATROL   = "PATROL"
    STATE_APPROACH = "APPROACH"
    STATE_DROP     = "DROP"
    STATE_RETURN   = "RETURN"
    STATE_DONE     = "DONE"

    def __init__(self):
        Supervisor.__init__(self)
        self.time_step = int(self.getBasicTimeStep())

        self.keyboard = self.getKeyboard()
        self.keyboard.enable(10 * self.time_step)
        self.water_to_drop = 0

        motor_list = [
            "front left shoulder abduction motor",  "front left shoulder rotation motor",  "front left elbow motor",
            "front right shoulder abduction motor", "front right shoulder rotation motor", "front right elbow motor",
            "rear left shoulder abduction motor",   "rear left shoulder rotation motor",   "rear left elbow motor",
            "rear right shoulder abduction motor",  "rear right shoulder rotation motor",  "rear right elbow motor",
        ]
        self.motors = [self.getDevice(n) for n in motor_list]

        # Motor limits
        self.motor_min = [m.getMinPosition() for m in self.motors]
        self.motor_max = [m.getMaxPosition() for m in self.motors]

        # === FOOT SENSORS (official Spot names are different) ===
        self.foot_sensors = []
        possible_foot_sensors = [
            "front left foot sensor", "front right foot sensor",
            "rear left foot sensor",  "rear right foot sensor"
        ]
        for name in possible_foot_sensors:
            sensor = self.getDevice(name)
            if sensor:
                sensor.enable(self.time_step)
                self.foot_sensors.append(sensor)
                print(f"✓ Found foot sensor: {name}")
        if not self.foot_sensors:
            print("⚠ No foot sensors found - using fallback (4 feet assumed)")

        # IMU and Gyro
        self.imu = self.getDevice("inertial unit")
        if self.imu: self.imu.enable(self.time_step)
        self.gyro = self.getDevice("gyro")
        if self.gyro: self.gyro.enable(self.time_step)

        # Cameras
        self.cameras = {}
        for cam_name in ["left head camera", "right head camera",
                         "left flank camera", "right flank camera", "rear camera"]:
            cam = self.getDevice(cam_name)
            if cam:
                cam.enable(4 * self.time_step)
                self.cameras[cam_name] = cam

        self.supervisor_node = self.getSelf()
        self.position_field  = self.supervisor_node.getField("translation")

        # === Initialize all variables used later ===
        self.movement_sign     = 1.0
        self.previous_log_time = -1.0
        self.patrol_started    = False
        self.prev_roll         = 0.0
        self.prev_pitch        = 0.0
        self.gait_phase        = 0.0

        self.state            = None
        self.terrain          = None
        self.obstacles        = []
        self.path             = []
        self.path_index       = 0
        self.claimed_fire     = None
        self.last_target_check = -10.0
        self.drop_start_time  = None
        self.home_xy          = (0.0, 0.0)
        self.mission_start    = 0.0
        self.emergency_since  = None
        self.last_brace_log   = -10.0
        self.last_boundary_log = -10.0

        # Strong initial standing pose
        standing_pose = [-0.18, 0.00, 1.25] * 4
        for i, pos in enumerate(standing_pose):
            self.set_motor(i, pos)

        print("You can throw water from Spot robot with your computer keyboard by pressing 'D'.") 

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def clamp_motor(self, idx, value):
        lo = self.motor_min[idx] if self.motor_min[idx] != 0.0 else -1.5
        hi = self.motor_max[idx] if self.motor_max[idx] != 0.0 else  1.5
        return max(lo, min(hi, value))

    def set_motor(self, idx, value):
        self.motors[idx].setPosition(self.clamp_motor(idx, value))

    def robotStep(self):
        self.step(self.time_step)
        # Forcibly hold the body level/upright through the scripted
        # lie-down/stand-up animation. That animation is a blind
        # kinematic joint sequence with no balance feedback, so on its
        # own it can topple Spot mid-transition no matter what rotation
        # it started in. This is what actually stops the falling --
        # the one-time rotation reset before the sequence wasn't enough.
        rot_field = self.supervisor_node.getField('rotation')
        current = rot_field.getSFRotation()
        if current != self.SAFE_SPAWN_ROTATION:
            rot_field.setSFRotation(self.SAFE_SPAWN_ROTATION)
        key = self.keyboard.getKey()
        if key == ord('D'):
            self.water_to_drop += 1
        elif self.water_to_drop > 0:
            self.setCustomData(str(self.water_to_drop))
            self.water_to_drop = 0
        else:
            self.setCustomData("0")

    # ------------------------------------------------------------------
    # IMU reading
    # ------------------------------------------------------------------
    def get_imu(self):
        if not self.imu:
            return 0.0, 0.0, 0.0, 0.0
        roll, pitch, _ = self.imu.getRollPitchYaw()
        if self.gyro:
            gx, gy, _ = self.gyro.getValues()
            roll_rate, pitch_rate = gx, gy
        else:
            dt = self.time_step / 1000.0
            roll_rate  = (roll  - self.prev_roll)  / dt
            pitch_rate = (pitch - self.prev_pitch) / dt
        self.prev_roll  = roll
        self.prev_pitch = pitch
        return roll, pitch, roll_rate, pitch_rate

    # ------------------------------------------------------------------
    # Balance corrections
    # ------------------------------------------------------------------
    def compute_corrections(self):
        roll, pitch, roll_rate, pitch_rate = self.get_imu()
        # Negated: a tiny initial tilt was exploding into 40-70 degrees
        # within about a second while standing still doing nothing but
        # this correction -- the signature of the correction pushing
        # the same direction as the tilt instead of opposing it.
        roll_c  = -(self.ROLL_KP  * roll  + self.ROLL_KD  * roll_rate)
        pitch_c = -(self.PITCH_KP * pitch + self.PITCH_KD * pitch_rate)
        return roll, pitch, roll_c, pitch_c

    def is_emergency(self, roll, pitch):
        return abs(roll) > self.EMERGENCY_THRESHOLD or abs(pitch) > self.EMERGENCY_THRESHOLD

    # ------------------------------------------------------------------
    # Standing still -- balance only, no stride
    # ------------------------------------------------------------------
    def apply_balance_standing(self, roll_c, pitch_c):
        x, y, _ = self.position_field.getSFVec3f()

        slope_mag = 0.0
        if self.terrain and self.terrain.ok and hasattr(self.terrain, 'slope_at'):
            sx, sy = self.terrain.slope_at(x, y)
            slope_mag = math.hypot(sx, sy)

        stance_width = 0.28 + min(slope_mag * 0.5, 0.18)
        knee_bend    = 1.38 + min(slope_mag * 0.25, 0.12)

        base = [
            [-stance_width, 0.00, knee_bend],
            [ stance_width, 0.00, knee_bend],
            [-stance_width, 0.00, knee_bend],
            [ stance_width, 0.00, knee_bend],
        ]

        roll_abd_sign   = [-1,  1, -1,  1]
        roll_elbow_sign = [ 1, -1,  1, -1]
        pitch_rot_sign  = [-1, -1,  1,  1]
        pitch_elbow_sign= [ 1,  1, -1, -1]

        gain = 0.85   # more gentle corrections

        for leg in range(4):
            b = leg * 3
            abd   = base[leg][0] + roll_abd_sign[leg]   * roll_c * gain
            rot   = base[leg][1] + pitch_rot_sign[leg]  * pitch_c * gain * 0.5
            elbow = base[leg][2] + roll_elbow_sign[leg] * roll_c * gain * 0.5 \
                                 + pitch_elbow_sign[leg] * pitch_c * gain * 0.5

            self.set_motor(b,     abd)
            self.set_motor(b + 1, rot)
            self.set_motor(b + 2, elbow)

    def emergency_brace(self, roll, pitch):
        t = self.getTime()
        if t - self.last_brace_log > 0.8:
            print(f"Spot: LARGE TILT (roll={math.degrees(roll):.1f}° pitch={math.degrees(pitch):.1f}°) — recovering")
            self.last_brace_log = t

        # Very stable low-wide recovery pose
        pose = [-0.25, -0.70, 1.45] * 4
        for i, v in enumerate(pose):
            self.set_motor(i, v)

    # ------------------------------------------------------------------
    # Minimal Movement Gait - Almost always on 4 legs
    # ------------------------------------------------------------------
    def _animate_gait(self, speed_factor, roll_c, pitch_c):
        dt = self.time_step / 1000.0
        self.gait_phase += self.GAIT_OMEGA_BASE * max(speed_factor * 0.4, 0.0) * dt
        cycle = self.gait_phase

        leg_phase = [cycle, cycle + 0.5*math.pi, cycle + math.pi, cycle + 1.5*math.pi]

        for leg in range(4):
            phase = leg_phase[leg]
            swing = math.sin(phase)
            lift = max(0.0, math.sin(phase + math.pi/2)) * 0.20

            b = leg * 3
            abd = [-0.28, 0.28, -0.26, 0.26][leg] + roll_c * 0.3
            rot = -0.42 + 0.16 * swing + pitch_c * 0.3
            elbow = 1.48 - 0.32 * lift + roll_c * 0.2 * (1 if leg % 2 == 0 else -1)

            self.set_motor(b, abd)
            self.set_motor(b + 1, rot)
            self.set_motor(b + 2, elbow)

    # ------------------------------------------------------------------
    # Terrain-following movement primitive
    # ------------------------------------------------------------------
    def _move_toward(self, tx, ty, speed, roll_c, pitch_c):
        """Advance one tick toward (tx, ty), following the terrain height
        and throttling speed on slopes. Returns True once within
        ARRIVE_EPS of the target.

        Before doing that, it perceives whether it's close to the land
        boundary -- if so, it ignores (tx, ty) for this tick and instead
        steers back toward the interior of the map, rather than only
        relying on the hard SAFE_BOUNDS clamp at the very end."""
        x, y, z = self.position_field.getSFVec3f()
        x_min, x_max, y_min, y_max = self.SAFE_BOUNDS

        near_edge = (x - x_min < self.BOUNDARY_MARGIN or x_max - x < self.BOUNDARY_MARGIN or
                     y - y_min < self.BOUNDARY_MARGIN or y_max - y < self.BOUNDARY_MARGIN)

        if near_edge:
            if self.getTime() - self.last_boundary_log > 2.0:
                print("[SPOT] Perceiving land boundary near ({:.1f}, {:.1f}); "
                      "changing direction back toward the forest.".format(x, y))
                self.last_boundary_log = self.getTime()
            if self.state == self.STATE_PATROL:
                self.movement_sign *= -1.0
            cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
            heading = math.atan2(cy - y, cx - x)
            dist = math.hypot(cx - x, cy - y)
        else:
            dx, dy = tx - x, ty - y
            dist = math.hypot(dx, dy)
            if dist < self.ARRIVE_EPS:
                # Snap to a proper symmetric 4-legged standing pose
                # rather than freezing the trot gait wherever its cycle
                # happened to land -- a frozen mid-stride trot has two
                # legs lifted, which is exactly what topples Spot.
                self.apply_balance_standing(roll_c, pitch_c)
                return True
            heading = math.atan2(dy, dx)

        slope_x, slope_y = self.terrain.slope_at(x, y) if self.terrain and self.terrain.ok else (0.0, 0.0)
        slope_mag = math.hypot(slope_x, slope_y)
        speed_factor = max(self.MIN_SPEED_FACTOR, 1.0 - self.SLOPE_SENSITIVITY * slope_mag)

        dt = self.time_step / 1000.0
        step_dist = min(speed * speed_factor * dt, dist)
        new_x = x + math.cos(heading) * step_dist
        new_y = y + math.sin(heading) * step_dist

        # Hard safety clamp: whatever any planner/target computed, never
        # actually step outside the known-safe area of the terrain.
        new_x = min(max(new_x, x_min), x_max)
        new_y = min(max(new_y, y_min), y_max)

        if self.terrain and self.terrain.ok:
            target_z = self.terrain.height_at(new_x, new_y)
            max_dz = self.MAX_CLIMB_RATE * dt
            new_z = z + max(-max_dz, min(max_dz, target_z - z))
        else:
            new_z = z

        self.position_field.setSFVec3f([new_x, new_y, new_z])
        self._animate_gait(speed_factor, roll_c, pitch_c)
        return False

    # ------------------------------------------------------------------
    # Scene-tree introspection (Spot is a Supervisor, so it can do this
    # itself instead of needing a dedicated obstacle sensor)
    # ------------------------------------------------------------------
    def _collect_tree_obstacles(self):
        obstacles = []
        try:
            root_children = self.getRoot().getField('children')
            for i in range(root_children.getCount()):
                node = root_children.getMFNode(i)
                name_field = node.getField('name')
                if name_field is None or name_field.getSFString() != 'uneven forest':
                    continue
                forest_children = node.getField('children')
                for j in range(forest_children.getCount()):
                    child = forest_children.getMFNode(j)
                    if child.getTypeName() != 'Sassafras':
                        continue
                    tx, ty, _ = child.getField('translation').getSFVec3f()
                    size = child.getField('size').getSFFloat()
                    trunk_radius = 0.4 * (size / 10.0)  # matches Sassafras.proto's boundingObject cylinder
                    obstacles.append((tx, ty, trunk_radius))
                break
        except Exception as exc:
            print("[SPOT] could not enumerate trees for obstacle avoidance: {}".format(exc))
        return obstacles

    def _tree_radius_near(self, bx, by, tol=0.6):
        best, best_d = None, tol
        for (tx, ty, r) in self.obstacles:
            d = math.hypot(tx - bx, ty - by)
            if d < best_d:
                best_d, best = d, r
        return best if best is not None else 0.5

    def _standoff_point(self, cur_x, cur_y, tx, ty, tree_radius):
        vx, vy = cur_x - tx, cur_y - ty
        norm = math.hypot(vx, vy)
        if norm < 1e-6:
            vx, vy, norm = 1.0, 0.0, 1.0
        vx, vy = vx / norm, vy / norm
        offset = tree_radius + self.STANDOFF_CLEARANCE
        return tx + vx * offset, ty + vy * offset

    def _plan_path(self, start, goal):
        x_min, x_max, y_min, y_max = self.PLAN_DOMAIN
        grid = OccupancyGrid(x_min, x_max, y_min, y_max, cell_size=self.CELL_SIZE)
        for (tx, ty, r) in self.obstacles:
            grid.add_obstacle(tx, ty, r + self.ROBOT_HALF_WIDTH + self.SAFETY_MARGIN)
        path = grid.astar(start, goal)
        if path is None:
            return [start, goal]
        return path

    # ------------------------------------------------------------------
    # Own-camera fire detection (independent of the supervisor broadcast)
    # ------------------------------------------------------------------
    def _detect_fire_with_camera(self):
        if cv2 is None or np is None:
            return False
        cam = self.cameras.get("left head camera") or self.cameras.get("right head camera")
        if cam is None:
            return False
        w, h = cam.getWidth(), cam.getHeight()
        raw = cam.getImage()
        if raw is None:
            return False
        img = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
        hsv = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2HSV)
        flame_lower = np.array([0, 90, 120])
        flame_upper = np.array([35, 255, 255])
        mask = cv2.inRange(hsv, flame_lower, flame_upper)
        ratio = cv2.countNonZero(mask) / float(w * h) * 100.0
        detected = ratio > 0.5
        if detected:
            print("[DETECT] Spot: flame visually confirmed at standoff point ({:.2f}% of frame)".format(ratio))
        else:
            print("[DETECT] Spot: no flame visually confirmed at standoff point; "
                  "proceeding on supervisor fire data.")
        return detected

    # ------------------------------------------------------------------
    # Fire-target fetching / claiming
    # ------------------------------------------------------------------
    def _fetch_active_blazes(self):
        try:
            with open(ACTIVE_BLAZES_PATH, 'r') as f:
                data = json.load(f)
        except (OSError, ValueError):
            return []
        if not isinstance(data, list):
            return []
        return [(p[0], p[1]) for p in data if isinstance(p, (list, tuple)) and len(p) >= 2]

    def _update_fire_targeting(self, t):
        if t - self.last_target_check < 1.0:
            return
        self.last_target_check = t
        blazes = self._fetch_active_blazes()
        if not blazes:
            return
        x, y, _ = self.position_field.getSFVec3f()
        name = self.getName()
        candidates = sorted(blazes, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
        for bx, by in candidates:
            if not fire_coordination.claim((bx, by), name, t):
                continue
            tree_radius = self._tree_radius_near(bx, by)
            standoff = self._standoff_point(x, y, bx, by, tree_radius)
            path = self._plan_path((x, y), standoff)
            self.claimed_fire = (bx, by)
            self.path = path
            self.path_index = 1 if len(path) > 1 else 0
            self._set_state(self.STATE_APPROACH)
            print("[SPOT] Heading to fire at ({:.1f}, {:.1f}); standoff distance {:.2f} m".format(
                bx, by, tree_radius + self.STANDOFF_CLEARANCE))
            return

    # ------------------------------------------------------------------
    # FSM
    # ------------------------------------------------------------------
    def _set_state(self, new_state):
        old = self.state
        self.state = new_state
        print("[STATE] Spot: {} -> {}".format(old, new_state))
        if new_state == self.STATE_DROP:
            self.drop_start_time = None

    def _patrol_step(self, roll_c, pitch_c):
        _, y, _ = self.position_field.getSFVec3f()
        target_x = 24.0 if self.movement_sign > 0 else 6.0
        arrived = self._move_toward(target_x, y, self.PATROL_SPEED, roll_c, pitch_c)
        if arrived:
            self.movement_sign *= -1.0

    def _approach_step(self, roll_c, pitch_c):
        if self.path_index >= len(self.path):
            self._detect_fire_with_camera()
            self._set_state(self.STATE_DROP)
            return
        tx, ty = self.path[self.path_index]
        arrived = self._move_toward(tx, ty, self.PATROL_SPEED, roll_c, pitch_c)
        if arrived:
            self.path_index += 1

    def _drop_step(self, t):
        if self.drop_start_time is None:
            self.drop_start_time = t
            self.water_to_drop = 6
            print("[SPOT] Dropping water on fire at {}".format(self.claimed_fire))
        if t - self.drop_start_time > 2.0:
            if self.claimed_fire:
                fire_coordination.release(self.claimed_fire, self.getName())
            self.claimed_fire = None
            self.path = []
            self._set_state(self.STATE_PATROL)

    def _begin_return(self):
        if self.claimed_fire:
            fire_coordination.release(self.claimed_fire, self.getName())
            self.claimed_fire = None
        x, y, _ = self.position_field.getSFVec3f()
        self.path = self._plan_path((x, y), self.home_xy)
        self.path_index = 1 if len(self.path) > 1 else 0
        self._set_state(self.STATE_RETURN)
        print("[SPOT] Mission budget of {:.0f}s reached -- returning to base.".format(self.MISSION_BUDGET))

    def _return_step(self, roll_c, pitch_c):
        if self.path_index >= len(self.path):
            print("[SPOT] Back at base; turning around to head back into the forest area.")
            self.mission_start = self.getTime()
            self._set_state(self.STATE_PATROL)
            return
        tx, ty = self.path[self.path_index]
        arrived = self._move_toward(tx, ty, self.PATROL_SPEED, roll_c, pitch_c)
        if arrived:
            self.path_index += 1

    # ------------------------------------------------------------------
    # Startup sequence
    # ------------------------------------------------------------------
    def movementDecomposition(self, target, duration):
        # Gradual linear interpolation over the full duration, not an
        # instant jump to the final target -- letting every joint snap
        # to target in one tick (even with the motor's own velocity
        # limit) produced a far more violent stand-up motion than this
        # slow, controlled transition, and that's what was kicking Spot
        # over right after standing.
        n = max(1, int(duration * 1000 / self.time_step))
        cur = [self.motors[i].getTargetPosition() for i in range(self.NUMBER_OF_JOINTS)]
        delta = [(target[i] - cur[i]) / n for i in range(self.NUMBER_OF_JOINTS)]
        for _ in range(n):
            for j in range(self.NUMBER_OF_JOINTS):
                cur[j] += delta[j]
                self.set_motor(j, cur[j])
            self.robotStep()

    def lieDown(self, duration):
        self.movementDecomposition(
            [-0.40, -0.99, 1.59,  0.40, -0.99, 1.59,
             -0.40, -0.99, 1.59,  0.40, -0.99, 1.59], duration)

    def standUp(self, duration):
        self.movementDecomposition(
            [-0.20, 0.00, 1.30,  0.20, 0.00, 1.30,
             -0.20, 0.00, 1.30,  0.20, 0.00, 1.30], duration)
        
    # ------------------------------------------------------------------
    # Spawn pose. Translation kept at the verified-good spot. Rotation
    # reverted to upright: the previous tilted value tripped the
    # emergency-tilt check on every tick, which meant the main loop
    # never reached PATROL/_patrol_step at all -- it just kept retrying
    # lieDown/standUp into that same tilted pose forever (the "bobbing
    # up and down" with no walking).
    SAFE_SPAWN_TRANSLATION = [6.06, 3.09, 16.7]
    SAFE_SPAWN_ROTATION = [0, 0, 1, 0]

    def _capture_standing_reference(self):
        """Record normal standing height above ground"""
        if not (self.terrain and self.terrain.ok):
            self.standing_clearance = 0.55
            return
        x, y, z = self.position_field.getSFVec3f()
        ground = self.terrain.height_at(x, y)
        self.standing_clearance = max(z - ground, 0.4)
        print(f"[SPOT] Standing reference clearance: {self.standing_clearance:.3f} m above local ground.")


    def run(self):
        self.position_field.setSFVec3f(self.SAFE_SPAWN_TRANSLATION)
        self.supervisor_node.getField('rotation').setSFRotation(self.SAFE_SPAWN_ROTATION)
        self.supervisor_node.resetPhysics()

        # === STABLE QUADRUPED INITIAL POSE ===
        stable_pose = [-0.32, 0.0, 1.42,  0.32, 0.0, 1.42,
                       -0.30, 0.0, 1.42,  0.30, 0.0, 1.42]
        for i, pos in enumerate(stable_pose):
            self.set_motor(i, pos)

        # Let physics settle
        for _ in range(10):
            self.step(self.time_step)

        self.terrain = TerrainGrid(self)
        self.obstacles = self._collect_tree_obstacles()
        self._capture_standing_reference()

        home_x, home_y, _ = self.position_field.getSFVec3f()
        self.home_xy = (home_x, home_y)
        self.mission_start = self.getTime()
        self._set_state(self.STATE_STAND)

        print("Spot in stable quadruped stance. Balance active. Patrol starts at t={:.0f}s.".format(
            self.PATROL_START_TIME))

        while self.step(self.time_step) != -1:
            t = self.getTime()
            x, y, z = self.position_field.getSFVec3f()

            ground_z = self.terrain.height_at(x, y) if self.terrain and self.terrain.ok else z
            clearance = z - ground_z

            if clearance < self.CATASTROPHIC_CLEARANCE:
                print(f"[SPOT] Catastrophic fall detected (clearance {clearance:.2f}m) - Resetting")
                self.position_field.setSFVec3f(self.SAFE_SPAWN_TRANSLATION)
                self.supervisor_node.getField('rotation').setSFRotation(self.SAFE_SPAWN_ROTATION)
                self.supervisor_node.resetPhysics()
                for i, pos in enumerate(stable_pose):
                    self.set_motor(i, pos)
                continue

            roll, pitch, roll_c, pitch_c = self.compute_corrections()

            # Keyboard water drop
            key = self.keyboard.getKey()
            if key == ord('D'):
                self.water_to_drop += 1
            if self.water_to_drop > 0:
                self.setCustomData(str(self.water_to_drop))
                self.water_to_drop = 0
            else:
                self.setCustomData("0")

            if self.is_emergency(roll, pitch):
                self.emergency_brace(roll, pitch)
                if self.emergency_since is None:
                    self.emergency_since = t
                elif t - self.emergency_since > self.RECOVERY_TIMEOUT:
                    print("[SPOT] Prolonged tilt → full reset")
                    self.position_field.setSFVec3f(self.SAFE_SPAWN_TRANSLATION)
                    self.supervisor_node.getField('rotation').setSFRotation(self.SAFE_SPAWN_ROTATION)
                    self.supervisor_node.resetPhysics()
                    for i, pos in enumerate(stable_pose):
                        self.set_motor(i, pos)
                    self._capture_standing_reference()
                    self.emergency_since = None
                continue

            self.emergency_since = None

            # FSM
            if self.state == self.STATE_STAND:
                self.apply_balance_standing(roll_c, pitch_c)
                if t >= self.PATROL_START_TIME:
                    self._set_state(self.STATE_PATROL)

            elif self.state == self.STATE_PATROL:
                self._update_fire_targeting(t)
                if self.state == self.STATE_PATROL:
                    self._patrol_step(roll_c, pitch_c)

            elif self.state == self.STATE_APPROACH:
                self._approach_step(roll_c, pitch_c)

            elif self.state == self.STATE_DROP:
                self.apply_balance_standing(roll_c, pitch_c)
                self._drop_step(t)

            elif self.state == self.STATE_RETURN:
                self._return_step(roll_c, pitch_c)

            # Logging
            if t - self.previous_log_time >= 1.5:
                print(f"[SPOT] x={x:.2f} y={y:.2f} z={z:.2f} | clearance={clearance:.3f}m | state={self.state} | roll={math.degrees(roll):.1f}° pitch={math.degrees(pitch):.1f}°")
                self.previous_log_time = t
                
robot = Spot()
robot.run()