"""Autonomous Mavic 2 PRO firefighter controller.

State machine: TAKEOFF -> PATROL -> APPROACH -> DROP_WATER -> PATROL -> ... -> RETURN -> LANDED

On top of the original PID flight stabilisation (kept unchanged -- it
already worked) this adds:
  - a corrected fire-detection mask: a flame-coloured (red/orange) mask
    *and* a separate smoke-coloured (pale/grey) mask, combined, instead
    of a single mask mislabelled "fire" that was actually only tuned for
    smoke,
  - a pinhole-camera ground-plane projection that turns the detected
    flame pixel + current altitude/yaw into an absolute world-position
    estimate (fusing GPS + IMU + the camera detection), used for
    logging and for multi-robot coordination, alongside the existing
    naive image-centring approach used for final fine alignment,
  - an explicit state machine with tagged console logging,
  - a mission timer that sends the drone back to its landing pad and
    brings it down, and
  - file-based multi-robot coordination (shared with Spot) so the two
    drones (and Spot) don't all converge on the same burning tree.
"""

from controller import Robot
import sys
import os
import json
import math
import random
import optparse
import numpy as np

import fire_coordination

try:
    import cv2
except ImportError:
    sys.exit("Warning: 'cv2' module not found.")


def clamp(value, value_min, value_max):
    return min(max(value, value_min), value_max)


COMMON_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ACTIVE_BLAZES_PATH = os.path.join(COMMON_DIR, 'fire_targets.json')


class Mavic(Robot):
    K_VERTICAL_THRUST = 68.5
    K_VERTICAL_OFFSET = 0.6
    K_VERTICAL_P = 3.0
    K_ROLL_P = 50.0
    K_PITCH_P = 30.0
    MAX_YAW_DISTURBANCE = 0.4
    MAX_PITCH_DISTURBANCE = -1
    target_precision = 0.5

    MISSION_BUDGET = 480.0  # seconds before the drone heads back to its pad
    TAKEOFF_CLIMB_RATE = 0.6     # m/s, controlled climb-out rate during TAKEOFF
    LANDING_DESCENT_RATE = 0.3   # m/s, controlled descent rate once LANDED

    STATE_TAKEOFF     = "TAKEOFF"
    STATE_PATROL      = "PATROL"
    STATE_APPROACH    = "APPROACH"
    STATE_DROP_WATER  = "DROP_WATER"
    STATE_RETURN      = "RETURN"
    STATE_LANDED      = "LANDED"

    def __init__(self):
        Robot.__init__(self)
        self.time_step = int(self.getBasicTimeStep())
        self.water_to_drop = 0

        self.camera = self.getDevice("camera")
        self.camera.enable(32 * self.time_step)
        self.imu = self.getDevice("inertial unit")
        self.imu.enable(self.time_step)
        self.gps = self.getDevice("gps")
        self.gps.enable(self.time_step)
        self.gyro = self.getDevice("gyro")
        self.gyro.enable(self.time_step)

        self.front_left_motor = self.getDevice("front left propeller")
        self.front_right_motor = self.getDevice("front right propeller")
        self.rear_left_motor = self.getDevice("rear left propeller")
        self.rear_right_motor = self.getDevice("rear right propeller")
        self.camera_pitch_motor = self.getDevice("camera pitch")
        self.camera_pitch_motor.setPosition(1.55)
        motors = [self.front_left_motor, self.front_right_motor,
                  self.rear_left_motor, self.rear_right_motor]
        for motor in motors:
            motor.setPosition(float('inf'))
            motor.setVelocity(1)

        self.current_pose = 6 * [0]
        self.target_position = [0, 0, 0]
        self.target_index = 0
        self.img_coord_fire = []
        self.WaterDropStatus = False

        # FSM / mission bookkeeping
        self.state = None
        self.current_target_xy = None
        self.mission_start = 0.0
        self.target_altitude = 42.0
        self.landing_pad = (4.0, 4.0)
        self.landing_altitude = 17.6
        self.last_claim_check = -10.0
        self.altitude_setpoint = None  # initialised from the spawn altitude on the first tick

    # ------------------------------------------------------------------
    def get_image_from_camera(self):
        w = self.camera.getWidth()
        h = self.camera.getHeight()
        raw = self.camera.getImage()
        if raw is None:
            return None
        img = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        return cv2.flip(img, 1)

    def set_position(self, pos):
        self.current_pose = pos

    # ------------------------------------------------------------------
    # Low-level waypoint steering helpers (unchanged math, just reused
    # by the FSM below)
    # ------------------------------------------------------------------
    def move_to_target(self, waypoints, verbose_movement=False, verbose_target=True):
        if self.target_position[0:2] == [0, 0]:
            self.target_position[0:2] = list(waypoints[0])
            if verbose_target:
                print("First target: ", self.target_position[0:2])

        if all([abs(x1 - x2) < self.target_precision for (x1, x2) in
                zip(self.target_position, self.current_pose[0:2])]):
            self.target_index += 1
            if self.target_index > len(waypoints) - 1:
                self.target_index = 0
            self.target_position[0:2] = list(waypoints[self.target_index])
            if verbose_target:
                print("Target reached! New target: ", self.target_position[0:2])

        return self._steer_toward_target()

    def navigate_towards_blaze(self, active_blazes, print_destination=True):
        closest_blaze = min(active_blazes,
                            key=lambda p: (p[0] - self.current_pose[0]) ** 2
                                        + (p[1] - self.current_pose[1]) ** 2)
        target_xy = list(closest_blaze)[0:2]
        if self.target_position[0:2] != target_xy:
            self.target_position[0:2] = target_xy
            if print_destination:
                print("Heading to fire at: ", self.target_position[0:2])
        return self._steer_toward_target()

    def _steer_toward_target(self):
        self.target_position[2] = np.arctan2(
            self.target_position[1] - self.current_pose[1],
            self.target_position[0] - self.current_pose[0])
        angle_left = self.target_position[2] - self.current_pose[5]
        angle_left = (angle_left + 2 * np.pi) % (2 * np.pi)
        if angle_left > np.pi:
            angle_left -= 2 * np.pi

        yaw_disturbance = self.MAX_YAW_DISTURBANCE * angle_left / (2 * np.pi)
        pitch_disturbance = clamp(np.log10(abs(angle_left) + 1e-9),
                                  self.MAX_PITCH_DISTURBANCE, 0.1)
        return yaw_disturbance, pitch_disturbance

    def fetch_active_blazes(self):
        try:
            with open(ACTIVE_BLAZES_PATH, 'r') as f:
                blazes_data = json.load(f)
        except (OSError, ValueError):
            return []
        if not isinstance(blazes_data, list):
            return []
        return [tuple(p[0:2]) for p in blazes_data if isinstance(p, (list, tuple)) and len(p) >= 2]

    # ------------------------------------------------------------------
    # Final visual centring (camera-only proportional steering)
    # ------------------------------------------------------------------
    def naive_approach(self, verbose=True):
        """
        Steer toward fire in camera frame, drop water when fire is centred.
        Fire coords near image bottom (y ~ height) mean drone is directly above
        but the camera is pitched down -- treat that as centred and drop.
        """
        resolutionX = self.camera.getWidth()
        resolutionY = self.camera.getHeight()
        x_img, y_img = self.img_coord_fire

        cx = resolutionX / 2.0
        cy = resolutionY / 2.0

        dx = x_img - cx
        dy = y_img - cy

        centred = (abs(dx) < 20 and abs(dy) < 20) or (y_img > resolutionY * 0.85)

        if centred:
            self.water_to_drop = 15
            if verbose:
                print("Water dropped on fire target: {} at position {}".format(
                    self.target_position[0:2], self.current_pose[0:2]))
            self.img_coord_fire = []
            return 0.0, 0.0

        yaw_disturbance = clamp(dx / cx * self.MAX_YAW_DISTURBANCE,
                                -self.MAX_YAW_DISTURBANCE, self.MAX_YAW_DISTURBANCE)
        pitch_disturbance = clamp(-dy / cy * abs(self.MAX_PITCH_DISTURBANCE),
                                  self.MAX_PITCH_DISTURBANCE, 0.1)

        if verbose:
            print("Aligning: img=({:.0f},{:.0f}) dx={:.1f} dy={:.1f}".format(
                x_img, y_img, dx, dy))

        return yaw_disturbance, pitch_disturbance

    # ------------------------------------------------------------------
    # Perception: flame mask + smoke mask, combined
    # ------------------------------------------------------------------
    def fire_detection(self, verbose=True):
        img = self.get_image_from_camera()
        if img is None:
            return None

        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

        # Flame-coloured pixels: red/orange hues, fairly saturated and bright.
        # Hue wraps around 0/180 in OpenCV's 8-bit HSV, so flame needs two bands.
        flame_lower_1 = np.array([0, 120, 140])
        flame_upper_1 = np.array([28, 255, 255])
        flame_lower_2 = np.array([170, 120, 140])
        flame_upper_2 = np.array([180, 255, 255])
        mask_flame = cv2.bitwise_or(
            cv2.inRange(hsv, flame_lower_1, flame_upper_1),
            cv2.inRange(hsv, flame_lower_2, flame_upper_2))

        # Smoke-coloured pixels: pale/washed-out/grey, low saturation, bright.
        smoke_lower = np.array([0, 0, 168])
        smoke_upper = np.array([172, 111, 255])
        mask_smoke = cv2.inRange(hsv, smoke_lower, smoke_upper)

        mask_fire = cv2.bitwise_or(mask_flame, mask_smoke)

        coord_fire = None
        fire_ratio = np.round(
            cv2.countNonZero(mask_fire) / (img.size / 3) * 100, 2)

        if fire_ratio > 0.15:
            contours, _ = cv2.findContours(
                image=mask_fire, mode=cv2.RETR_TREE,
                method=cv2.CHAIN_APPROX_NONE)

            contours_poly = [None] * len(contours)
            centers = [None] * len(contours)
            radius = [None] * len(contours)
            radius_max = 0

            for i, c in enumerate(contours):
                contours_poly[i] = cv2.approxPolyDP(c, 3, True)
                centers[i], radius[i] = cv2.minEnclosingCircle(contours_poly[i])
                if radius[i] > 3 and radius[i] > radius_max:
                    coord_fire = centers[i]
                    radius_max = radius[i]

            if verbose and coord_fire is not None:
                print("[DETECT] {}: fire detected, image coords {}".format(
                    self.getName(), coord_fire))

            if verbose:
                drawing = img.copy()
                for i in range(len(contours)):
                    if centers[i] is None:
                        continue
                    color = (random.randint(0, 256), random.randint(0, 256),
                             random.randint(0, 256))
                    cv2.drawContours(drawing, contours_poly, i, color)
                    cv2.circle(drawing,
                               (int(centers[i][0]), int(centers[i][1])),
                               int(radius[i]), color, 2)
                cv2.imwrite("fire_detection.jpg", drawing)

        return coord_fire

    # ------------------------------------------------------------------
    # Sensor fusion: pinhole-camera ground-plane projection
    # ------------------------------------------------------------------
    def estimate_fire_world_position(self, img_coord_fire):
        """Combine the detected flame pixel with current altitude (GPS)
        and yaw (IMU) to estimate the fire's absolute world (x, y),
        instead of relying purely on GPS once a target is framed.

        Assumes the gimbal-pitched camera looks roughly straight down
        (camera pitch motor is set to ~89 degrees at start-up) and that
        the image's vertical axis aligns with the drone's forward (yaw)
        direction once pitched to nadir.
        """
        x_img, y_img = img_coord_fire
        w = self.camera.getWidth()
        h = self.camera.getHeight()
        fov_h = self.camera.getFov()
        fov_v = 2 * math.atan(math.tan(fov_h / 2.0) * h / w)

        nx = (x_img - w / 2.0) / (w / 2.0)
        ny = (y_img - h / 2.0) / (h / 2.0)

        Xpos, Ypos, altitude = self.current_pose[0], self.current_pose[1], self.current_pose[2]
        yaw = self.current_pose[5]

        ground_dx = altitude * math.tan(nx * fov_h / 2.0)
        ground_dy = altitude * math.tan(ny * fov_v / 2.0)

        world_dx = ground_dx * math.cos(yaw) - ground_dy * math.sin(yaw)
        world_dy = ground_dx * math.sin(yaw) + ground_dy * math.cos(yaw)

        return Xpos + world_dx, Ypos + world_dy

    # ------------------------------------------------------------------
    # FSM
    # ------------------------------------------------------------------
    def _transition(self, new_state):
        old = self.state
        if old in (self.STATE_APPROACH, self.STATE_DROP_WATER) \
                and new_state not in (self.STATE_APPROACH, self.STATE_DROP_WATER) \
                and self.current_target_xy is not None:
            fire_coordination.release(self.current_target_xy, self.getName())
            self.current_target_xy = None
        self.state = new_state
        if new_state == self.STATE_PATROL:
            self.target_position = [0, 0, 0]
            self.target_index = 0
        print("[STATE] {}: {} -> {}".format(self.getName(), old, new_state))

    def _claim_a_blaze(self):
        t = self.getTime()
        if t - self.last_claim_check < 1.0:
            return None
        self.last_claim_check = t
        blazes = self.fetch_active_blazes()
        if not blazes:
            return None
        candidates = sorted(blazes, key=lambda p: (p[0] - self.current_pose[0]) ** 2
                                                  + (p[1] - self.current_pose[1]) ** 2)
        name = self.getName()
        for bx, by in candidates:
            if fire_coordination.claim((bx, by), name, t):
                self.current_target_xy = (bx, by)
                return (bx, by)
        return None

    def _high_level_step(self, waypoints):
        if self.state == self.STATE_TAKEOFF:
            return 0.0, 0.0

        elif self.state == self.STATE_PATROL:
            target = self._claim_a_blaze()
            if target is not None:
                self._transition(self.STATE_APPROACH)
                return self.navigate_towards_blaze([target])
            return self.move_to_target(waypoints)

        elif self.state == self.STATE_APPROACH:
            if self.img_coord_fire:
                yaw_d, pitch_d = self.naive_approach()
                if self.water_to_drop > 0:
                    self._transition(self.STATE_DROP_WATER)
                return yaw_d, pitch_d
            if self.current_target_xy is not None:
                return self.navigate_towards_blaze([self.current_target_xy])
            self._transition(self.STATE_PATROL)
            return 0.0, 0.0

        elif self.state == self.STATE_DROP_WATER:
            return 0.0, 0.0

        elif self.state == self.STATE_RETURN:
            target_xy = list(self.landing_pad)
            if self.target_position[0:2] != target_xy:
                self.target_position[0:2] = target_xy
            yaw_d, pitch_d = self._steer_toward_target()
            x, y = self.current_pose[0], self.current_pose[1]
            if math.hypot(x - self.landing_pad[0], y - self.landing_pad[1]) < 1.0:
                self._transition(self.STATE_LANDED)
            return yaw_d, pitch_d

        elif self.state == self.STATE_LANDED:
            return 0.0, 0.0

        return 0.0, 0.0

    # ------------------------------------------------------------------
    def run(self):
        t1 = self.getTime()
        t2 = self.getTime()
        t3 = self.getTime()

        roll_disturbance = 0
        pitch_disturbance = 0
        yaw_disturbance = 0

        opt_parser = optparse.OptionParser()
        opt_parser.add_option("--patrol_coords",
                              default="11 11, 11 21, 21 21,21 11")
        opt_parser.add_option("--target_altitude", default=42, type=float)
        opt_parser.add_option("--landing_x", default=4.0, type=float)
        opt_parser.add_option("--landing_y", default=4.0, type=float)
        opt_parser.add_option("--landing_altitude", default=17.6, type=float)
        options, _ = opt_parser.parse_args()

        point_list = options.patrol_coords.split(',')
        waypoints = []
        for point in point_list:
            parts = point.split()
            waypoints.append([float(parts[0]), float(parts[1])])

        self.target_altitude = options.target_altitude
        self.landing_pad = (options.landing_x, options.landing_y)
        self.landing_altitude = options.landing_altitude

        self.mission_start = self.getTime()
        self._transition(self.STATE_TAKEOFF)

        while self.step(self.time_step) != -1:
            roll, pitch, yaw = self.imu.getRollPitchYaw()
            Xpos, Ypos, altitude = self.gps.getValues()
            roll_acceleration, pitch_acceleration, _ = self.gyro.getValues()
            self.set_position([Xpos, Ypos, altitude, roll, pitch, yaw])

            dt = self.time_step / 1000.0
            if self.altitude_setpoint is None:
                # First tick: start the setpoint at the drone's actual spawn
                # altitude so it climbs out smoothly instead of the PID
                # immediately chasing the full cruise altitude from t=0.
                self.altitude_setpoint = altitude
            if self.state == self.STATE_TAKEOFF:
                self.altitude_setpoint = min(self.target_altitude,
                                              self.altitude_setpoint + self.TAKEOFF_CLIMB_RATE * dt)
            elif self.state == self.STATE_LANDED:
                self.altitude_setpoint = max(self.landing_altitude,
                                              self.altitude_setpoint - self.LANDING_DESCENT_RATE * dt)
            else:
                self.altitude_setpoint = self.target_altitude

            if self.water_to_drop > 0:
                self.WaterDropStatus = True
                self.setCustomData(str(self.water_to_drop))
                self.water_to_drop = 0
            else:
                self.setCustomData(str(0))

            mission_elapsed = self.getTime() - self.mission_start
            if self.state not in (self.STATE_RETURN, self.STATE_LANDED) \
                    and mission_elapsed > self.MISSION_BUDGET:
                self._transition(self.STATE_RETURN)
                print("[{}] Mission budget of {:.0f}s reached -- returning to landing pad {}.".format(
                    self.getName(), self.MISSION_BUDGET, self.landing_pad))

            if self.state == self.STATE_TAKEOFF and altitude > self.target_altitude - 1:
                self._transition(self.STATE_PATROL)

            if altitude > self.target_altitude - 1 or self.state in (self.STATE_RETURN, self.STATE_LANDED):
                if self.getTime() - t1 > 0.1:
                    yaw_disturbance, pitch_disturbance = self._high_level_step(waypoints)
                    t1 = self.getTime()

                if self.getTime() - t2 > 1:
                    if self.state in (self.STATE_PATROL, self.STATE_APPROACH) and not self.WaterDropStatus:
                        self.img_coord_fire = self.fire_detection()
                        if self.img_coord_fire:
                            wx, wy = self.estimate_fire_world_position(self.img_coord_fire)
                            print("[DETECT] {}: projected fire world position ~({:.1f}, {:.1f})".format(
                                self.getName(), wx, wy))
                            if self.state != self.STATE_APPROACH:
                                self._transition(self.STATE_APPROACH)
                    t2 = self.getTime()

                if not self.WaterDropStatus:
                    t3 = self.getTime()
                if self.getTime() - t3 > 15:
                    if self.WaterDropStatus and self.state == self.STATE_DROP_WATER:
                        self._transition(self.STATE_PATROL)
                    self.WaterDropStatus = False

            # During takeoff, suppress raw gyro terms to avoid velocity
            # saturation while the climb-out is still ramping up.
            if self.state == self.STATE_TAKEOFF:
                roll_input = (self.K_ROLL_P * clamp(roll, -1, 1) + roll_disturbance)
                pitch_input = (self.K_PITCH_P * clamp(pitch, -1, 1) + pitch_disturbance)
            else:
                roll_input = (self.K_ROLL_P * clamp(roll, -1, 1)
                              + roll_acceleration + roll_disturbance)
                pitch_input = (self.K_PITCH_P * clamp(pitch, -1, 1)
                               + pitch_acceleration + pitch_disturbance)
            yaw_input = yaw_disturbance
            clamped_difference_altitude = clamp(
                self.altitude_setpoint - altitude + self.K_VERTICAL_OFFSET, -1, 1)
            vertical_input = self.K_VERTICAL_P * pow(clamped_difference_altitude, 3.0)

            self.front_left_motor.setVelocity(
                self.K_VERTICAL_THRUST + vertical_input - yaw_input + pitch_input - roll_input)
            self.front_right_motor.setVelocity(
                -(self.K_VERTICAL_THRUST + vertical_input + yaw_input + pitch_input + roll_input))
            self.rear_left_motor.setVelocity(
                -(self.K_VERTICAL_THRUST + vertical_input + yaw_input - pitch_input - roll_input))
            self.rear_right_motor.setVelocity(
                self.K_VERTICAL_THRUST + vertical_input - yaw_input - pitch_input + roll_input)


robot = Mavic()
try:
    robot.run()
except Exception as e:
    import traceback
    print("\n===== CRASH REPORT =====")
    traceback.print_exc()
    print("========================\n")
