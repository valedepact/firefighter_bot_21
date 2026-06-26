# Implementation Notes (post-audit)

This file documents what was actually added to the codebase to close the
gaps identified in the audit of this submission. It exists so the
written report and the code agree with each other; please fold the
relevant pieces of this into `Forest_Firefighting_Report.pdf` (and note
that the report's controller filename should be corrected from
`firefighter_drone.py` to the real file, `autonomous_mavic.py`).

New/changed files:
- `controllers/spot/spot.py` -- rewritten
- `controllers/spot/terrain.py` -- new
- `controllers/spot/astar.py` -- new
- `controllers/spot/fire_coordination.py` -- new
- `controllers/autonomous_mavic/autonomous_mavic.py` -- rewritten
- `controllers/autonomous_mavic/fire_coordination.py` -- new (copy of the above)
- `worlds/forest_firefighters.wbt` -- added `--landing_x` / `--landing_y` /
  `--landing_altitude` controller args to both `Mavic2Pro` nodes, pointing
  at the two `SquareManhole` landing plates already present in the world.

## 1. Locomotion

- **Terrain-following (Spot):** `terrain.py`'s `TerrainGrid` walks the
  scene tree at start-up (Spot is a Supervisor), finds the live
  `ElevationGrid` under the `"uneven forest"` Solid, and reads its actual
  `height` array, `xDimension`/`zDimension`, and spacing directly out of
  the running simulation -- nothing is hard-coded. It works out the
  mapping from the grid's local frame to world (x, y, z) from the
  enclosing `Transform`'s rotation field, then does standard bilinear
  interpolation for `height_at(x, y)` and a finite-difference
  `slope_at(x, y)`. `spot.py` uses both every tick: `_move_toward()`
  clamps the per-step change in z to `MAX_CLIMB_RATE` (vertical-velocity
  clearance control) and throttles forward speed by slope steepness
  (`SLOPE_SENSITIVITY`). Verified against the four trees whose ground-truth
  elevation we could read straight out of the `.wbt` file (exact match to
  float precision) and against a synthetic scene graph in isolation.
- **Obstacle avoidance:** `astar.py`'s `OccupancyGrid` rasterises every
  Sassafras trunk (read live via Supervisor, radius derived from the
  PROTO's own `boundingObject` cylinder: `0.4 * size / 10`) inflated by
  the robot's half-width plus a safety margin, runs an 8-connected A*
  search, then greedily string-pulls the result down to a handful of
  waypoints. `spot.py` calls this both to approach a fire and to return
  to base. This is general-purpose -- it will route around whichever
  tree happens to be in the way, not a hard-coded special case.
- **Standoff points:** `_standoff_point()` offsets the target away from
  the tree center, along the vector from the tree to Spot's current
  position, by `tree_radius + STANDOFF_CLEARANCE` (1.15 m clearance)
  instead of walking to the tree's raw (x, y).
- Drone locomotion (PID altitude/roll/pitch stabilisation) was already
  solid and is untouched.

## 2. Perception & Sensing

- **Fire detection mask fixed:** `fire_detection()` in
  `autonomous_mavic.py` now builds a flame-coloured mask (two red/orange
  HSV hue bands, since hue wraps at 0/180) *and* a separate smoke-coloured
  mask (the original pale/grey range, correctly named this time), and
  combines them with `cv2.bitwise_or`. Validated against a synthetic
  image with both an orange "flame" patch and a grey "smoke" patch on a
  green background: each mask isolates only its intended target, neither
  fires on the background.
- **Pixel -> world projection:** `estimate_fire_world_position()` is a
  pinhole-camera ground-plane projection: camera FOV + current GPS
  altitude + IMU yaw turn the detected pixel offset into a world (x, y)
  estimate, logged under the `[DETECT]` tag. This runs alongside (not
  instead of) the existing image-centring `naive_approach()`, matching
  the two alternatives the README itself already described.
- **Spot's own perception:** `_detect_fire_with_camera()` runs the same
  kind of HSV flame mask against Spot's own head camera once it reaches
  a standoff point, independent of the supervisor-broadcast coordinates,
  and logs a `[DETECT]` line either way.

## 3. Navigation

- A* + inflated occupancy grid + line-of-sight smoothing, as above, is
  specific to Spot's ground navigation (the report's claim was Spot-only).
- Re-planning when fires appear/disappear: unchanged behaviour, both
  controllers still re-fetch `fire_targets.json` regularly.
- **Multi-robot coordination:** `fire_coordination.py` (identical copy in
  both controller directories) implements a tiny file-based claim system
  over a new `fire_claims.json` in the project root: a robot claims a
  blaze's coordinate before committing to it, and skips any coordinate
  already claimed (and not stale) by someone else. Claims expire after
  35 simulated seconds so a stuck/crashed robot doesn't permanently
  block a fire. This stops all three robots from converging on the same
  tree.
- Spot's localisation is still read directly from its own Supervisor
  translation field rather than a dedicated odometry/GPS sensor --
  legged odometry noise modelling was out of scope here, and the Spot
  PROTO doesn't expose a GPS device the way the Mavic does.

## 4. Integration & Behaviour

- **Explicit state machines**, both with `[STATE]` transition logging:
  - Spot: `STAND -> PATROL -> APPROACH -> DROP -> PATROL -> ... -> RETURN -> DONE`
  - Drone: `TAKEOFF -> PATROL -> APPROACH -> DROP_WATER -> PATROL -> ... -> RETURN -> LANDED`
- **Mission timer + return-to-base:** both controllers track
  `MISSION_BUDGET = 480` simulated seconds. Drones plan a path back to
  their actual `SquareManhole` landing plate (coordinates now passed via
  `controllerArgs`, see the `.wbt` diff) and gently reduce their target
  altitude once close, instead of cutting the motors outright. Spot
  plans an A* path back to its spawn point and stands down.
- **Coordination** across all three robots via the claim system above.

## 5. Code Quality & Documentation

- This file exists specifically to keep the report and the code in
  sync going forward. The report's reference to `firefighter_drone.py`
  should be corrected to `autonomous_mavic.py`.
- `fire_targets.json` is still a live file overwritten every tick by
  `fire.py`; that hasn't changed and isn't a bug, just not something to
  read as a fixed fixture outside a running simulation.

## 6. Post-testing stability fixes

A real run surfaced two problems the static review couldn't catch:

- **Spot tipped over immediately on standing up.** Its original spawn
  point sat on a ~26-degree local slope (confirmed via `terrain.py`
  against the actual heightmap), and the scripted lie-down/stand-up
  animation has no slope awareness -- it assumes flat ground. Fixed by
  relocating Spot's spawn to a measured ~3-degree, tree-clear patch of
  ground and replacing its oddly large baked-in spawn rotation with a
  clean upright orientation; also removed every stale `hidden` physics
  field left over from a previous save (mismatched residual joint/body
  velocities for the new pose). Added a recovery fallback: if Spot is
  still bracing after `RECOVERY_TIMEOUT` (4s), it re-runs the
  lie-down/stand-up sequence instead of bracing forever. Also fixed
  `movementDecomposition` to clamp motor positions (was the source of
  the "too big requested position" warning).
- **Drones appeared to fall instead of taking off.** Both `Mavic2Pro`
  nodes spawned ~6m above ground with stale `hidden` velocity state, and
  the PID immediately targeted the full cruise altitude (42-45m) from
  tick one. Fixed by spawning both drones resting on their actual
  landing pads (z = 17.6, matching `landing_altitude`) with clean state,
  and adding `altitude_setpoint` ramping (`TAKEOFF_CLIMB_RATE` = 0.6 m/s)
  so the PID chases a smoothly rising setpoint during `TAKEOFF` instead
  of a large instantaneous altitude error -- a controlled, visible
  climb-out rather than a jump or dip.
