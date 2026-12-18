# Roval Raceway - F1 precision meets NASCAR chaos (Webots R2023b / R2025a)

A complete Webots simulation of a hybrid **Daytona-style Roval**: two 18-degree banked ovals joined by an F1-style infield
(heavy-braking hairpin, fast chicane, S-curves, apex curbs), five cars with distinct AI personalities, a playable hero car,
an F1-style telemetry HUD and a god-mode **Race Director** supervisor.

```text
webots-roval-racing/
├── worlds/roval_raceway.wbt        generated world (track, walls, curbs, grandstands, lights, 5 cars, director)
├── worlds/track_waypoints.json     centre line, optimal racing line, speed targets, 3 sector gates, grid, TV cameras
├── protos/RaceCar.proto            Hinge2Joint-suspension car, LiDAR/GPS/IMU/Gyro/Compass/Camera/Display
├── protos/TrackHazard.proto        spawnable oil slick + foam-cone debris chicane
├── controllers/race_driver/        race_driver.py  path_planner.py  telemetry_hud.py
├── controllers/race_director/      race_director.py
├── scripts/generate_track.py       procedural spline / banking / racing line / world generator
└── tests/                          validate_world.py + webots_mock.py
```

## Quick start

```bash
git clone webots-roval-racing.bundle webots-roval-racing   # if you received the .bundle
cd webots-roval-racing
python3 tests/validate_world.py                            # optional: regenerate + validate everything
webots worlds/roval_raceway.wbt                            # needs Webots R2023b or newer + Python 3
```

1. In Webots use **Overlays > car1 > hud** (and car2..car5) to show the telemetry HUD. Only the *focused* car draws.
2. Click the 3D view so it has keyboard focus. The race starts automatically with a 3-2-1-GO countdown.
3. The hero car starts in **manual + assist** mode and waits for you. Press **P** for autopilot.

The world is generated: `python3 scripts/generate_track.py` rewrites `worlds/roval_raceway.wbt` and `track_waypoints.json`.
Do not hand-edit the `.wbt`; change the generator instead.

## Controls

**Hero car (Car #1)** - controller `race_driver`

| Key | Action |
|---|---|
| `W` / `Up` | throttle |
| `S` / `Down` | brake (reverse when stopped) |
| `A` `D` / `Left` `Right` | steer (speed-sensitive: a key commands a fraction of ~18 m/s^2 lateral acceleration) |
| `Space` | DRS / push-to-pass boost: +30 % torque, +10 % top speed, -30 % drag for 4 s, then ~12 s recharge |
| `P` | toggle **Autopilot AI** at any time |

Assists in manual mode: ABS, traction control, drift-catching counter-steer, edge guard (steers back + cuts throttle near
the walls), collision-mitigation braking from the LiDAR, and a 60 % speed limiter under yellow flag.

**Race Director** - controller `race_director`

| Key | Action |
|---|---|
| `1`-`5` | camera focus on car #1..#5 (also selects whose HUD is drawn) |
| `C` | cycle Chase (spring-damped) -> Bumper/Hood -> Helicopter -> Trackside TV broadcast |
| `Y` | Safety Car / Yellow flag: all AI cap at 60 %, no overtaking, single-file train |
| `Shift+W` or `T` | Dry <-> Wet: updates friction live, broadcasts weather, cars adapt and drift |
| `O` | oil slick 35 m ahead of the current leader (friction 0.08) |
| `B` | foam-cone debris chicane on the racing line (LiDAR evasion) |
| `R` | reset: grid teleport, hazards cleared, timers reset, 3-2-1-GO |

> **Deviation from the brief:** the brief assigns `W` to both the hero throttle and the weather toggle. The hero keeps `W`
> (throttle); weather is **`Shift+W`** (plain `W` is ignored by the director) with `T` as an easy alias.
> Hotkeys are printed to the Webots console at launch.

The TV camera picks the trackside camera nearest to the race leader or - when two cars are within 2 s - the midpoint of the
closest battle, pans with a spring-damped look-at and zooms (field of view) with distance.

## The five cars

| # | Controller arg | Personality | Behaviour |
|---|---|---|---|
| 1 | `hero` | **Hero Car** (red/white) | Manual + AI-assist hybrid; `P` hands control to the autopilot (clean apex line) |
| 2 | `apex_pro` | **The Apex Purist** (silver/teal) | Follows the geometric racing line (Stanley steering), PID braking, friction-circle throttle |
| 3 | `nascar_drafter` | **The Slipstream Specialist** (blue/yellow) | Tucks into the wake of the car ahead using LiDAR, then lunges on straights with boost |
| 4 | `late_braker` | **The Defensive Racer** (papaya) | Brakes slightly later (`1.03x`), runs wider defensive/offensive lines (`0.4 m`) |
| 5 | `chaotic_rookie` | **The Rookie** (neon green) | Runs at 95 % pace with subtle steering variation and occasional (`8 %`) late braking into the hairpin |

All five drivers share the same core AI stack (`path_planner.py` + `race_driver.py`):
* Curvature + banking + downforce + friction-circle **speed profile** (forward/backward passes) with **braking-distance lookahead** over the upcoming corners.
* **Stanley** steering with curvature preview, **PID** longitudinal control, and **friction-circle** corner-exit throttle.
* 180-degree **LiDAR** clustering (ignoring walls), `0.45 s` forward collision prediction, beside/beyond passing-trajectory checks, and a broadcast **spotter** for cars alongside or directly ahead.
* 3-state crash & U-turn recovery (**RACE -> REVERSE -> ALIGN -> RACE**) that detects wall stalls and wrong-way spins and executes multi-point turns back onto the racing line.

## Physics model and tuning

* **Car:** 800 kg, 3.0 m wheelbase, rear-wheel drive (2 x 560 Nm), 4-wheel brakes (1400 Nm), Ackermann steering,
  `Hinge2Joint` corner assemblies (axis 1 = steer + suspension spring 110 kN/m / damper 6.5 kNs/m, axis 2 = wheel).
* **Aero** (applied by the director with `addForce`): downforce `0.5*rho*ClA*v^2` (ClA 3.0), drag (CdA 0.85, -30 % with boost),
  slipstream force (<= 2600 N) for a car within 14 m directly behind another at > 80 km/h, flagged `SLIPSTREAM ACTIVE`.
* **Surfaces** (`WorldInfo.contactProperties`, tyre pairs): dry 1.6, wet 0.8, curb 1.1, oil slick 0.08, grass 0.7, foam 0.8.
  Wet/dry switches the `TRACK` solid's `contactMaterial`; if Webots refuses the runtime change the director edits the dry
  pair's `coulombFriction` directly; AI also scales its speed profile in software.
* **Tyres:** grip degrades with distance and cornering load (floor 70 %, roughly 10-25 % lost over 5 laps); HUD grip % also shows the surface.

Where to tune: `VEHICLE_MODEL` in `controllers/race_driver/path_planner.py` (single source of truth - the generator writes it
into the JSON), `PERSONALITIES` in `race_driver.py`, `SLIP_*`/`OIL_*` constants in `race_director.py`, ContactProperties and
the car PROTO fields (`springConstant`, `dampingConstant`, `maxBrakeTorque`, `bodyMass`). Re-run the generator after changing
the model so the baseline speed targets follow.

## Validation

```bash
python3 tests/validate_world.py      # exit code 0 = all 22 checks pass
```

It regenerates the track, then verifies: `#VRML_SIM R2023b utf8` headers, balanced braces/brackets (JS template blocks
stripped), DEF/USE matching, zero external/broken asset URLs, closed-loop continuity of the spline and heading,
18-degree banking (two turns, smooth, 0 on straights), widths/min radius/no self-overlap, one closed road triangle strip
(no seams), sector gates, Python syntax/import, and a full behavioural integration on a **Webots API mock** (5 AI cars + the
director through countdown, laps, sectors, gaps, slipstream, yellow, wet, oil, debris, cameras, hero keys, reset and a
full 5-lap race to the chequered flag).

### Honest limits

The sandbox that built this has no Webots. The mock integrates a *point-mass bicycle + friction-circle + aero* model, not
ODE rigid-body physics, so lap times, grip and crash behaviour in real Webots will differ and the AI gains/limits may need
tuning. Items worth checking on first launch (each is a single constant):

* `LidarProcessor.LIDAR_INDEX0_IS_LEFT` (path_planner.py) - assumes Webots' first range image ray is on the left.
* Viewpoint convention: the director assumes the FLU camera frame (looks along +x, up +z) of ENU worlds.
* Wheel `Cylinder` vs the trimesh road/wall `IndexedFaceSet`, and `Hinge2Joint` suspension stiffness, depend on the ODE build.
* Runtime friction change via the supervisor is wrapped in fallbacks (see Physics).
* `Overlays > carN > hud` must be enabled once in the Webots GUI to see the HUD.
