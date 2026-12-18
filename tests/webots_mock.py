"""Lightweight stand-in for Webots' `controller` module.

It is NOT a replacement for Webots physics, but it is good enough to exercise every controller
code path: a point-mass "bicycle + friction circle + aero" model integrates the wheel/steer
motor commands, and GPS / IMU / Gyro / LiDAR / Receiver / Emitter / Display / Keyboard / Supervisor
nodes are served from that state. Install with `install()` BEFORE importing controllers.
"""
import json
import math
import sys
import types

INF = float("inf")
MODEL = None


class Motor:
    """Mock Webots RotationalMotor storing position, target velocity, and torque."""

    def __init__(self):
        # Start with zero target position, velocity, and available torque.
        self.pos, self.vel, self.tq = 0.0, 0.0, 0.0

    def setPosition(self, p): self.pos = p  # Record target angle (or inf for velocity mode).
    def setVelocity(self, v): self.vel = v  # Record target angular velocity in rad/s.
    def setAvailableTorque(self, t): self.tq = t  # Cap the motor's output torque.
    def getMaxTorque(self): return 1500.0  # Fixed max torque matching the car proto.
    def getMaxVelocity(self): return 400.0  # Fixed max angular speed matching the car proto.


class PosSensor:
    """Mock Webots PositionSensor returning integrated wheel rotation angle."""

    def __init__(self): self.v = 0.0  # Accumulated wheel angle in radians.
    def enable(self, ts): pass  # No-op; sensor updates automatically each step.
    def getValue(self): return self.v  # Return the current integrated angle.


class Display:
    """Mock Webots Display that counts HUD draw calls without rendering pixels."""
    # Pixel format constants expected by Webots Display callers.
    BGRA, RGBA, ARGB = 4, 3, 2
    def __init__(self, w=960, h=540): self.w, self.h, self.calls = w, h, 0  # Store viewport size and draw counter.
    def getWidth(self): return self.w  # Return mock display width in pixels.
    def getHeight(self): return self.h  # Return mock display height in pixels.
    def __getattr__(self, name):                       # every drawing call is a counted no-op
        # Intercept any Webots draw/color/image method and return a counting stub.
        if name.startswith(("set", "fill", "draw", "image")):
            def f(*a, **k):
                # Bump the call counter so tests can verify the HUD actually drew.
                self.calls += 1
                return 1  # Return a truthy dummy handle (used by imageNew/etc.).
            return f
        # Raise normal AttributeError for non-drawing attributes.
        raise AttributeError(name)


class Keyboard:
    """Mock Webots Keyboard queue; `press(*keys)` injects held keys for one poll cycle."""
    # Webots key codes for arrow keys and modifier masks.
    UP, DOWN, LEFT, RIGHT, SHIFT, CONTROL, ALT = 315, 317, 314, 316, 65536, 131072, 262144
    def __init__(self): self.keys, self._q = [], []  # Active held keys and the per-poll drain queue.
    def enable(self, ts): pass  # No-op; keyboard polling works immediately.
    def press(self, *keys): self.keys = list(keys)  # Set which keys are currently held down.
    def getKey(self):
        # Refill the drain queue from held keys when a new poll cycle starts.
        if not self._q:
            self._q = list(self.keys)
            # No keys held means Webots returns -1 right away.
            if not self._q:
                return -1
            # Append -1 sentinel so the caller's while-loop terminates after all keys.
            self._q.append(-1)
        # Pop and return the next key code (or the -1 sentinel).
        return self._q.pop(0)


class Receiver:
    """Mock Webots radio Receiver reading JSON packets from the shared `World.bus`."""

    def __init__(self, bus): self.bus, self.ch, self.q = bus, 1, []  # Attach to shared bus on channel 1.
    def enable(self, ts): self.bus.append(self)  # Register this receiver on the bus.
    def setChannel(self, c): self.ch = c  # Switch listening channel.
    def getQueueLength(self): return len(self.q)  # Number of unread packets waiting.
    def getString(self): return self.q[0]  # Peek at the oldest packet as text.
    def getBytes(self): return self.q[0].encode()  # Peek at the oldest packet as UTF-8 bytes.
    def nextPacket(self): self.q.pop(0)  # Discard the oldest packet after reading.


class Emitter:
    """Mock Webots radio Emitter broadcasting packets to Receivers on the matching channel."""

    def __init__(self, bus): self.bus, self.ch = bus, 1  # Attach to shared bus on channel 1.
    def setChannel(self, c): self.ch = c  # Set transmit channel.
    def send(self, data):
        # Normalize bytes to str so receivers can read either format.
        text = data.decode() if isinstance(data, (bytes, bytearray)) else data
        # Deliver the packet to every receiver tuned to the same channel.
        for r in self.bus:
            if r.ch == self.ch:
                r.q.append(text)


class Lidar:
    """Mock 180-degree, 96-ray LiDAR backed by `World.lidar()`."""

    def __init__(self, car): self.car = car  # Keep a reference to the owning car.
    def enable(self, ts): pass  # No-op; rays are computed on demand.
    def getFov(self): return math.pi  # 180-degree forward field of view.
    def getHorizontalResolution(self): return 96  # 96 rays across the scan.
    def getMaxRange(self): return 80.0  # Max detection distance in metres.
    def getRangeImage(self): return self.car.world.lidar(self.car)  # Cast rays against cars and debris.


class SimpleDevice:
    """Generic mock sensor whose `getValues()` delegates to a callable."""

    def __init__(self, fn): self.fn = fn  # Store the callback that computes sensor readings.
    def enable(self, ts): pass  # No-op; readings are pulled from live state.
    def getValues(self): return self.fn()  # Evaluate and return the current sensor vector.


class GPS(SimpleDevice):
    """Mock GPS returning `(x, y, z)`, scalar speed, and world-frame velocity vector."""

    def __init__(self, car):
        # Return car XY position at a fixed 0.4 m sensor height.
        super().__init__(lambda: [car.x, car.y, 0.4])
        self.car = car  # Store car reference for speed queries.
    def getSpeed(self): return abs(self.car.v)  # Scalar speed in m/s.
    def getSpeedVector(self): return [self.car.v * math.cos(self.car.vh), self.car.v * math.sin(self.car.vh), 0.0]  # 3D world velocity vector.


class IMU:
    """Mock InertialUnit returning `[roll, pitch, yaw]`."""

    def __init__(self, car): self.car = car  # Keep a reference to the owning car.
    def enable(self, ts): pass  # No-op; orientation comes straight from car state.
    def getRollPitchYaw(self): return [0.0, 0.0, self.car.yaw]  # Flat roll/pitch, live yaw angle.


class CarSim:
    """Point-mass car: friction circle, downforce, drag, Ackermann-ish steering."""
    def __init__(self, world, number, x, y, yaw, mu=1.6):
        # Link back to the world and store the car's grid number.
        self.world, self.number = world, number
        # Initialize pose, forward speed, and velocity heading.
        self.x, self.y, self.yaw, self.v, self.vh = x, y, yaw, 0.0, yaw
        # Start with zero yaw rate.
        self.yaw_rate = 0.0
        # Tire-road friction coefficient.
        self.mu = mu
        # Flag set by the director when boost is active.
        self.boost = False
        # Unused legacy bus placeholders.
        self.bus_in, self.bus_out = [], None
        # Four wheel drive/brake motors.
        self.motors = {k: Motor() for k in ("fl", "fr", "rl", "rr")}
        # Four steering hinge motors (front two are averaged for bicycle steering).
        self.steers = {k: Motor() for k in ("fl", "fr", "rl", "rr")}
        # Four wheel encoder position sensors.
        self.ps = {k: PosSensor() for k in ("fl", "fr", "rl", "rr")}
        # Radio receiver and emitter connected to the world bus.
        self.receiver = Receiver(world.bus)
        self.emitter = Emitter(world.bus)
        # Mock HUD display and keyboard input.
        self.display = Display()
        self.keyboard = Keyboard()
        # Map Webots device names to mock device objects.
        self.dev = {}
        self.dev["gps"], self.dev["imu"] = GPS(self), IMU(self)
        self.dev["gyro"] = SimpleDevice(lambda: [0.0, 0.0, self.yaw_rate])
        self.dev["compass"] = SimpleDevice(lambda: [math.cos(self.yaw), math.sin(self.yaw), 0.0])
        self.dev["lidar"] = Lidar(self)
        self.dev["rx"], self.dev["tx"], self.dev["hud"] = self.receiver, self.emitter, self.display
        # Register each wheel motor, steer motor, and position sensor by name.
        for k in self.motors:
            self.dev["wheel_" + k], self.dev["steer_" + k], self.dev["ps_" + k] = self.motors[k], self.steers[k], self.ps[k]
        # External world-frame force applied by supervisor `addForce`.
        self.extra_force = [0.0, 0.0, 0.0]
        # Counter for brake lockup tracking.
        self.locked_wheels = 0

    def step(self, dt):
        # Pull shared vehicle constants from the track/car model dict.
        m = MODEL
        g, L, r = m["g"], m["wheelbase"], m["wheel_radius"]
        # Current forward speed.
        v = self.v
        # Average front steering angle for the bicycle model.
        delta = 0.5 * (self.steers["fl"].pos + self.steers["fr"].pos)
        # Compute aerodynamic downforce from speed.
        df = 0.5 * m["air_density"] * m["cl_a"] * v * v
        ext = self.extra_force
        # When the Race Director drives aero, take downforce from its -Z addForce.
        if self.world.director_aero:
            df = max(0.0, -ext[2])
        # Total available tire grip force from weight plus downforce.
        grip = self.mu * (m["mass"] * g + df)
        # longitudinal force from the motors (velocity-controlled with torque limit)
        fx = 0.0
        for k, mo in self.motors.items():
            # Current wheel angular speed matching ground speed.
            w = v / r
            if mo.tq > 0.0:
                # Target wheel speed above current -> accelerate.
                if mo.vel > w + 0.1:
                    fx += mo.tq / r
                # Target wheel speed below current -> brake (only while moving).
                elif mo.vel < w - 0.1:
                    fx -= mo.tq / r if v > 0.05 else 0.0
        if self.world.director_aero:        # the Race Director applies drag + slipstream via addForce
            # Project world-frame XY aero force onto the car's forward axis.
            fx += ext[0] * math.cos(self.yaw) + ext[1] * math.sin(self.yaw)
        else:
            # Fallback quadratic drag when running without the director.
            fx -= m["drag_coeff"] * v * v
        # lateral demand
        # Kinematic bicycle yaw rate and resulting lateral force.
        yaw_rate = v * math.tan(delta) / L
        a_lat = v * yaw_rate
        f_lat = m["mass"] * abs(a_lat)
        # Clamp lateral force to the friction circle and scale yaw rate to match.
        if f_lat > grip:
            yaw_rate *= grip / f_lat
            f_lat = grip
        # Remaining longitudinal grip budget on the friction circle.
        f_long_max = math.sqrt(max(0.0, grip * grip - f_lat * f_lat))
        # Clamp longitudinal drive/brake force to the remaining grip.
        fx = max(-f_long_max, min(f_long_max, fx))
        # brake lock detection (informational)
        # Integrate forward speed (no reverse).
        v_new = max(0.0, v + fx / m["mass"] * dt)
        self.v = v_new
        self.yaw_rate = yaw_rate
        # Integrate heading and align velocity vector with car yaw.
        self.yaw += yaw_rate * dt
        self.vh = self.yaw
        # Advance 2D position.
        self.x += v_new * math.cos(self.yaw) * dt
        self.y += v_new * math.sin(self.yaw) * dt
        # Spin wheel encoders proportionally to distance travelled.
        for k in self.ps:
            self.ps[k].v += (v_new / r) * dt


class World:
    def __init__(self, track=None):
        # Shared radio bus, car registry, and simulation clock.
        self.bus, self.cars, self.time = [], {}, 0.0
        # Optional Track geometry reference.
        self.track = track
        # Active track hazards (oil slicks, debris) for LiDAR raycasting.
        self.hazards = []
        # Whether aero forces come from the Race Director's addForce calls.
        self.director_aero = False

    def add_car(self, number, x, y, yaw, mu=1.6):
        # Spawn a CarSim at the given grid slot and register it by number.
        c = CarSim(self, number, x, y, yaw, mu)
        self.cars[number] = c
        return c

    def lidar(self, car, n=96, fov=math.pi, rng=80.0, sx=2.8):
        # Start all rays at infinity (no hit).
        out = [INF] * n
        # Sensor origin sits `sx` metres ahead of the car centre.
        ox, oy = car.x + sx * math.cos(car.yaw), car.y + sx * math.sin(car.yaw)
        # Collect bounding circles for all other cars and any debris hazards.
        targets = [(c.x, c.y, 1.3) for c in self.cars.values() if c is not car]
        targets += [(h["x"], h["y"], 0.6) for h in self.hazards if h["type"] == "debris"]
        for i in range(n):
            # Ray angle sweeps from +fov/2 (left) to -fov/2 (right).
            b = car.yaw + (fov / 2 - i * fov / (n - 1))
            dx, dy = math.cos(b), math.sin(b)
            best = INF
            for tx, ty, rad in targets:
                # Vector from sensor origin to target centre.
                px, py = tx - ox, ty - oy
                # Forward projection along the ray direction.
                proj = px * dx + py * dy
                # Skip targets behind the sensor or beyond max range.
                if proj <= 0 or proj > rng:
                    continue
                # Squared perpendicular distance from ray to target centre.
                d2 = px * px + py * py - proj * proj
                # Keep the nearest ray-circle entry distance if it intersects.
                if d2 < rad * rad:
                    best = min(best, proj - math.sqrt(rad * rad - d2))
            out[i] = best
        return out

    def step(self, dt):
        # Advance every car's physics by `dt` and bump the world clock.
        for c in self.cars.values():
            c.step(dt)
        self.time += dt


class MockRobot:
    def __init__(self, car, name="car", custom="1:DRIVER", ts=8):
        # Bind the mock robot interface to a CarSim instance and timestep.
        self.car, self.name, self.custom, self.ts, self.t = car, name, custom, ts, 0.0
    def getBasicTimeStep(self): return float(self.ts)  # World basicTimeStep in ms.
    def getTime(self): return self.car.world.time  # Current simulation time in seconds.
    def getName(self): return self.name  # Robot DEF/name string.
    def getCustomData(self): return self.custom  # Encoded car number and driver name.
    def getKeyboard(self): return self.car.keyboard  # Return the car's mock keyboard.
    def getDevice(self, n): return self.car.dev[n]  # Look up a device by its Webots name.
    def step(self, ts): return 0  # No-op; the test harness steps the world directly.


# ----------------------------------------------------------------------------- supervisor mock
class MockField:
    def __init__(self, value=None, children=None, node_factory=None):
        # Store scalar/vector field value, MFNode children list, and import log.
        self.value, self.children, self.factory = value, children if children is not None else [], node_factory
        self.log = []
    def getSFVec3f(self): return list(self.value)  # Return a copy of a 3D vector field.
    def setSFVec3f(self, v): self.value = list(v)  # Store a copy of a 3D vector field.
    def getSFRotation(self): return list(self.value)  # Return a copy of an axis-angle rotation.
    def setSFRotation(self, v):
        # Guard against malformed or NaN axis-angle vectors.
        assert len(v) == 4 and all(x == x for x in v)
        self.value = list(v)
    def getSFString(self): return self.value  # Return string field value.
    def setSFString(self, s): self.value = s  # Update string field value.
    def getSFFloat(self): return self.value  # Return float field value.
    def setSFFloat(self, f): self.value = f  # Update float field value.
    def setMFFloat(self, i, f): self.value = f  # Update indexed float (stored directly here).
    def setSFColor(self, c): self.value = list(c)  # Update RGB color field.
    def setMFColor(self, i, c): self.value = list(c)  # Update indexed RGB color field.
    def getSFColor(self): return self.value  # Return RGB color field.
    def getCount(self): return len(self.children)  # Number of child nodes in an MFNode field.
    def getMFNode(self, i): return self.children[i if i >= 0 else len(self.children) + i]  # Index child nodes (supports negative indices).
    def importMFNodeFromString(self, pos, text):
        # Parse the PROTO name from the VRML snippet and append a new MockNode.
        node = MockNode(proto=text.split("{")[0].strip(), text=text)
        self.children.append(node)
        self.log.append(text)


class CarField(MockField):
    """translation / rotation field that teleports the simulated car."""
    def __init__(self, car, kind):
        # Initialize from the car's current position ("t") or yaw rotation ("r").
        super().__init__([car.x, car.y, 0.4] if kind == "t" else [0, 0, 1, car.yaw])
        self.car, self.kind = car, kind
    def setSFVec3f(self, v):
        # Update field value and teleport the car's XY coordinates.
        self.value = list(v)
        self.car.x, self.car.y = v[0], v[1]
    def setSFRotation(self, v):
        # Update field value and sync car yaw (flipping sign if Z axis is -1).
        self.value = list(v)
        self.car.yaw = self.car.vh = v[3] * (1 if v[2] >= 0 else -1)


class MockNode:
    def __init__(self, car=None, fields=None, proto="", text=""):
        # Store optional car link, field dict, PROTO type, and raw VRML text.
        self.car, self.fields, self.proto, self.text = car, fields or {}, proto, text
        # Track removal, applied forces, and physics resets for test assertions.
        self.removed, self.forces, self.reset_count = False, [], 0
    def getField(self, name):
        # Lazily create missing fields with 0.0 so supervisor lookups never KeyError.
        if name not in self.fields:
            self.fields[name] = MockField(0.0)
        return self.fields[name]
    def getPosition(self): return [self.car.x, self.car.y, 0.4]  # Return car world XYZ.
    def getOrientation(self):
        # Build 3x3 row-major rotation matrix around Z from car yaw.
        c, s = math.cos(self.car.yaw), math.sin(self.car.yaw)
        return [c, -s, 0, s, c, 0, 0, 0, 1]
    def getVelocity(self):
        # Return 6-DOF twist `[vx, vy, vz, wx, wy, wz]`.
        return [self.car.v * math.cos(self.car.yaw), self.car.v * math.sin(self.car.yaw), 0, 0, 0, self.car.yaw_rate]
    def addForce(self, f, rel):
        # Log the force vector and forward world-frame forces to CarSim.
        self.forces.append((list(f), rel))
        if self.car is not None and not rel:
            self.car.extra_force = list(f)
    def resetPhysics(self):
        # Count physics resets and zero the car's velocity.
        self.reset_count += 1
        if self.car is not None:
            self.car.v = 0.0
            for p in self.car.ps.values():
                pass  # Keep encoder loop structure without altering wheel angles.
    def remove(self): self.removed = True  # Mark this node as removed from the scene tree.


class MockSupervisor(MockRobot):
    def __init__(self, world, ts=8):
        # Create a dummy CarSim so MockRobot base attributes are populated.
        dummy = CarSim(world, 0, 0, 0, 0)
        super().__init__(dummy, "race_director", "", ts)
        self.world = world
        # Registry of DEF-named scene nodes.
        self.nodes = {}
        self.keyboard = Keyboard()
        # Director listens on channel 2 and broadcasts race state on channel 1.
        self.rx = Receiver(world.bus); self.rx.ch = 2
        self.tx = Emitter(world.bus); self.tx.ch = 1
        # Track surface node whose contactMaterial toggles on wet/dry.
        self.nodes["TRACK"] = MockNode(fields={"contactMaterial": MockField("dry_asphalt")})
        # ContactProperties entries for each track surface type.
        cps = [MockNode(fields={"material1": MockField(m1), "material2": MockField("tire"), "coulombFriction": MockField([f])})
               for m1, f in (("dry_asphalt", 1.6), ("wet_asphalt", 0.8), ("curb", 1.1), ("oil_slick", 0.08))]
        self.nodes["WORLDINFO"] = MockNode(fields={"contactProperties": MockField(children=cps)})
        # Camera viewpoint node.
        self.nodes["VIEWPOINT"] = MockNode(fields={"position": MockField([0, 0, 0]), "orientation": MockField([0, 0, 1, 0]),
                                                   "fieldOfView": MockField(0.9)})
        # Sky, sun, and road appearance nodes tweaked by weather changes.
        self.nodes["SKY"] = MockNode(fields={"skyColor": MockField([0.4, 0.6, 0.9])})
        self.nodes["SUN"] = MockNode(fields={"intensity": MockField(1.4)})
        self.nodes["ROAD_APP"] = MockNode(fields={"baseColor": MockField([0.16] * 3), "roughness": MockField(0.85)})
        # Root node holding dynamically spawned hazard children.
        self.root = MockNode(fields={"children": MockField(children=[])})
        # Register CAR1..CAR5 with live translation/rotation CarFields.
        for n, c in world.cars.items():
            self.nodes["CAR%d" % n] = MockNode(car=c, fields={"translation": CarField(c, "t"), "rotation": CarField(c, "r")})
        # Expose director radio devices by name.
        self.devs = {"director_tx": self.tx, "director_rx": self.rx}
    def getDevice(self, n): return self.devs[n]  # Return director_tx or director_rx.
    def getFromDef(self, n): return self.nodes.get(n)  # Look up a DEF node by name.
    def getRoot(self): return self.root  # Return the scene root node.
    def getKeyboard(self): return self.keyboard  # Return the supervisor keyboard.
    def getSelf(self): return self  # Return self as the supervisor node.


def install(model):
    """Register fake `controller` module and publish the vehicle model to the car sim."""
    global MODEL
    # Save the vehicle/track model dict for CarSim.step().
    MODEL = model
    # Build a synthetic `controller` module and populate Webots classes.
    mod = types.ModuleType("controller")
    mod.Robot = MockRobot
    mod.Supervisor = MockSupervisor
    mod.Keyboard = Keyboard
    mod.Display = Display
    mod.Receiver, mod.Emitter, mod.Motor = Receiver, Emitter, Motor
    # Inject into sys.modules before controllers are imported.
    sys.modules["controller"] = mod
    return mod
