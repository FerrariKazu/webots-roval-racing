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
        self.pos, self.vel, self.tq = 0.0, 0.0, 0.0

    def setPosition(self, p): self.pos = p
    def setVelocity(self, v): self.vel = v
    def setAvailableTorque(self, t): self.tq = t
    def getMaxTorque(self): return 1500.0
    def getMaxVelocity(self): return 400.0


class PosSensor:
    """Mock Webots PositionSensor returning integrated wheel rotation angle."""

    def __init__(self): self.v = 0.0
    def enable(self, ts): pass
    def getValue(self): return self.v


class Display:
    """Mock Webots Display that counts HUD draw calls without rendering pixels."""
    BGRA, RGBA, ARGB = 4, 3, 2
    def __init__(self, w=960, h=540): self.w, self.h, self.calls = w, h, 0
    def getWidth(self): return self.w
    def getHeight(self): return self.h
    def __getattr__(self, name):                       # every drawing call is a counted no-op
        if name.startswith(("set", "fill", "draw", "image")):
            def f(*a, **k):
                self.calls += 1
                return 1
            return f
        raise AttributeError(name)


class Keyboard:
    """Mock Webots Keyboard queue; `press(*keys)` injects held keys for one poll cycle."""
    UP, DOWN, LEFT, RIGHT, SHIFT, CONTROL, ALT = 315, 317, 314, 316, 65536, 131072, 262144
    def __init__(self): self.keys, self._q = [], []
    def enable(self, ts): pass
    def press(self, *keys): self.keys = list(keys)
    def getKey(self):
        if not self._q:
            self._q = list(self.keys)
            if not self._q:
                return -1
            self._q.append(-1)
        return self._q.pop(0)


class Receiver:
    """Mock Webots radio Receiver reading JSON packets from the shared `World.bus`."""

    def __init__(self, bus): self.bus, self.ch, self.q = bus, 1, []
    def enable(self, ts): self.bus.append(self)
    def setChannel(self, c): self.ch = c
    def getQueueLength(self): return len(self.q)
    def getString(self): return self.q[0]
    def getBytes(self): return self.q[0].encode()
    def nextPacket(self): self.q.pop(0)


class Emitter:
    """Mock Webots radio Emitter broadcasting packets to Receivers on the matching channel."""

    def __init__(self, bus): self.bus, self.ch = bus, 1
    def setChannel(self, c): self.ch = c
    def send(self, data):
        text = data.decode() if isinstance(data, (bytes, bytearray)) else data
        for r in self.bus:
            if r.ch == self.ch:
                r.q.append(text)


class Lidar:
    """Mock 180-degree, 96-ray LiDAR backed by `World.lidar()`."""

    def __init__(self, car): self.car = car
    def enable(self, ts): pass
    def getFov(self): return math.pi
    def getHorizontalResolution(self): return 96
    def getMaxRange(self): return 80.0
    def getRangeImage(self): return self.car.world.lidar(self.car)


class SimpleDevice:
    """Generic mock sensor whose `getValues()` delegates to a callable."""

    def __init__(self, fn): self.fn = fn
    def enable(self, ts): pass
    def getValues(self): return self.fn()


class GPS(SimpleDevice):
    """Mock GPS returning `(x, y, z)`, scalar speed, and world-frame velocity vector."""

    def __init__(self, car):
        super().__init__(lambda: [car.x, car.y, 0.4])
        self.car = car
    def getSpeed(self): return abs(self.car.v)
    def getSpeedVector(self): return [self.car.v * math.cos(self.car.vh), self.car.v * math.sin(self.car.vh), 0.0]


class IMU:
    """Mock InertialUnit returning `[roll, pitch, yaw]`."""

    def __init__(self, car): self.car = car
    def enable(self, ts): pass
    def getRollPitchYaw(self): return [0.0, 0.0, self.car.yaw]


class CarSim:
    """Point-mass car: friction circle, downforce, drag, Ackermann-ish steering."""
    def __init__(self, world, number, x, y, yaw, mu=1.6):
        self.world, self.number = world, number
        self.x, self.y, self.yaw, self.v, self.vh = x, y, yaw, 0.0, yaw
        self.yaw_rate = 0.0
        self.mu = mu
        self.boost = False
        self.bus_in, self.bus_out = [], None
        self.motors = {k: Motor() for k in ("fl", "fr", "rl", "rr")}
        self.steers = {k: Motor() for k in ("fl", "fr", "rl", "rr")}
        self.ps = {k: PosSensor() for k in ("fl", "fr", "rl", "rr")}
        self.receiver = Receiver(world.bus)
        self.emitter = Emitter(world.bus)
        self.display = Display()
        self.keyboard = Keyboard()
        self.dev = {}
        self.dev["gps"], self.dev["imu"] = GPS(self), IMU(self)
        self.dev["gyro"] = SimpleDevice(lambda: [0.0, 0.0, self.yaw_rate])
        self.dev["compass"] = SimpleDevice(lambda: [math.cos(self.yaw), math.sin(self.yaw), 0.0])
        self.dev["lidar"] = Lidar(self)
        self.dev["rx"], self.dev["tx"], self.dev["hud"] = self.receiver, self.emitter, self.display
        for k in self.motors:
            self.dev["wheel_" + k], self.dev["steer_" + k], self.dev["ps_" + k] = self.motors[k], self.steers[k], self.ps[k]
        self.extra_force = [0.0, 0.0, 0.0]
        self.locked_wheels = 0

    def step(self, dt):
        m = MODEL
        g, L, r = m["g"], m["wheelbase"], m["wheel_radius"]
        v = self.v
        delta = 0.5 * (self.steers["fl"].pos + self.steers["fr"].pos)
        df = 0.5 * m["air_density"] * m["cl_a"] * v * v
        ext = self.extra_force
        if self.world.director_aero:
            df = max(0.0, -ext[2])
        grip = self.mu * (m["mass"] * g + df)
        # longitudinal force from the motors (velocity-controlled with torque limit)
        fx = 0.0
        for k, mo in self.motors.items():
            w = v / r
            if mo.tq > 0.0:
                if mo.vel > w + 0.1:
                    fx += mo.tq / r
                elif mo.vel < w - 0.1:
                    fx -= mo.tq / r if v > 0.05 else 0.0
        if self.world.director_aero:        # the Race Director applies drag + slipstream via addForce
            fx += ext[0] * math.cos(self.yaw) + ext[1] * math.sin(self.yaw)
        else:
            fx -= m["drag_coeff"] * v * v
        # lateral demand
        yaw_rate = v * math.tan(delta) / L
        a_lat = v * yaw_rate
        f_lat = m["mass"] * abs(a_lat)
        if f_lat > grip:
            yaw_rate *= grip / f_lat
            f_lat = grip
        f_long_max = math.sqrt(max(0.0, grip * grip - f_lat * f_lat))
        fx = max(-f_long_max, min(f_long_max, fx))
        # brake lock detection (informational)
        v_new = max(0.0, v + fx / m["mass"] * dt)
        self.v = v_new
        self.yaw_rate = yaw_rate
        self.yaw += yaw_rate * dt
        self.vh = self.yaw
        self.x += v_new * math.cos(self.yaw) * dt
        self.y += v_new * math.sin(self.yaw) * dt
        for k in self.ps:
            self.ps[k].v += (v_new / r) * dt


class World:
    def __init__(self, track=None):
        self.bus, self.cars, self.time = [], {}, 0.0
        self.track = track
        self.hazards = []
        self.director_aero = False

    def add_car(self, number, x, y, yaw, mu=1.6):
        c = CarSim(self, number, x, y, yaw, mu)
        self.cars[number] = c
        return c

    def lidar(self, car, n=96, fov=math.pi, rng=80.0, sx=2.8):
        out = [INF] * n
        ox, oy = car.x + sx * math.cos(car.yaw), car.y + sx * math.sin(car.yaw)
        targets = [(c.x, c.y, 1.3) for c in self.cars.values() if c is not car]
        targets += [(h["x"], h["y"], 0.6) for h in self.hazards if h["type"] == "debris"]
        for i in range(n):
            b = car.yaw + (fov / 2 - i * fov / (n - 1))
            dx, dy = math.cos(b), math.sin(b)
            best = INF
            for tx, ty, rad in targets:
                px, py = tx - ox, ty - oy
                proj = px * dx + py * dy
                if proj <= 0 or proj > rng:
                    continue
                d2 = px * px + py * py - proj * proj
                if d2 < rad * rad:
                    best = min(best, proj - math.sqrt(rad * rad - d2))
            out[i] = best
        return out

    def step(self, dt):
        for c in self.cars.values():
            c.step(dt)
        self.time += dt


class MockRobot:
    def __init__(self, car, name="car", custom="1:DRIVER", ts=8):
        self.car, self.name, self.custom, self.ts, self.t = car, name, custom, ts, 0.0
    def getBasicTimeStep(self): return float(self.ts)
    def getTime(self): return self.car.world.time
    def getName(self): return self.name
    def getCustomData(self): return self.custom
    def getKeyboard(self): return self.car.keyboard
    def getDevice(self, n): return self.car.dev[n]
    def step(self, ts): return 0


# ----------------------------------------------------------------------------- supervisor mock
class MockField:
    def __init__(self, value=None, children=None, node_factory=None):
        self.value, self.children, self.factory = value, children if children is not None else [], node_factory
        self.log = []
    def getSFVec3f(self): return list(self.value)
    def setSFVec3f(self, v): self.value = list(v)
    def getSFRotation(self): return list(self.value)
    def setSFRotation(self, v):
        assert len(v) == 4 and all(x == x for x in v)
        self.value = list(v)
    def getSFString(self): return self.value
    def setSFString(self, s): self.value = s
    def getSFFloat(self): return self.value
    def setSFFloat(self, f): self.value = f
    def setMFFloat(self, i, f): self.value = f
    def setSFColor(self, c): self.value = list(c)
    def setMFColor(self, i, c): self.value = list(c)
    def getSFColor(self): return self.value
    def getCount(self): return len(self.children)
    def getMFNode(self, i): return self.children[i if i >= 0 else len(self.children) + i]
    def importMFNodeFromString(self, pos, text):
        node = MockNode(proto=text.split("{")[0].strip(), text=text)
        self.children.append(node)
        self.log.append(text)


class CarField(MockField):
    """translation / rotation field that teleports the simulated car."""
    def __init__(self, car, kind):
        super().__init__([car.x, car.y, 0.4] if kind == "t" else [0, 0, 1, car.yaw])
        self.car, self.kind = car, kind
    def setSFVec3f(self, v):
        self.value = list(v)
        self.car.x, self.car.y = v[0], v[1]
    def setSFRotation(self, v):
        self.value = list(v)
        self.car.yaw = self.car.vh = v[3] * (1 if v[2] >= 0 else -1)


class MockNode:
    def __init__(self, car=None, fields=None, proto="", text=""):
        self.car, self.fields, self.proto, self.text = car, fields or {}, proto, text
        self.removed, self.forces, self.reset_count = False, [], 0
    def getField(self, name):
        if name not in self.fields:
            self.fields[name] = MockField(0.0)
        return self.fields[name]
    def getPosition(self): return [self.car.x, self.car.y, 0.4]
    def getOrientation(self):
        c, s = math.cos(self.car.yaw), math.sin(self.car.yaw)
        return [c, -s, 0, s, c, 0, 0, 0, 1]
    def getVelocity(self):
        return [self.car.v * math.cos(self.car.yaw), self.car.v * math.sin(self.car.yaw), 0, 0, 0, self.car.yaw_rate]
    def addForce(self, f, rel):
        self.forces.append((list(f), rel))
        if self.car is not None and not rel:
            self.car.extra_force = list(f)
    def resetPhysics(self):
        self.reset_count += 1
        if self.car is not None:
            self.car.v = 0.0
            for p in self.car.ps.values():
                pass
    def remove(self): self.removed = True


class MockSupervisor(MockRobot):
    def __init__(self, world, ts=8):
        dummy = CarSim(world, 0, 0, 0, 0)
        super().__init__(dummy, "race_director", "", ts)
        self.world = world
        self.nodes = {}
        self.keyboard = Keyboard()
        self.rx = Receiver(world.bus); self.rx.ch = 2
        self.tx = Emitter(world.bus); self.tx.ch = 1
        self.nodes["TRACK"] = MockNode(fields={"contactMaterial": MockField("dry_asphalt")})
        cps = [MockNode(fields={"material1": MockField(m1), "material2": MockField("tire"), "coulombFriction": MockField([f])})
               for m1, f in (("dry_asphalt", 1.6), ("wet_asphalt", 0.8), ("curb", 1.1), ("oil_slick", 0.08))]
        self.nodes["WORLDINFO"] = MockNode(fields={"contactProperties": MockField(children=cps)})
        self.nodes["VIEWPOINT"] = MockNode(fields={"position": MockField([0, 0, 0]), "orientation": MockField([0, 0, 1, 0]),
                                                   "fieldOfView": MockField(0.9)})
        self.nodes["SKY"] = MockNode(fields={"skyColor": MockField([0.4, 0.6, 0.9])})
        self.nodes["SUN"] = MockNode(fields={"intensity": MockField(1.4)})
        self.nodes["ROAD_APP"] = MockNode(fields={"baseColor": MockField([0.16] * 3), "roughness": MockField(0.85)})
        self.root = MockNode(fields={"children": MockField(children=[])})
        for n, c in world.cars.items():
            self.nodes["CAR%d" % n] = MockNode(car=c, fields={"translation": CarField(c, "t"), "rotation": CarField(c, "r")})
        self.devs = {"director_tx": self.tx, "director_rx": self.rx}
    def getDevice(self, n): return self.devs[n]
    def getFromDef(self, n): return self.nodes.get(n)
    def getRoot(self): return self.root
    def getKeyboard(self): return self.keyboard
    def getSelf(self): return self


def install(model):
    """Register fake `controller` module and publish the vehicle model to the car sim."""
    global MODEL
    MODEL = model
    mod = types.ModuleType("controller")
    mod.Robot = MockRobot
    mod.Supervisor = MockSupervisor
    mod.Keyboard = Keyboard
    mod.Display = Display
    mod.Receiver, mod.Emitter, mod.Motor = Receiver, Emitter, Motor
    sys.modules["controller"] = mod
    return mod
