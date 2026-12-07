"""YanTank-v5. Standalone entry point for the Python Tanks Arena."""

from collections import defaultdict
from heapq import heappop, heappush
from math import atan2, cos, hypot, inf, pi, sin, sqrt

BODY = 16.0
SHELL = 5.0
BIN = 96
DUEL_TYPE = "assault"
DUEL_RANGE_MIN = 46.0
FOUR_TYPE = "sniper"
MELEE_TYPE = "scout"

_world = None
_history = {}
_last_fire = -100


def clamp(value, low=-1.0, high=1.0):
    return max(low, min(high, value))


def angle_diff(a, b):
    return (a - b + pi) % (2 * pi) - pi


def nearest(ax, ay, ux, uy, length, x, y):
    foot = clamp((x - ax) * ux + (y - ay) * uy, 0.0, length)
    return ax + foot * ux, ay + foot * uy


def sweep_distance2(x, y, px, py):
    dx, dy = x - px, y - py
    length2 = dx * dx + dy * dy
    if not length2:
        return x * x + y * y
    t = clamp(-(px * dx + py * dy) / length2, 0.0, 1.0)
    return (px + dx * t) ** 2 + (py + dy * t) ** 2


class World:
    def __init__(self, arena_map, zone):
        self.cx = zone["cx"]
        self.cy = zone["cy"]
        self.walls = []
        self.bins = defaultdict(list)
        for w in arena_map["walls"]:
            ax, ay, bx, by = (w[key] for key in ("x1", "y1", "x2", "y2"))
            length = hypot(bx - ax, by - ay)
            if length <= 1e-6:
                continue
            index = len(self.walls)
            self.walls.append((ax, ay, (bx - ax) / length, (by - ay) / length, length))
            for cell in self.cells(ax, ay, bx, by, BODY + SHELL + 2):
                self.bins[cell].append(index)
        self.planes = []
        outline = arena_map["outline"]
        for p, q in zip(outline, outline[1:] + outline[:1]):
            ax, ay = p["x"], p["y"]
            dx, dy = q["x"] - ax, q["y"] - ay
            length = hypot(dx, dy)
            nx, ny = -dy / length, dx / length
            half = (self.cx - ax) * nx + (self.cy - ay) * ny
            self.planes.append((nx, ny, half) if half > 0 else (-nx, -ny, -half))
        self.nodes = {node["id"]: node for node in arena_map["nodes"]}
        self.center_dist, self.toward_center = self.center_routes()
        self.goal_node = self.last_waypoint = None
        self.hunt_tick = -100
        self.shelter, self.shelter_tick = None, -100
        self.goal_steps = {}
        self.post, self.post_tick = None, -100

    @staticmethod
    def cells(x, y, bx, by, padding=0.0):
        x0, x1 = int((min(x, bx) - padding) // BIN), int((max(x, bx) + padding) // BIN)
        y0, y1 = int((min(y, by) - padding) // BIN), int((max(y, by) + padding) // BIN)
        return ((ix, iy) for ix in range(x0, x1 + 1) for iy in range(y0, y1 + 1))

    def nearby(self, x, y, bx, by):
        ids = self.bins.get((int(x // BIN), int(y // BIN)), ())
        if int(x // BIN) == int(bx // BIN) and int(y // BIN) == int(by // BIN):
            return ids
        return {i for cell in self.cells(x, y, bx, by) for i in self.bins.get(cell, ())}

    def cast(self, x, y, dx, dy, limit, radius):
        """First contact of a moving disc against wall faces and endpoints."""
        best = limit + 1e-5
        normal = None
        wall = None
        for index in self.nearby(x, y, x + dx * limit, y + dy * limit):
            ax, ay, ux, uy, length = self.walls[index]
            rx, ry = x - ax, y - ay
            cross = ux * ry - uy * rx
            cross_v = ux * dy - uy * dx
            side = 1 if cross >= 0.0 else -1
            if cross_v * side < -1e-8:
                t = (side * radius - cross) / cross_v
                projection = (rx + t * dx) * ux + (ry + t * dy) * uy
                if -1e-7 <= t < best and 0.0 <= projection <= length:
                    best, normal, wall = max(0.0, t), (-uy * side, ux * side), index
            if not radius:
                continue
            for px, py in ((rx, ry), (rx - ux * length, ry - uy * length)):
                along = px * dx + py * dy
                if along >= 0.0 or -along - radius >= best:
                    continue
                remaining = radius * radius - (px * px + py * py - along * along)
                if remaining < 0.0:
                    continue
                t = -along - sqrt(remaining)
                if -1e-7 <= t < best:
                    best = max(0.0, t)
                    normal = ((px + t * dx) / radius, (py + t * dy) / radius)
                    wall = index
        return best, normal, wall

    def clear(self, x, y, bx, by, radius):
        dx, dy = bx - x, by - y
        distance = hypot(dx, dy)
        return distance < 1e-5 or self.cast(x, y, dx / distance, dy / distance, distance, radius)[1] is None

    def slide(self, x, y, bx, by):
        for _ in range(2):
            for i in self.bins.get((int(bx // BIN), int(by // BIN)), ()):
                ax, ay, ux, uy, length = self.walls[i]
                px, py = nearest(ax, ay, ux, uy, length, bx, by)
                dx, dy = bx - px, by - py
                norm2 = dx * dx + dy * dy
                if 1e-12 < norm2 < (BODY + 0.04) ** 2:
                    mult = (BODY + 0.04) / sqrt(norm2)
                    bx, by = px + dx * mult, py + dy * mult
        return bx, by

    def margin(self, x, y, scale):
        return min(scale * half + (x - self.cx) * nx + (y - self.cy) * ny
                   for nx, ny, half in self.planes)

    def center_routes(self):
        closest = sorted(self.nodes.values(), key=lambda n: hypot(n["x"] - self.cx, n["y"] - self.cy))[:16]
        dist, step, queue = {}, {}, []
        for n in closest:
            x, y = n["x"], n["y"]
            if self.clear(x, y, self.cx, self.cy, BODY + 1):
                d = hypot(x - self.cx, y - self.cy)
                dist[n["id"]] = d
                heappush(queue, (d, n["id"]))
        while queue:
            d, node_id = heappop(queue)
            if d != dist[node_id]:
                continue
            n = self.nodes[node_id]
            for other_id in n["neighbors"]:
                other = self.nodes[other_id]
                candidate = d + hypot(other["x"] - n["x"], other["y"] - n["y"])
                if candidate < dist.get(other_id, inf):
                    dist[other_id] = candidate
                    step[other_id] = node_id
                    heappush(queue, (candidate, other_id))
        return dist, step

    def waypoint(self, x, y):
        direct = (self.cx, self.cy)
        if self.clear(x, y, *direct, BODY + 1):
            return direct, hypot(x - self.cx, y - self.cy)
        nearby = sorted(self.nodes.values(), key=lambda n: (n["x"] - x) ** 2 + (n["y"] - y) ** 2)[:16]
        reachable = []
        for n in nearby:
            distance = self.center_dist.get(n["id"], inf)
            if distance < inf and self.clear(x, y, n["x"], n["y"], BODY + 0.55):
                reachable.append((distance + hypot(n["x"] - x, n["y"] - y), n["id"]))
        if not reachable:
            return (nearby[0]["x"], nearby[0]["y"]), inf
        distance, current = min(reachable)
        while current in self.toward_center:
            n = self.nodes[self.toward_center[current]]
            if not self.clear(x, y, n["x"], n["y"], BODY + 1):
                break
            current = n["id"]
        n = self.nodes[current]
        return (n["x"], n["y"]), distance

    def intercept_route(self, x, y, ex, ey, tick):
        if self.last_waypoint and tick - self.hunt_tick < 12 and hypot(x - self.last_waypoint[0], y - self.last_waypoint[1]) > 18:
            return self.last_waypoint
        self.hunt_tick = tick
        if self.clear(x, y, ex, ey, BODY + 1):
            self.last_waypoint = (ex, ey)
            return self.last_waypoint

        def anchor(px, py):
            near = sorted(self.nodes.values(), key=lambda n: (n["x"] - px)**2 + (n["y"] - py)**2)[:8]
            return next((n for n in near if self.clear(px, py, n["x"], n["y"], BODY + 0.5)), near[0])

        source, goal = anchor(x, y), anchor(ex, ey)
        if goal["id"] != self.goal_node:
            self.goal_node, self.goal_steps = goal["id"], {}
            dist = {self.goal_node: 0.0}
            queue = [(0.0, self.goal_node)]
            while queue:
                cost, nid = heappop(queue)
                if dist[nid] != cost:
                    continue
                n = self.nodes[nid]
                for oid in n["neighbors"]:
                    other = self.nodes[oid]
                    nxt = cost + hypot(n["x"] - other["x"], n["y"] - other["y"])
                    if nxt < dist.get(oid, inf):
                        dist[oid], self.goal_steps[oid] = nxt, nid
                        heappush(queue, (nxt, oid))
        n = source
        while n["id"] in self.goal_steps:
            later = self.nodes[self.goal_steps[n["id"]]]
            if not self.clear(x, y, later["x"], later["y"], BODY + 1):
                break
            n = later
        self.last_waypoint = n["x"], n["y"]
        return self.last_waypoint

    def find_cover(self, x, y, enemies, zone_scale):
        # Only consider short, traversable segments. The return route must
        # stay short enough to beat the next contraction of the arena.
        sites = [(x, y)] + [(n["x"], n["y"]) for n in self.nodes.values()
                           if 20 < hypot(n["x"] - x, n["y"] - y) <= 180
                           and self.center_dist.get(n["id"], inf) < 390]
        best, result = -inf, (x, y)
        close = sorted(enemies, key=lambda e: hypot(e["x"] - x, e["y"] - y))[:3]
        for px, py in sites:
            if self.margin(px, py, zone_scale) < 45 or not self.clear(x, y, px, py, BODY + 1):
                continue
            distance = hypot(px - x, py - y)
            score = -0.13 * distance - 0.10 * max(0.0, hypot(px - self.cx, py - self.cy) - 200.0)
            for e in close:
                gap = hypot(px - e["x"], py - e["y"])
                if gap < 330 and self.clear(px, py, e["x"], e["y"], SHELL):
                    score -= 20.0 + 0.30 * (330.0 - gap)
            if score > best:
                best, result = score, (px, py)
        return result


    def safe_post(self, x, y, enemies, scale, quiet_radius):
        sites = [(x, y)]
        for node in self.nodes.values():
            nx, ny = node["x"], node["y"]
            if 25 < hypot(nx - x, ny - y) < 185 and self.center_dist.get(node["id"], inf) < quiet_radius + 160:
                if self.clear(x, y, nx, ny, BODY + 1):
                    sites.append((nx, ny))
        best = -inf
        destination = x, y
        for sx, sy in sites:
            margin = self.margin(sx, sy, scale)
            score = -0.17 * hypot(sx - x, sy - y) - 1.8 * max(0.0, 60 - margin)
            score -= 0.65 * max(0.0, hypot(sx - self.cx, sy - self.cy) - quiet_radius)
            for rival in enemies:
                gap = hypot(rival["x"] - sx, rival["y"] - sy)
                if gap < 380:
                    score -= 0.16 * max(0.0, 175 - gap)
                    if self.clear(sx, sy, rival["x"], rival["y"], SHELL):
                        score -= 22.0 + 0.28 * (380 - gap)
            if score > best:
                best, destination = score, (sx, sy)
        return destination

    def bullet_step(self, x, y, vx, vy, dt, radius, ring_scale):
        speed = hypot(vx, vy)
        dx, dy = vx / speed, vy / speed
        left, bounces = speed * dt, 0
        for _ in range(3):
            distance, normal, _ = self.cast(x, y, dx, dy, left, radius)
            # Bound an inside projectile by the inset faces of the next ring.
            if ring_scale is not None:
                for nx, ny, half in self.planes:
                    approach = -(nx * dx + ny * dy)
                    if approach <= 1e-8:
                        continue
                    gap = half * ring_scale + (x - self.cx) * nx + (y - self.cy) * ny - radius
                    contact = max(0.0, gap / approach)
                    if contact <= left and contact < distance:
                        distance, normal = contact, (nx, ny)
            if normal is None:
                return x + left * dx, y + left * dy, dx * speed, dy * speed, bounces
            nx, ny = normal
            x, y = x + dx * distance + nx * 0.01, y + dy * distance + ny * 0.01
            dot = dx * nx + dy * ny
            dx, dy = dx - 2 * dot * nx, dy - 2 * dot * ny
            left -= distance
            bounces += 1
        return x, y, dx * speed, dy * speed, bounces


def firing_line(world, x, y, ex, ey, vx, vy, speed, allowance):
    dx, dy = ex - x, ey - y
    t = min(1.25, max(0.0, hypot(dx, dy) - 36.0) / speed)
    for _ in range(3):
        t = min(1.35, max(0.0, hypot(dx + vx * t, dy + vy * t) - 36.0) / speed)
    fx, fy = ex + vx * t * allowance, ey + vy * t * allowance
    if not world.clear(ex, ey, fx, fy, BODY - 2):
        fx, fy = ex, ey
    return fx, fy


def bank_angle(world, x, y, ex, ey):
    best = 360.0
    result = None
    for index in world.nearby(x - 120, y - 120, x + 120, y + 120):
        ax, ay, ux, uy, length = world.walls[index]
        side = 1.0 if ux * (y - ay) - uy * (x - ax) >= 0 else -1.0
        nx, ny = -uy * side, ux * side
        ax, ay = ax + nx * SHELL, ay + ny * SHELL
        e = (ex - ax) * nx + (ey - ay) * ny
        s = (x - ax) * nx + (y - ay) * ny
        if min(e, s) < 9:
            continue
        mx, my = ex - 2 * e * nx, ey - 2 * e * ny
        dx, dy = mx - x, my - y
        distance = hypot(dx, dy)
        if not 115 < distance < best:
            continue
        fraction = s / (s + e)
        rx, ry = x + dx * fraction, y + dy * fraction
        along = (rx - ax) * ux + (ry - ay) * uy
        if not 12 < along < length - 12:
            continue
        hit, _, first_wall = world.cast(x, y, dx / distance, dy / distance, distance * fraction + 0.05, SHELL)
        if first_wall != index or abs(hit - distance * fraction) > 0.5:
            continue
        if world.clear(rx + nx * 0.1, ry + ny * 0.1, ex, ey, SHELL):
            result, best = atan2(dy, dx), distance
    return result


def safe_scale(zone, seconds):
    start, end = zone["startSeconds"], zone["endSeconds"]
    if seconds <= start or zone.get("phase") == "disabled":
        return 1.0
    final = sqrt(zone.get("finalAreaRatio", 0.0))
    if seconds >= end:
        return final
    low, high = 1.0, final
    if "holdAreaRatio" in zone:
        hold = sqrt(zone["holdAreaRatio"])
        if seconds < zone["holdStartSeconds"]:
            end, high = zone["holdStartSeconds"], hold
        elif seconds <= zone["holdEndSeconds"]:
            return hold
        else:
            start, low = zone["holdEndSeconds"], hold
    return low + (high - low) * (seconds - start) / (end - start)


def agent(observation, configuration):
    global _world, _history, _last_fire
    tick, now = observation["tick"], observation["time"]
    field_size = len(observation["players"])
    heads_up = field_size == 2
    horizon = 8
    me = observation["self"]
    x, y, heading = me["x"], me["y"], me["angle"]
    if tick == 0 or _world is None:
        _world = World(observation["map"], observation["zone"])
        _history = {}
        _last_fire = -100
    if observation["phase"] == "preparation":
        opening_type = {2: DUEL_TYPE, 4: FOUR_TYPE, 6: MELEE_TYPE}[field_size]
        if me["canChangeTankType"] and me["tankType"] != opening_type:
            return {"tankType": opening_type}
        return {}
    if not me["alive"]:
        return {}
    world = _world
    enemies = [p for p in observation["players"] if p["alive"] and p["id"] != me["id"]]
    if not enemies:
        return {}
    dt, speed = observation["dt"], me["moveSpeed"]
    rate = me["turnSpeed"] * dt
    bullet_speed = me["bulletSpeed"]
    bullets = observation["bullets"]
    own = sum(b["ownerId"] == me["id"] for b in bullets)
    cover_route = field_size == 4
    duel = len(enemies) == 1 and field_size != 4 and not cover_route
    faster_hull = heads_up and speed > 1.12 * enemies[0]["moveSpeed"]
    zone = observation["zone"]
    lane_threats = []
    watch_reload = field_size == 2
    target_paths = []
    muzzle_threats = []
    shell_count = defaultdict(int)
    latest_shell = {}
    cooldown = observation["rules"]["fireCooldown"]
    for b in bullets:
        owner = b["ownerId"]
        shell_count[owner] += 1
        latest_shell[owner] = min(latest_shell.get(owner, cooldown), b["age"])
    choices = []
    history = {}
    for enemy in enemies:
        ident, ex, ey = enemy["id"], enemy["x"], enemy["y"]
        prev = _history.get(ident)
        vx, vy = (0.0, 0.0) if prev is None else ((ex - prev[0]) / dt, (ey - prev[1]) / dt)
        velocity = hypot(vx, vy)
        if prev is not None and velocity <= enemy["moveSpeed"] * 1.12:
            vx, vy = 0.72 * vx + 0.28 * prev[2], 0.72 * vy + 0.28 * prev[3]
        else:
            vx, vy = 0.0, 0.0
        history[ident] = (ex, ey, vx, vy)
        if heads_up and prev is not None:
            # Project only velocity along the rival hull and discount a tight turn.
            forward_x, forward_y = cos(enemy["angle"]), sin(enemy["angle"])
            forward_speed = vx * forward_x + vy * forward_y
            vx, vy = forward_speed * forward_x, forward_speed * forward_y
        distance = hypot(ex - x, ey - y)
        if distance > 420:
            continue
        target_paths.append((enemy, vx, vy))
        # Reserve a dodge before a close opponent that already faces us fires.
        if (field_size == 4 or shell_count[ident] < enemy["maxBullets"]) and distance < (240 if heads_up else 210) and abs(angle_diff(atan2(y - ey, x - ex), enemy["angle"])) < 0.55:
            if world.clear(ex, ey, x, y, SHELL):
                ux, uy = cos(enemy["angle"]), sin(enemy["angle"])
                delay = max(0.0, cooldown - latest_shell.get(ident, cooldown))
                if heads_up:
                    muzzle_threats.append((ex, ey, ux, uy, enemy["bulletSpeed"], delay))
                    if faster_hull:
                        lane_threats.append((ex, ey, ux, uy, enemy["bulletSpeed"]))
                else:
                    lane_threats.append((ex, ey, ux, uy, enemy["bulletSpeed"]))
        fx, fy = firing_line(world, x, y, ex, ey, vx, vy, bullet_speed, 0.96 if heads_up else 0.82)
        aim = atan2(fy - y, fx - x)
        if world.clear(x, y, fx, fy, SHELL + 0.5):
            turn_cost = abs(angle_diff(aim, heading)) * 37
            choices.append((distance + turn_cost + 9 * enemy["hp"], aim, enemy, False))
        elif distance < 270 and (tick // 4 + len(choices)) % 3 == 0 and own <= me["maxBullets"] - 3:
            bank = bank_angle(world, x, y, fx, fy)
            if bank is not None:
                choices.append((distance + 105, bank, enemy, True))
    _history = history
    target = min(choices, key=lambda item: item[0]) if choices else None
    waypoint, route = world.waypoint(x, y)
    gx, gy = waypoint
    middle = hypot(x - world.cx, y - world.cy)
    margin = world.margin(x, y, safe_scale(zone, now + 2.2))
    must_center = now < 48.0 or route > 280 or margin < 85 or now >= 99.0
    radius = max(0.0, min(155.0, (107.0 - now) * 5.0))
    pickup = observation["capacityPickup"]
    collect = pickup["available"] and (not target or middle < 32)
    # In a melee, leave the center to opponents while the outer corridors
    # still have enough room to wait and a short route back into the ring.
    melee = len(enemies) >= 2
    if melee:
        future_margin = world.margin(x, y, safe_scale(zone, now + 5.0))
        if cover_route:
            # Use travel time along the maze, including a buffer for turning.
            retreat_time = clamp(route / speed + 2.0, 4.0, 14.0)
            safe_margin = world.margin(x, y, safe_scale(zone, now + retreat_time))
            if safe_margin > 65 and route < 2.3 * middle + 120 and middle > 78:
                gx, gy = x, y
                if target is not None or lane_threats:
                    if tick - world.shelter_tick >= 24 or world.shelter is None:
                        world.shelter = world.find_cover(x, y, enemies, safe_scale(zone, now + retreat_time))
                        world.shelter_tick = tick
                    gx, gy = world.shelter
        elif field_size == 6 and future_margin >= 95 and route <= 1.9 * middle + 100 and 85 < middle < 340:
            gx, gy = x, y
        elif field_size == 4 and future_margin >= 75 and route <= 2.0 * middle + 100 and 60 < middle < 290:
            if tick - world.shelter_tick >= 36 or world.shelter is None:
                world.shelter = world.find_cover(x, y, enemies, safe_scale(zone, now + 7))
                world.shelter_tick = tick
            gx, gy = world.shelter
    elif collect:
        if middle <= 15:
            gx, gy = x, y
    elif not must_center and middle < radius:
        gx, gy = x, y
    elif gx == world.cx and gy == world.cy and radius > 0 and margin > 65 and now < 99:
        if 0 < middle <= radius:
            gx, gy = x, y
        elif middle > radius:
            gx += (x - gx) * radius / middle
            gy += (y - gy) * radius / middle


    if field_size in (4,) and len(enemies) > 1:
        # Move to a shielded corridor that will still have a route into the next ring.
        lead = clamp(route / speed + 3.0, 5.0, 15.0)
        future_scale = safe_scale(zone, now + lead)
        if world.margin(x, y, future_scale) > 45 and route < 2.4 * middle + 150:
            if world.post is None or tick - world.post_tick >= 32:
                quiet_radius = max(45.0, min(345.0, (110 - now) * 5.5))
                world.post = world.safe_post(x, y, enemies, future_scale, quiet_radius)
                world.post_tick = tick
            gx, gy = world.post
        else:
            gx, gy = waypoint

    if heads_up and not faster_hull and target is None and margin > 100 and now < 92:
        rival = enemies[0]
        if middle < 145.0 or hypot(rival["x"] - x, rival["y"] - y) < 395:
            wx, wy = world.intercept_route(x, y, rival["x"], rival["y"], tick)
            if world.margin(wx, wy, safe_scale(zone, now + 4.0)) > 60.0:
                gx, gy = wx, wy
    nav = atan2(gy - y, gx - x)
    nav_distance = hypot(gx - x, gy - y)
    nav_delta = angle_diff(nav, heading)
    nav_turn = clamp(angle_diff(nav + (pi if abs(nav_delta) > pi / 2 else 0), heading) / rate)
    aim_turn = clamp(angle_diff(target[1], heading) / rate) if target else nav_turn

    ring = [safe_scale(zone, now + dt * (i + 1)) for i in range(horizon)]
    hazards = [[] for _ in range(horizon)]
    for b in bullets:
        bx, by, vx, vy = (b[k] for k in ("x", "y", "vx", "vy"))
        bs = hypot(vx, vy)
        if bs < 1 or hypot(bx - x, by - y) > (bs + speed) * horizon * dt + 33:
            continue
        radius = 6.5 if b.get("tankType") == "heavy" else SHELL
        inside = world.margin(bx, by, zone["scale"]) >= 0
        near_ring = zone.get("reflectBullets") and inside and world.margin(bx, by, ring[-1]) < bs * horizon * dt + radius
        bounced = False
        for i in range(horizon):
            age = b["age"] + dt * (i + 1)
            if age >= 10:
                break
            px, py = bx, by
            bx, by, vx, vy, count = world.bullet_step(
                bx, by, vx, vy, dt, radius, ring[i] if near_ring and now + (i + 1) * dt >= zone["startSeconds"] else None)
            bounced |= count > 0
            if b["ownerId"] != me["id"] or age > 0.25 or bounced:
                hazards[i].append((px, py, bx, by, radius - SHELL))

    # A rival can fire between two observations. Reserve space for a plausible
    # first shot only where its path intersects ours at the same game time.
    pending_shots = [[] for _ in range(horizon)]
    for ex0, ey0, ux, uy, shell_speed, delay in muzzle_threats:
        max_reach = 38.0 + shell_speed * dt * horizon
        clear_to = world.cast(ex0, ey0, ux, uy, max_reach, SHELL)[0]
        for i in range(horizon):
            end = dt * (i + 1) - delay
            if end <= 0:
                continue
            start_dist = 38.0 + shell_speed * max(0.0, end - dt)
            end_dist = min(clear_to, 38.0 + shell_speed * end)
            if end_dist <= start_dist:
                break
            pending_shots[i].append((ex0 + start_dist * ux, ey0 + start_dist * uy,
                                     ex0 + end_dist * ux, ey0 + end_dist * uy))
    active = world.margin(x, y, zone["scale"]) >= 0
    initial_gap = nav_distance
    time_trigger = field_size in (2, 4)
    track_trigger = time_trigger or field_size == 4
    fire_step = max(1, _last_fire + 10 - tick) if track_trigger else 1
    gun_ready = fire_step <= 4 if track_trigger else tick - _last_fire >= 12
    can_fire = target is not None and own < me["maxBullets"] and gun_ready
    possible = sorted({-1.0, -0.55, 0.0, 0.55, 1.0, nav_turn, aim_turn})
    best = (-inf, 0.0, 0.0, False)
    if target:
        _, aim, enemy, is_bank = target
        ex, ey, vx, vy = history[enemy["id"]]
        shot_x, shot_y = firing_line(world, x, y, ex, ey, vx, vy, bullet_speed, 0.96 if heads_up else 0.73)
        gap = hypot(ex - x, ey - y)
        if watch_reload:
            # Compare the rival's turn/reload time with our approach time.
            bearing_error = abs(angle_diff(atan2(y - ey, x - ex), enemy["angle"]))
            turn_delay = max(0.0, bearing_error - 0.12) / enemy["turnSpeed"]
            reload_delay = max(0.0, cooldown - latest_shell.get(enemy["id"], cooldown))
            rival_ready = (shell_count[enemy["id"]] < enemy["maxBullets"]
                           and max(turn_delay, reload_delay) < 0.24)
        tolerance = min(0.42, 0.020 + 17.0 / max(36.0, gap - 35.0))
        if heads_up:
            tolerance = min(0.32, 0.025 + 15.0 / max(40.0, gap - 35))
            if own >= me["maxBullets"] - 1 and gap > 155 and enemy["hp"] > 1:
                can_fire = False
        if field_size == 4:
            tolerance = min(0.18, 0.030 + 13.0 / max(45.0, gap))
            if melee and gap > 200 and own >= me["maxBullets"] - 2:
                can_fire = False
        if is_bank:
            tolerance = min(tolerance, 0.055)

    # With one opponent left, use its predicted position as the approach target.
    skirmish = duel and target is not None and not is_bank and margin > 48 and now < zone["endSeconds"] - 2
    for move in (-1.0, 0.0, 1.0):
        for turn in possible:
            px, py, a = x, y, heading
            risk, storm, spacing = 0.0, 0.0, 0.0
            shot = False
            shot_value = 0.0
            turn_step = turn * rate
            for i in range(horizon):
                # Apply the candidate briefly, then continue straight to
                # measure whether the dodge actually clears the projectile.
                applied = turn_step if i < 2 else 0.0
                distance = move * speed * dt
                bx, by = world.slide(px, py, px + cos(a + applied * 0.625) * distance,
                                     py + sin(a + applied * 0.625) * distance)
                a += applied
                for hx, hy, tx, ty, extra in hazards[i]:
                    d2 = sweep_distance2(bx - tx, by - ty, px - hx, py - hy)
                    if d2 < (34.0 + extra) ** 2:
                        weight = 1.0 - 0.52 * i / horizon
                        risk += weight * (34.0 + extra - sqrt(d2)) * (1.0 if d2 < (22.0 + extra) ** 2 else 0.16)
                for hx, hy, tx, ty in pending_shots[i]:
                    d2 = sweep_distance2(bx - tx, by - ty, px - hx, py - hy)
                    if d2 < 26.0 ** 2:
                        risk += (26.0 - sqrt(d2)) * 0.45
                if now + dt * (i + 1) >= zone["startSeconds"]:
                    m = world.margin(bx, by, ring[i])
                    if m < 24:
                        storm += 0.13 * (24 - m)
                        if active and m < 0:
                            storm += 5.0
                if i == 0 and can_fire and (now < zone["endSeconds"] - 2.5 or gap < 80.0):
                    aligned = min(abs(angle_diff(a, aim)), abs(angle_diff(heading + applied * 0.25, aim)))
                    shot_heading = a
                    shot_origin_x, shot_origin_y = bx, by
                    if time_trigger:
                        # Actions span four physics ticks. Aim from the interpolated
                        # position on the tick when the cooldown actually expires.
                        fraction = fire_step / 4
                        shot_origin_x = x + (bx - x) * fraction
                        shot_origin_y = y + (by - y) * fraction
                        shot_heading = heading + applied * fraction
                        desired = aim if is_bank else atan2(shot_y - shot_origin_y, shot_x - shot_origin_x)
                        aligned = abs(angle_diff(shot_heading, desired))
                    elif duel or field_size == 4:
                        # Evaluate heading at the actual physics step of the trigger.
                        shot_heading = heading + applied * fire_step * 0.25
                        aligned = abs(angle_diff(shot_heading, aim))
                    if aligned <= tolerance and (not is_bank or abs(move) < 0.1):
                        if is_bank or world.clear(shot_origin_x, shot_origin_y, shot_x, shot_y, SHELL):
                            cutoff = 82 if is_bank else min(76, max(39, gap * 0.52))
                            _, obstacle, _ = world.cast(shot_origin_x, shot_origin_y, cos(shot_heading), sin(shot_heading), cutoff, SHELL)
                            muzzle_safe = (not zone.get("reflectBullets") or not zone["active"] or
                                           world.margin(shot_origin_x + cos(shot_heading) * cutoff, shot_origin_y + sin(shot_heading) * cutoff, ring[0]) > SHELL)
                            if obstacle is None and muzzle_safe:
                                shot = True
                                shot_value = (16.0 if gap < 95.0 and field_size != 4 else 0.0) + max(5.0, 17.0 - gap * 0.027) + (4.0 if enemy["hp"] == 1 else 0.0)
                                if own >= me["maxBullets"] - 2 and gap > 170:
                                    shot_value *= 0.44
                px, py = bx, by
            progress = initial_gap - hypot(gx - px, gy - py)
            if initial_gap > 8:
                inertia = abs(angle_diff(nav, a))
                facing = min(inertia, pi - inertia)
            else:
                facing = 0.0
            for enemy_record, other_vx, other_vy in target_paths:
                d = hypot(px - enemy_record["x"] - other_vx * dt * horizon * 0.55,
                          py - enemy_record["y"] - other_vy * dt * horizon * 0.55)
                if d < 78:
                    spacing += (78 - d) * (0.42 if melee else (0.29 if field_size == 4 else 0.08))
            for ex0, ey0, ux, uy, shell_speed in lane_threats:
                # Score the escape from the forward shot lane at its arrival distance.
                along = (px - ex0) * ux + (py - ey0) * uy
                lateral = abs((px - ex0) * uy - (py - ey0) * ux)
                if 10 < along < 42 + shell_speed * horizon * dt:
                    spacing += max(0.0, 36.0 - lateral) * 1.5
            cost_aim = 0.0
            if target:
                cost_aim = abs(angle_diff(a, aim)) * (11.0 if gap < 215 else 5.0)
            urgency = 1.08 if margin < 40 or now > 105 else 0.50
            if field_size == 4 and melee and (not target or margin < 85):
                urgency = max(urgency, 0.8)
            navigation = 0.0 if skirmish else progress * urgency - facing * 7.0
            if field_size == 6 and melee and target and margin > 65:
                # Leave the direct line while the attacker's hull is turning.
                projected_distance = hypot(px - ex, py - ey)
                lateral = abs((px - x) * (ey - y) - (py - y) * (ex - x)) / max(1.0, gap)
                navigation += 0.30 * lateral + 0.35 * min(0.0, projected_distance - 135.0)
            if watch_reload and melee and target and not is_bank and margin > 55:
                separation = hypot(px - ex, py - ey)
                if rival_ready:
                    navigation += 0.45 * min(0.0, separation - 152.0)
                elif enemy["hp"] == 1 and own < me["maxBullets"]:
                    navigation -= 0.32 * max(0.0, separation - 108.0)
            score = navigation - risk * 5.4 - storm - spacing - cost_aim + shot_value
            if skirmish:
                # A rival turning away leaves a brief opening for a close pass.
                facing_us = abs(angle_diff(atan2(y - ey, x - ex), enemy["angle"]))
                predicted_x = ex + vx * horizon * dt * 0.65
                predicted_y = ey + vy * horizon * dt * 0.65
                separation = hypot(px - predicted_x, py - predicted_y)
                lower = DUEL_RANGE_MIN
                if watch_reload:
                    lower = (77.0 if rival_ready else 45.0) if heads_up else (108.0 if rival_ready else 38.0)
                elif faster_hull and facing_us < 0.85 and shell_count[enemy["id"]] < enemy["maxBullets"]:
                    lower = 100.0
                score -= 0.67 * max(0.0, lower - separation)
                if watch_reload:
                    upper = lower + (48.0 if rival_ready else 26.0)
                    score -= 0.65 * max(0.0, separation - upper)
                    score -= (12.0 if rival_ready else 22.0) * abs(angle_diff(a, aim))
                elif faster_hull:
                    upper = lower + 50.0
                    score -= 0.42 * max(0.0, separation - upper)
                    score -= 14.0 * abs(angle_diff(a, aim))
                elif heads_up:
                    score -= 0.80 * max(0.0, separation - 81.0)
                    score -= 14.0 * abs(angle_diff(a, aim))
                else:
                    high = 58.0 if facing_us > 0.65 or shell_count[enemy["id"]] >= enemy["maxBullets"] else 95.0
                    score -= 1.35 * max(0.0, separation - high)
                    score -= 24.0 * abs(angle_diff(a, aim))
                # Crossing the line of sight forces the other hull to turn.
                lateral = abs((px - x) * (ey - y) - (py - y) * (ex - x)) / max(1.0, gap)
                lateral_weight = 0.20 if heads_up else (0.42 if facing_us < 0.65 else 0.05)
                if heads_up:
                    lateral_weight = 0.85 if rival_ready else 0.25
                score += lateral_weight * lateral
            if not duel and target and gap < 140 and margin > 60 and now < 105:
                score += min(0.0, hypot(px - ex, py - ey) - 105) * 0.18
            if now >= 113.0:
                score -= hypot(px - world.cx, py - world.cy) * 0.35
            if initial_gap <= 8 and not target:
                score -= abs(turn) * 0.15
            if score > best[0]:
                best = (score, move, turn, shot)
    _, move, turn, fire = best
    if fire:
        _last_fire = tick + fire_step if track_trigger else tick
    return {"move": move, "turn": turn, "fire": fire}
