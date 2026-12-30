import csv, heapq, math, itertools, copy, os
from collections import deque

try:
    from google.colab import files          # only exists inside Google Colab
    IN_COLAB = True
    uploaded = files.upload()               # upload the 5 lab05_*.csv files
except ImportError:
    IN_COLAB = False

DATA_DIR = os.environ.get("LAB_DATA_DIR", "/mnt/user-data/uploads")

def data_path(name):
    """Colab keeps uploaded files in the current folder."""
    return name if IN_COLAB else os.path.join(DATA_DIR, name)

INF = float("inf")

def dijkstra_all(graph, start, steps=None):
    """Dijkstra from `start` to every node.
    graph : {node: {neighbour: cost}}
    steps : optional list; if given, one record per settled node is appended
            as (node, cost, [(neighbour, new_cost), ...]) for the hand trace.
    returns (dist, parent)
    """
    dist = {start: 0}                        # best known cost to each node
    parent = {start: None}                   # previous node on the cheapest path
    counter = itertools.count()              # tie-breaker = order of insertion
    queue = [(0, next(counter), start)]      # priority queue (cost, order, node)
    settled = set()                          # nodes whose cost is final
    while queue:
        cost, _, node = heapq.heappop(queue) # cheapest waiting node
        if node in settled:                  # old, more expensive copy -> skip
            continue
        settled.add(node)
        updated = []
        for nxt, w in graph[node].items():   # relaxation of every outgoing edge
            if nxt in settled:
                continue
            new_cost = cost + w
            if new_cost < dist.get(nxt, INF):
                dist[nxt] = new_cost
                parent[nxt] = node
                heapq.heappush(queue, (new_cost, next(counter), nxt))
                updated.append((nxt, new_cost))
        if steps is not None:
            steps.append((node, cost, updated))
    return dist, parent


def get_path(parent, node):
    """Walk back through the parent dictionary to build the path."""
    path = []
    while node is not None:
        path.append(node)
        node = parent[node]
    return path[::-1]


def bfs_path(graph, start, goal):
    """BFS (Lab 04): path with the fewest steps, efforts ignored."""
    queue = deque([[start]])
    seen = {start}
    while queue:
        path = queue.popleft()
        if path[-1] == goal:
            return path
        for nxt in graph[path[-1]]:
            if nxt not in seen:
                seen.add(nxt)
                queue.append(path + [nxt])
    return None


def bfs_hops(graph, start):
    """BFS hop count from start to every node."""
    hops = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in graph[node]:
            if nxt not in hops:
                hops[nxt] = hops[node] + 1
                queue.append(nxt)
    return hops

# %% [markdown]
# # TASK 1: Attack Path Analysis
# ## Part A: cheapest attack path

# %%
# ---- Task 1, Part A.1: build the DIRECTED graph ----
def load_attack_graph(fname):
    graph, technique, moves = {}, {}, []
    with open(fname, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            a, b = row["from"].strip(), row["to"].strip()
            w = int(row["effort_hours"])
            graph.setdefault(a, {})[b] = w     # one-way move a -> b only
            graph.setdefault(b, {})            # destination-only systems get an empty dict
            technique[(a, b)] = row["technique"].strip()
            moves.append((a, b, w))
    return graph, technique, moves

attack, technique, moves = load_attack_graph(data_path("lab05_task1_attack_graph.csv"))
print("Systems:", len(attack))
print("Moves  :", len(moves))

# %%
# ---- Task 1, Part A.2: dijkstra_all from Internet + table ----
t1_dist, t1_parent = dijkstra_all(attack, "Internet")
print(f"{'System':<20}{'Min effort (h)':>15}   Path")
print("-" * 100)
for system, d in sorted(t1_dist.items(), key=lambda kv: kv[1]):
    print(f"{system:<20}{d:>15}   {' -> '.join(get_path(t1_parent, system))}")
print("\nSystems reached:", len(t1_dist), "of", len(attack))

# %%
# ---- Task 1, Part A.3: cheapest path to the three important systems ----
def describe_path(parent, graph, tech, target, dist):
    path = get_path(parent, target)
    print(f"\nTarget: {target}")
    print("Path           :", " -> ".join(path))
    print("Total effort   :", dist[target], "hours")
    print("Number of steps:", len(path) - 1)
    for a, b in zip(path, path[1:]):
        print(f"   {a} -> {b}: {graph[a][b]} h  ({tech[(a, b)]})")

for target in ["Database-Server", "Domain-Controller", "Log-Server"]:
    describe_path(t1_parent, attack, technique, target, t1_dist)

# %%
# ---- Task 1, Part A.4: trace of the first six settled systems ----
trace = []
dijkstra_all(attack, "Internet", steps=trace)
print(f"{'Step':<5}{'System settled':<20}{'Effort':>7}   Distances updated in this step")
for i, (node, cost, updated) in enumerate(trace[:6], start=1):
    upd = ", ".join(f"{n} = {c}" for n, c in updated)
    print(f"{i:<5}{node:<20}{cost:>7}   {upd}")

# %%
# ---- Task 1, Part A.5: Dijkstra started from the Database-Server ----
d_db, p_db = dijkstra_all(attack, "Database-Server")
print("Result from Database-Server:", d_db)
print("Systems reachable:", len(d_db))

# %% [markdown]
# ## Part B: Dijkstra or BFS?

# %%
# ---- Task 1, Part B.1: BFS vs Dijkstra to the Database-Server ----
bfs_p = bfs_path(attack, "Internet", "Database-Server")
dij_p = get_path(t1_parent, "Database-Server")
cost_of = lambda p: sum(attack[a][b] for a, b in zip(p, p[1:]))
print(f"{'Algorithm':<10}{'Steps':>6}{'Effort (h)':>12}   Path")
print(f"{'BFS':<10}{len(bfs_p)-1:>6}{cost_of(bfs_p):>12}   {' -> '.join(bfs_p)}")
print(f"{'Dijkstra':<10}{len(dij_p)-1:>6}{cost_of(dij_p):>12}   {' -> '.join(dij_p)}")

# %%
# ---- Task 1, Part B.2: mistake experiment (undirected graph) ----
undirected = copy.deepcopy(attack)
for a, b, w in moves:
    undirected[b].setdefault(a, w)             # WRONG on purpose: add the reverse move
wrong_dist, _ = dijkstra_all(undirected, "Internet")
changed = [(s, t1_dist[s], wrong_dist[s]) for s in t1_dist if wrong_dist[s] != t1_dist[s]]
print("Systems whose minimum effort changed:", len(changed))
for s, old, new in sorted(changed, key=lambda x: x[1]):
    print(f"   {s:<20} directed = {old:>3} h   undirected = {new:>3} h")
print("\nSystems reached (directed)  :", len(t1_dist))
print("Systems reached (undirected):", len(wrong_dist))

# %% [markdown]
# ## Part C: Defence

# %%
# ---- Task 1, Part C.1: hardening simulation ----
def hardening(graph, start, target):
    g = copy.deepcopy(graph)
    rounds = []
    while True:
        dist, parent = dijkstra_all(g, start)
        if target not in dist:
            return rounds, g
        path = get_path(parent, target)
        edges = list(zip(path, path[1:]))
        worst = edges[0]
        for e in edges:                          # strict '>' keeps the edge closest to Internet on a tie
            if g[e[0]][e[1]] > g[worst[0]][worst[1]]:
                worst = e
        rounds.append((path, dist[target], worst, g[worst[0]][worst[1]]))
        del g[worst[0]][worst[1]]                # block the move

rounds, hardened = hardening(attack, "Internet", "Database-Server")
print(f"{'Round':<6}{'Effort':>7}  {'Move removed':<42}Cheapest path")
for i, (path, eff, (a, b), w) in enumerate(rounds, start=1):
    print(f"{i:<6}{eff:>7}  {a + ' -> ' + b + ' (' + str(w) + 'h)':<42}{' -> '.join(path)}")
print("\nRounds needed until Database-Server is unreachable:", len(rounds))
print("Efforts per round:", [r[1] for r in rounds])

# %%
# ---- Task 1, Part C.2: isolation test ----
def remove_system(graph, name):
    g = copy.deepcopy(graph)
    g.pop(name)
    for u in g:
        g[u].pop(name, None)
    return g

isolation = []
for system in attack:
    if system in ("Internet", "Database-Server"):
        continue
    g = remove_system(attack, system)
    d, _ = dijkstra_all(g, "Internet")
    new_eff = d.get("Database-Server")
    # systems that were reachable before (except the removed one) but are not any more
    lost = len([s for s in t1_dist if s != system and s not in d])
    isolation.append((system, new_eff, lost))

isolation.sort(key=lambda r: (INF if r[1] is None else r[1], r[0]))
print(f"{'Removed system':<20}{'New effort to DB':>18}{'Systems lost':>14}")
for system, eff, lost in isolation:
    print(f"{system:<20}{('unreachable' if eff is None else str(eff) + ' h'):>18}{lost:>14}")
base = t1_dist["Database-Server"]
reach = [r for r in isolation if r[1] is not None]
best = max(reach, key=lambda r: r[1])
print(f"\nOriginal effort = {base} h")
print(f"Largest increase: removing {best[0]} -> {best[1]} h  (+{best[1]-base} h)")

# %%
# ---- Task 1, Part C.3: block every move that goes directly into the Database-Server ----
into_db = [(a, b, w) for a, b, w in moves if b == "Database-Server"]
print("Moves directly into Database-Server:", len(into_db))
for a, b, w in into_db:
    print(f"   {a} -> {b}: {w} h ({technique[(a, b)]})")
g = copy.deepcopy(attack)
for a, b, w in into_db:
    del g[a][b]
d, _ = dijkstra_all(g, "Internet")
print("Database-Server reachable after blocking them all?", "Database-Server" in d)

# %% [markdown]
# # TASK 2: Malware Spread Timeline
# ## Part A: infection timeline

# %%
# ---- Task 2: load the undirected weighted graph ----
def load_network(fname_links, fname_names):
    names = {}
    with open(fname_names, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            names[row["id"].strip()] = row["name"].strip()
    graph = {n: {} for n in names}
    link_type = {}
    with open(fname_links, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            a, b, m = row["device_a"].strip(), row["device_b"].strip(), int(row["minutes"])
            graph[a][b] = m                     # connections work in both directions
            graph[b][a] = m
            link_type[frozenset((a, b))] = row["link_type"].strip()
    return graph, names, link_type

net, names, link_type = load_network(data_path("lab05_task2_network_times.csv"),
                                     data_path("lab05_task2_device_names.csv"))
print("Devices    :", len(net))
print("Connections:", sum(len(v) for v in net.values()) // 2)

SRC = "N28"                                     # Guest-Laptop-1 is infected at minute 0
t2_dist, t2_parent = dijkstra_all(net, SRC)
t2_hops = bfs_hops(net, SRC)

def name_path(parent, node):
    return " -> ".join(names[n] for n in get_path(parent, node))

# %%
# ---- Task 2, Part A.1: table of 30 devices (hops column added for Part B.1) ----
print(f"{'ID':<5}{'Device name':<20}{'Minutes':>8}{'Hops':>6}   Path (device names)")
print("-" * 120)
order = sorted(t2_dist, key=lambda n: (t2_dist[n], n))
for n in order:
    print(f"{n:<5}{names[n]:<20}{t2_dist[n]:>8}{t2_hops[n]:>6}   {name_path(t2_parent, n)}")

# %%
# ---- Task 2, Part A.2: database server and last infected device ----
print("Database-Server (N08) infected at minute:", t2_dist["N08"])
print("Path:", name_path(t2_parent, "N08"))
last = max(t2_dist, key=lambda n: t2_dist[n])
print(f"Last device infected: {last} {names[last]} at minute {t2_dist[last]}")

# %%
# ---- Task 2, Part A.3: infected_within ----
def infected_within(graph, start, minutes):
    """Devices infected within the given number of minutes (inclusive)."""
    dist, _ = dijkstra_all(graph, start)
    return sorted([n for n in dist if dist[n] <= minutes], key=lambda n: (dist[n], n))

for m in (30, 60, 90):
    inf = infected_within(net, SRC, m)
    print(f"\nAfter {m} minutes: {len(inf)} devices infected")
    if m == 30:
        for n in inf:
            print(f"   {n} {names[n]} (minute {t2_dist[n]})")

# %% [markdown]
# ## Part B: why BFS is not enough

# %%
# ---- Task 2, Part B.2: pairs with fewer hops but infected later ----
pairs = []
for x in net:
    for y in net:
        if x != y and t2_hops[x] < t2_hops[y] and t2_dist[x] > t2_dist[y]:
            pairs.append((x, y))
print("Number of pairs (X fewer hops, but infected LATER than Y):", len(pairs))
print("\nThree examples (different X devices, largest time difference first):")
best_for_x = {}
for x, y in pairs:                               # for every X keep the pair with the largest gap
    gap = t2_dist[x] - t2_dist[y]
    if x not in best_for_x or gap > best_for_x[x][0]:
        best_for_x[x] = (gap, y)
for x, (gap, y) in sorted(best_for_x.items(), key=lambda kv: -kv[1][0])[:3]:
    print(f"   X = {names[x]}: {t2_hops[x]} hops, minute {t2_dist[x]}   |   "
          f"Y = {names[y]}: {t2_hops[y]} hops, minute {t2_dist[y]}   (X is {gap} min later)")

print("\nSlowest links in the network:")
slowest = sorted(((m, a, b) for a in net for b, m in net[a].items() if a < b), reverse=True)[:4]
for m, a, b in slowest:
    print(f"   {names[a]} - {names[b]}: {m} min ({link_type[frozenset((a, b))]})")
fastest = min((m, a, b) for a in net for b, m in net[a].items() if a < b)
print(f"Fastest link: {names[fastest[1]]} - {names[fastest[2]]}: {fastest[0]} min ({link_type[frozenset(fastest[1:])]})")

# %% [markdown]
# ## Part C: the infection tree (digital forensics)

# %%
# ---- Task 2, Part C.1: infection tree (recursive print) ----
children = {n: [] for n in net}
for node, par in t2_parent.items():
    if par is not None:
        children[par].append(node)
for n in children:
    children[n].sort(key=lambda c: (t2_dist[c], c))

def print_tree(node, level=0):
    print("    " * level + f"{node} {names[node]} (minute {t2_dist[node]})")
    for c in children[node]:
        print_tree(c, level + 1)

print_tree(SRC)
print("\nDevice that infected the Database-Server:", names[t2_parent["N08"]], "(" + t2_parent["N08"] + ")")

# %%
# ---- Task 2, Part C.2: descendants ----
def count_desc(node):
    return sum(1 + count_desc(c) for c in children[node])

desc = {n: count_desc(n) for n in net}
print("Top five devices by number of descendants:")
for n in sorted(desc, key=lambda n: (-desc[n], t2_dist[n]))[:5]:
    print(f"   {n} {names[n]:<18} {desc[n]} descendants")

# %%
# ---- Task 2, Part C.3: containment test ----
containment = []
for dev in net:
    if dev == SRC:
        continue
    g = {n: {m: w for m, w in nb.items() if m != dev} for n, nb in net.items() if n != dev}
    d, _ = dijkstra_all(g, SRC)
    containment.append((dev, len(d), d.get("N08")))
containment.sort(key=lambda r: (r[1], r[0]))
print(f"{'Removed device':<24}{'(a) Infected':>13}{'(b) N08 time':>14}")
for dev, cnt, t08 in containment:
    t = "never" if t08 is None else f"{t08} min"
    print(f"{dev + ' ' + names[dev]:<24}{cnt:>13}{t:>14}")
small = [(dev, cnt) for dev, cnt, _ in containment if cnt <= 7]
print("\nDevices that stop the infection after at most 7 devices:")
for dev, cnt in small:
    print(f"   {dev} {names[dev]} -> {cnt} infected")

# %% [markdown]
# ## Part D: a time-critical decision

# %%
# ---- Task 2, Part D.1: situation at minute 40 ----
at40 = infected_within(net, SRC, 40)
print("Infected at minute 40:", len(at40))
for n in at40:
    print(f"   {n} {names[n]} (minute {t2_dist[n]})")
print("Still clean at minute 40:", len(net) - len(at40))

# %%
# ---- Task 2, Part D.2: isolate the Build-Server (N23) ----
g = {n: {m: w for m, w in nb.items() if m != "N23"} for n, nb in net.items() if n != "N23"}
d23, p23 = dijkstra_all(g, SRC)
print("Before isolation: N08 infected at", t2_dist["N08"], "min via", name_path(t2_parent, "N08"))
print("After isolating N23: N08 infected at", d23["N08"], "min via", name_path(p23, "N08"))
print("Minutes gained:", d23["N08"] - t2_dist["N08"])
print("Devices infected in total after isolation:", len(d23), "(before:", len(t2_dist), "incl. N23)")
print("Was N08 still infected before the SOC starts (minute 40)?", d23["N08"] <= 40)

# %%
# ---- Task 2, Part D.3: what-if cases for the recommendation ----
# Isolating a device at minute 40 gives the same result as removing it from the start
# if the device is infected AFTER minute 40 (it is still clean when the SOC acts).
def remove_devices(graph, devices):
    return {n: {m: w for m, w in nb.items() if m not in devices} for n, nb in graph.items() if n not in devices}

print("Neighbours of the Database-Server and the minute they are infected:")
for n in net["N08"]:
    print(f"   {n} {names[n]}: minute {t2_dist[n]}")

print(f"\n{'Devices isolated at minute 40':<40}{'N08 infected at':>16}{'Devices infected':>18}")
for cut in [[], ["N23"], ["N23", "N18"], ["N23", "N18", "N09"], ["N08"]]:
    d, _ = dijkstra_all(remove_devices(net, cut), SRC)
    label = ", ".join(cut) if cut else "(nothing)"
    t = d.get("N08")
    print(f"{label:<40}{('never' if t is None else str(t) + ' min'):>16}{len(d):>18}")
print("\nEarly containment at the very start (for comparison):")
for cut in (["N27"], ["N15"], ["N04"]):
    d, _ = dijkstra_all(remove_devices(net, cut), SRC)
    print(f"   isolate {cut[0]} {names[cut[0]]:<14} -> {len(d)} device(s) infected")

# %% [markdown]
# # TASK 3: Incident-Response Dispatch with A*
# ## Part A: data and heuristic

# %%
# ---- Task 3, Part A.1: load roads + coordinates ----
def load_roads(fname_roads, fname_coords):
    graph, coords = {}, {}
    with open(fname_roads, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            a, b, km = row["origin"].strip(), row["destination"].strip(), float(row["distance"])
            graph.setdefault(a, {})[b] = km     # roads work in both directions
            graph.setdefault(b, {})[a] = km
    with open(fname_coords, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            coords[row["city"].strip()] = (float(row["latitude"]), float(row["longitude"]))
    return graph, coords

roads_graph, coordinates = load_roads(data_path("lab05_task3_pakistan_roads.csv"),
                                      data_path("lab05_task3_city_coordinates.csv"))
n_roads = sum(len(v) for v in roads_graph.values()) // 2
print("Cities:", len(roads_graph), "| Roads:", n_roads, "| Coordinates:", len(coordinates))

def haversine(city1, city2):
    """Straight-line distance in km between two cities (Haversine formula)."""
    lat1, lon1 = map(math.radians, coordinates[city1])
    lat2, lon2 = map(math.radians, coordinates[city2])
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(min(1, a)))

print("\nStraight-line distance to Quetta:")
for c in ["Lahore", "Multan", "Karachi", "Islamabad", "Peshawar"]:
    print(f"   {c:<12}{haversine(c, 'Quetta'):>8.1f} km")

# %%
# ---- Task 3, Part A.2: admissibility check ----
violations = []
for a in roads_graph:
    for b, km in roads_graph[a].items():
        if a < b and haversine(a, b) > km:
            violations.append((a, b, km, haversine(a, b)))
print("Roads whose straight-line distance is GREATER than the road distance:", len(violations))
for v in violations:
    print("  ", v)
ratios = sorted((haversine(a, b) / km, a, b, km) for a in roads_graph for b, km in roads_graph[a].items() if a < b)
print("\nTightest roads (straight line / road distance):")
for r, a, b, km in ratios[-3:][::-1]:
    print(f"   {a} - {b}: {haversine(a, b):.1f} km straight vs {km:.0f} km road  (ratio {r:.3f})")

# stronger check: straight line <= TRUE shortest road distance for EVERY pair of cities
bad = 0
for goal in roads_graph:
    true_d, _ = dijkstra_all(roads_graph, goal)
    for c in roads_graph:
        if haversine(c, goal) > true_d[c] + 1e-9:
            bad += 1
n = len(roads_graph)
print(f"\nCity pairs where straight line > true shortest road distance: {bad} of {n * (n - 1)}")

# %% [markdown]
# ## Part B: Dijkstra against A*
# One function `search` does both: with h = 0 it is Dijkstra, with Haversine it is A*.

# %%
def search(graph, start, goal, heuristic, order=None):
    """A* search. Returns (path, distance, number_of_expanded_cities).
    heuristic(city, goal) -> estimated remaining km. order: optional list that
    receives the cities in the order they were expanded (for the map)."""
    counter = itertools.count()                  # ties: first inserted (dataset order) first
    queue = [(heuristic(start, goal), next(counter), 0, start, [start])]
    best = {start: 0}
    expanded = 0
    while queue:
        f, _, g, city, path = heapq.heappop(queue)
        if g != best.get(city):                  # outdated queue entry
            continue
        expanded += 1
        if order is not None:
            order.append(city)
        if city == goal:
            return path, g, expanded
        for nxt, km in graph[city].items():
            new_g = g + km
            if new_g < best.get(nxt, INF):
                best[nxt] = new_g
                heapq.heappush(queue, (new_g + heuristic(nxt, goal), next(counter), new_g, nxt, path + [nxt]))
    return None, None, expanded

h_zero = lambda c, goal: 0                       # h = 0  -> Dijkstra
h_hav = haversine                                # admissible -> A*
h_double = lambda c, goal: 2 * haversine(c, goal)  # over-estimates!

trips = [("Lahore", "Quetta"), ("Islamabad", "Quetta"), ("Karachi", "Lahore"),
         ("Peshawar", "Quetta"), ("Sialkot", "Sukkur")]

# sanity check against the manual: Mardan -> Quetta (Dijkstra 22, A* 10, 1050 km)
_, dk, ed = search(roads_graph, "Mardan", "Quetta", h_zero)
_, ak, ea = search(roads_graph, "Mardan", "Quetta", h_hav)
print(f"Check with manual (Mardan -> Quetta): Dijkstra {dk:.0f} km / {ed} expanded, A* {ak:.0f} km / {ea} expanded")

# %%
# ---- Task 3, Part B.2: five trips ----
print(f"{'Trip':<24}{'Dist (km)':>10}{'Exp. Dijkstra':>15}{'Exp. A*':>9}{'Saving %':>10}   Route")
savings, same = [], True
t3_results = {}
for s, g_ in trips:
    pd_, dd, ed = search(roads_graph, s, g_, h_zero)
    pa, da, ea = search(roads_graph, s, g_, h_hav)
    same &= abs(dd - da) < 1e-9
    sav = 100 * (ed - ea) / ed
    savings.append(sav)
    t3_results[(s, g_)] = (pa, da, ed, ea, sav, pd_)
    print(f"{s + ' -> ' + g_:<24}{da:>10.0f}{ed:>15}{ea:>9}{sav:>10.1f}   {' -> '.join(pa)}")
print("\nSame distance from both algorithms for all trips?", same)
print(f"Average saving in expanded cities: {sum(savings)/len(savings):.1f} %")

# %%
# ---- Task 3, Part B.3 (bonus): map of expanded cities, Lahore -> Quetta ----
import matplotlib.pyplot as plt

def draw_map(ax, heuristic, title, start="Lahore", goal="Quetta"):
    order = []
    path, dist, exp = search(roads_graph, start, goal, heuristic, order)
    for a in roads_graph:                         # grey roads
        for b in roads_graph[a]:
            if a < b:
                ax.plot([coordinates[a][1], coordinates[b][1]], [coordinates[a][0], coordinates[b][0]], color="#cccccc", lw=1, zorder=1)
    for a, b in zip(path, path[1:]):              # red route
        ax.plot([coordinates[a][1], coordinates[b][1]], [coordinates[a][0], coordinates[b][0]], color="red", lw=3, zorder=2)
    for c, (lat, lon) in coordinates.items():
        ax.scatter(lon, lat, s=70, color="#4a90d9" if c in order else "#eeeeee", edgecolor="black", zorder=3)
        ax.annotate(c, (lon, lat), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_title(f"{title}: {exp} cities expanded, {dist:.0f} km")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")

fig, axes = plt.subplots(1, 2, figsize=(15, 7))
draw_map(axes[0], h_zero, "Dijkstra (h = 0)")
draw_map(axes[1], h_hav, "A* (Haversine)")
plt.tight_layout()
plt.savefig("task3_map_lahore_quetta.png", dpi=130)
plt.show()

# %% [markdown]
# ## Part C: what happens when the heuristic is wrong?

# %%
print(f"{'Trip':<24}{'h=Haversine':>12}{'h=2xHav.':>10}{'Extra km':>10}{'Shortest?':>11}{'Exp.A*':>8}{'Exp.2xH':>9}   Route with 2xHaversine")
t3c = {}
for s, g_ in trips:
    pa, da, ea = search(roads_graph, s, g_, h_hav)
    pw, dw, ew = search(roads_graph, s, g_, h_double)
    t3c[(s, g_)] = (da, dw, dw - da, ea, ew, pw)
    print(f"{s + ' -> ' + g_:<24}{da:>12.0f}{dw:>10.0f}{dw-da:>10.0f}{('Yes' if dw == da else 'NO'):>11}{ea:>8}{ew:>9}   {' -> '.join(pw)}")

# %% [markdown]
# ## Part D: closed roads and weak points

# %%
# ---- Task 3, Part D.1: close each road of the best Lahore -> Quetta route ----
best_path, best_km, _ = search(roads_graph, "Lahore", "Quetta", h_hav)
print("Best route:", " -> ".join(best_path), f"({best_km:.0f} km)\n")
closures = []
for a, b in zip(best_path, best_path[1:]):
    g = copy.deepcopy(roads_graph)
    del g[a][b]; del g[b][a]                      # road closed in both directions
    p, d, _ = search(g, "Lahore", "Quetta", h_hav)
    closures.append((f"{a} - {b}", p, d, None if d is None else d - best_km))
    print(f"Road closed: {a} - {b}")
    if p:
        print(f"   New best route: {' -> '.join(p)}")
        print(f"   Distance: {d:.0f} km   Extra: +{d - best_km:.0f} km")
    else:
        print("   No route!")

# %%
# ---- Task 3, Part D.2: cities with only one road ----
print("Cities with only one road:")
for c, nb in roads_graph.items():
    if len(nb) == 1:
        (only, km), = nb.items()
        print(f"   {c} (only road: {only}, {km:.0f} km)")
        g = copy.deepcopy(roads_graph)
        del g[c][only]; del g[only][c]
        reach, _ = dijkstra_all(g, "Islamabad")
        print(f"   After closing it, can Islamabad still reach {c}? {c in reach}")
