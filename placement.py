"""One core per group on the validated four-core line network."""
from collections import Counter, deque
from itertools import permutations
from pathlib import Path


def config_path(value, parent):
    path = Path(value)
    return path if path.is_absolute() else parent / path


def line_topology(hardware):
    if (hardware["num_cores"], hardware["dram_channels"], hardware["dram_req_size"],
            hardware["icnt_node_per_core"]) != (4, 2, 32, 1):
        raise ValueError("expected four cores, two controllers, one port per core and 32 B lines")
    config = Path(hardware["icnt_config_path"])
    fields = dict(line.split("=", 1) for line in config.read_text().splitlines() if "=" in line)
    fields = {key.strip(): value.strip() for key, value in fields.items()}
    if fields.get("topology") != "anynet" or fields.get("routing_function") != "min":
        raise ValueError("expected BookSim anynet minimal routing")
    network = config_path(fields["network_file"], config.parent)
    edges, endpoints = {}, {}
    for line in network.read_text().splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] != "router" or len(tokens) % 2:
            raise ValueError(f"unsupported anynet row {line!r}")
        router = int(tokens[1])
        edges.setdefault(router, set())
        for kind, pos in zip(tokens[2::2], tokens[3::2]):
            other = int(pos)
            if kind == "router":
                edges[router].add(other)
                edges.setdefault(other, set()).add(router)
            elif kind == "node" and other not in endpoints:
                endpoints[other] = router
            else:
                raise ValueError(f"invalid endpoint {kind} {other}")
    if set(endpoints) != set(range(6)) or max(map(len, edges.values())) != 2:
        raise ValueError("expected a line with endpoints 0–5")
    if sum(map(len, edges.values())) != 2 * (len(edges) - 1):
        raise ValueError("expected unique routes in a connected line")
    return edges, endpoints, network


def route(edges, source, target):
    todo = deque([(source, ())])
    seen = {source}
    while todo:
        node, path = todo.popleft()
        if node == target:
            return path
        for neighbor in edges[node] - seen:
            seen.add(neighbor)
            todo.append((neighbor, (*path, (node, neighbor))))
    raise ValueError("disconnected topology")


def choose_cores(hardware, weights):
    edges, endpoints, _ = line_topology(hardware)
    backbone = frozenset(frozenset(edge) for edge in route(edges, endpoints[4], endpoints[5]))
    def score(pair):
        links = Counter()
        on_backbone = 0
        for group, core in enumerate(pair):
            for channel, weight in enumerate(weights[group]):
                if weight:
                    for edge in route(edges, endpoints[channel + 4], endpoints[core]):
                        links[edge] += weight
                        on_backbone += weight * (frozenset(edge) in backbone)
        return max(links.values(), default=0), sum(links.values()), on_backbone, pair

    selected = min(permutations(range(4), 2), key=score)
    return selected
