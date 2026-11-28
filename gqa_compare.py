"""Compare two four-core NoC/memory configurations on one frozen GQA capture."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import difflib
import hashlib
import json
from math import prod
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import yaml

from placement import choose_cores

ROOT = Path(__file__).resolve().parent
NETWORK = re.compile(r"^(\s*network_file\s*=\s*)([^\r\n#;]+)([ \t]*(?:[#;][^\n]*)?)$", re.MULTILINE)


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(path, dest, baseline=None):
    if path.suffix.lower() in (".yaml", ".yml", ".icnt", ".net") and baseline:
        config = read_json(baseline)
        parent = baseline.parent
    elif path.suffix.lower() == ".json":
        config = read_json(path)
        parent = path.parent
    else:
        raise ValueError(f"{path}: use a baseline hardware JSON and a candidate JSON, .icnt, .net or RAMULATOR YAML")
    base = read_json(ROOT / "hardware/hardware.json")
    required = {"num_cores": 4, "core_freq": 940, "precision": 4, "dram_channels": 2,
                "dram_req_size": 32, "dram_num_partitions": 1, "icnt_node_per_core": 1,
                "dram_type": "ramulator2", "icnt_type": "booksim2"}
    for key, value in required.items():
        if config.get(key) != value:
            raise ValueError(f"{path}: this fixture expects {key}={value}")
    changeable = {"icnt_freq", "dram_freq", "dram_config_path", "icnt_config_path"}
    different = [key for key in (base.keys() | config.keys()) - changeable if base.get(key) != config.get(key)]
    if different:
        raise ValueError(f"{path}: unsupported change to fixed architecture fields: {sorted(different)}")
    for key in ("icnt_freq", "dram_freq"):
        if type(config.get(key)) is not int or not 0 < config[key] <= 1000000:
            raise ValueError(f"{path}: {key} must be positive integer MHz with a nonzero simulator tick")
    ext = path.suffix.lower()
    icnt = (path if ext == ".icnt" else parent / config["icnt_config_path"]).resolve(strict=True)
    memory = (path if ext in (".yaml", ".yml") else parent / config["dram_config_path"]).resolve(strict=True)
    ini = icnt.read_text()
    fields = {k.strip(): v.strip() for k, v in (s.split("=", 1) for s in ini.splitlines() if "=" in s)}
    if fields.get("topology") != "anynet" or fields.get("subnets") != "1":
        raise ValueError(f"{icnt}: this runner accepts one BookSim anynet subnet")
    refs = list(NETWORK.finditer(ini))
    if len(refs) != 1:
        raise ValueError(f"{icnt}: expected one network_file entry")
    network = (path if ext == ".net" else icnt.parent / refs[0].group(2).strip()).resolve(strict=True)
    endpoints = [int(v) for v in re.findall(r"\bnode\s+(\d+)", network.read_text())]
    if sorted(endpoints) != list(range(6)):
        raise ValueError(f"{network}: expected core endpoints 0..3 and memory endpoints 4,5 once each")
    try:
        ramulator = yaml.safe_load(memory.read_text())
        memsys = ramulator["MemorySystem"]
        channel_count = memsys["DRAM"]["org"]["channel"]
        if ramulator["Frontend"]["impl"] != "GEM5" or channel_count != 1:
            raise ValueError(f"{memory}: use GEM5 and one DRAM channel per instantiated controller")
    except (yaml.YAMLError, KeyError, TypeError) as exc:
        raise ValueError(f"{memory}: expected self-contained Ramulator YAML with a frontend and channel count") from exc
    dest.mkdir()
    shutil.copyfile(memory, dest / "memory.yaml")
    shutil.copyfile(network, dest / "network.net")
    (dest / "booksim.icnt").write_text(NETWORK.sub("network_file = network.net", ini))
    portable = dict(config, icnt_config_path="booksim.icnt", dram_config_path="memory.yaml")
    save_json(dest / "hardware.json", portable)
    active = dict(portable, icnt_config_path=str(dest / "booksim.icnt"), dram_config_path=str(dest / "memory.yaml"))
    save_json(dest / "active.json", active)
    return {**portable, "booksim_sha256": digest(dest / "booksim.icnt"),
            "network_sha256": digest(dest / "network.net"), "ramulator_sha256": digest(dest / "memory.yaml")}


def graph_id(capture, manifest):
    h = hashlib.sha256()
    for file in [capture / "manifest.json", *(capture / key / name for step in manifest["steps"]
                 for key in step["kernels"] for name in ("tile_graph.onnx", "attribute.json"))]:
        h.update(f"{file.relative_to(capture)} {digest(file)}\n".encode())
    return h.hexdigest()


def plan_placement(capture, manifest, hardware, dest):
    import onnx
    from onnx.helper import get_attribute_value
    # Each 512-byte FP32 row is aligned to an even 32-byte line. In the
    # validated two-channel IPOLY layout each pair of lines splits evenly.
    cores = choose_cores(hardware, ((1, 1), (1, 1)))
    dest.mkdir()
    offset = 0
    plan = {}
    for step in manifest["steps"]:
        length = step["pos"] + 1
        pitch = 512 * (manifest["capacity"] if manifest["mode"] == "slots" else length)
        group_bases = {base + g*pitch: (tensor, g) for tensor, base in zip(("K","V"), step["output_bases"]) for g in range(2)}
        if len(group_bases) != 4 or any(b % 64 for b in group_bases):
            raise ValueError("capture does not satisfy group alignment and separation")
        found = []
        for key in step["kernels"]:
            folder = capture / key
            graph = onnx.load(folder / "tile_graph.onnx").graph
            attrs = read_json(folder / "attribute.json")
            loops = []
            body = set()
            outer = True
            for node in graph.node:
                meta = {a.name: get_attribute_value(a) for a in node.attribute}
                if node.op_type == "loop_index_node" and outer:
                    outer = meta["torchsim_loop_type"] == b"outer_loop"
                    if outer:
                        loops.append(len(range(meta["torchsim_start"], meta["torchsim_end"], meta["torchsim_stride"])))
                if node.op_type == "load_node" and "mm" in graph.name:
                    arg = meta["torchsim_base_addr"].decode()
                    addr = attrs["address_info"].get(arg)
                    if addr in group_bases:
                        body.add(group_bases[addr])
            count = prod(loops)
            if body:
                if len(body) != 1 or "subgraph_map" in attrs:
                    raise ValueError(f"ambiguous upstream placement at {key}")
                tensor, group = body.pop()
                found.append((tensor, group))
                core = cores[group]
                ids = list(range(offset, offset + count))
                attrs["subgraph_map"] = {str(i): core for i in ids}
                save_json(dest / f"{key}.json", attrs)
                plan[key] = dict(tensor=tensor, group=group, core=core, subgraph_ids=ids)
            offset += count
        if sorted(found) != [("K",0), ("K",1), ("V",0), ("V",1)]:
            raise ValueError(f"could not identify exactly four attention body kernels at length {length}: {found}")
    return plan


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay_case(run, capture, manifest, policy, keep_dma):
    run = run.resolve()
    hardware = read_json(run / "active.json")
    binary = ROOT / "bin/Simulator-gqa"
    dest = run / "replay"
    overrides = run / "placement"
    cmd = [sys.executable, str(ROOT / "replay.py"), str(capture), str(binary), str(run / "active.json"), str(dest)]
    plan = {}
    if policy == "topology":
        plan = plan_placement(capture, manifest, hardware, overrides)
        cmd.extend(["--overrides", str(overrides)])
    save_json(run / "prediction.json", {"policy": policy, "kernels": plan})
    env = dict(os.environ)
    env.pop("PYTHONOPTIMIZE", None)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(ROOT / "bin"), env.get("LD_LIBRARY_PATH")]))
    commands = [cmd, [sys.executable, str(ROOT / "audit_attention.py"), str(capture), str(dest)]]
    if manifest["mode"] == "matched":
        commands.append([sys.executable, str(ROOT / "audit_history.py"), str(capture), str(dest)])
    with (run / "runner.log").open("w") as log:
        for task in commands:
            subprocess.run(task, cwd=run, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    with (dest / "steps.csv").open() as f:
        steps = list(csv.DictReader(f))
    if len(steps) != 4 or any(row["dma_contract_pass"] != "True" for row in steps):
        raise ValueError(f"DMA address check failed; see {dest/'steps.csv'}")
    kernels = [k for step in manifest["steps"] for k in step["kernels"]]
    active = defaultdict(set)
    channels = Counter()
    links = Counter()
    with (dest / "sim.log").open() as log:
        for line in log:
            fields = line.rstrip().split(",")
            if fields[0] == "CORE_LAST":
                active[kernels[int(fields[1])]].add(int(fields[2]))
            elif fields[0] == "DRAM":
                channels[int(fields[2]), int(fields[3])] += int(fields[4])
            elif fields[0] == "LINK":
                links[int(fields[2]), int(fields[3])] += int(fields[5])
    if not links or set(ch for ch, _ in channels) != {0,1}:
        raise ValueError(f"controller or NoC counters missing in {dest/'sim.log'}")
    for direction, name in enumerate(("total_dma_read_bytes", "total_dma_write_bytes")):
        issued = sum(int(row[name]) for row in steps)
        received = sum(channels[channel, direction] for channel in (0, 1)) * hardware["dram_req_size"]
        if issued != received:
            raise ValueError(f"{name}: injected {issued} bytes, controllers received {received}")
    for key, placement in plan.items():
        if active[key] != {placement["core"]}:
            raise ValueError(f"{key}: predicted core {placement['core']}, observed {sorted(active[key])}")
    if plan:
        table(run / "placement_audit.csv", [dict(kernel=k, group=v["group"], tensor=v["tensor"], predicted_core=v["core"],
              measured_active_core=next(iter(active[k])), subgraphs=len(v["subgraph_ids"])) for k,v in plan.items()])
    table(run / "channels.csv", [dict(channel=ch, reads=channels[ch,0], writes=channels[ch,1]) for ch in range(2)])
    table(run / "links.csv", [dict(source=s, destination=d, flits=count) for (s,d),count in sorted(links.items())])
    if not keep_dma:
        (dest / "dma.bin").unlink()
    return steps


def compare_traffic(out):
    pairs = []
    for side in ("A", "B"):
        counters = {}
        with (out / side / "links.csv").open() as f:
            for row in csv.DictReader(f):
                counters[("link", f"{row['source']}->{row['destination']}", "flits")] = int(row["flits"])
        with (out / side / "channels.csv").open() as f:
            for row in csv.DictReader(f):
                for event in ("reads", "writes"):
                    counters[("controller", row["channel"], event)] = int(row[event])
        pairs.append(counters)
    first, second = pairs
    rows = []
    for key in sorted(first.keys() | second.keys()):
        a, b = first.get(key, 0), second.get(key, 0)
        rows.append(dict(resource=key[0], id=key[1], counter=key[2], A=a, B=b, delta_B_minus_A=b-a))
    table(out / "traffic.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, default=ROOT / "hardware/hardware.json")
    p.add_argument("--candidate", type=Path, required=True, help="hardware JSON, BookSim .icnt, anynet .net or Ramulator YAML")
    p.add_argument("--length", type=int, choices=(128,4096), default=128, help="first effective length of four steps")
    p.add_argument("--workload", choices=("slots","matched"), default="slots")
    p.add_argument("--policy", choices=("default","topology"), default="default")
    p.add_argument("--keep-dma", action="store_true")
    p.add_argument("--out", type=Path, required=True, help="new result directory")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    capture = ROOT / "captures" / f"{args.workload}-{args.length}"
    manifest = read_json(capture / "manifest.json")
    identity = graph_id(capture, manifest)
    cases = {"A": args.baseline.resolve(), "B": args.candidate.resolve()}
    inputs = {label: snapshot(path, out / label, cases["A"] if label == "B" else None)
              for label,path in cases.items()}
    diffs = {key: [inputs["A"][key], inputs["B"][key]] for key in inputs["A"] if inputs["A"][key] != inputs["B"][key]}
    save_json(out / "inputs.json", dict(workload=args.workload, first_length=args.length, policy=args.policy,
              capture_sha256=identity, simulator_sha256=digest(ROOT / "bin/Simulator-gqa"), ramulator_binary_sha256=digest(ROOT / "bin/libramulator.so"),
              profiles=inputs, changed_fields=diffs))
    with (out / "config.diff").open("w") as report:
        for name in ("hardware.json", "booksim.icnt", "network.net", "memory.yaml"):
            before, after = [(out / label / name).read_text().splitlines() for label in cases]
            for line in difflib.unified_diff(before, after, f"A/{name}", f"B/{name}", lineterm=""):
                print(line, file=report)
    print("Changed settings:", ", ".join(diffs) or "(identical)", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay_case, out / case, capture, manifest, args.policy, args.keep_dma) for case in cases]
        a, b = [job.result() for job in jobs]
    if graph_id(capture, manifest) != identity:
        raise ValueError("capture changed during comparison")
    compare_traffic(out)
    pairs = [(row["length"], row, other) for row,other in zip(a,b) if row["length"] == other["length"]]
    if len(pairs) != 4:
        raise ValueError("cannot pair decode steps")
    fields = ("cycles", "write_bytes", "read_bytes", "total_dma_read_bytes", "total_dma_write_bytes")
    totals = [{key: sum(int(row[key]) for row in rows) for key in fields} for rows in (a,b)]
    comparison = []
    for length, first, second in [*pairs, ("four_steps", *totals)]:
        row = {"effective_length": length}
        for key in fields:
            row["A_" + key], row["B_" + key] = int(first[key]), int(second[key])
        saved = row["A_cycles"] - row["B_cycles"]
        row.update(cycles_saved=saved, cycle_reduction_pct=round(100*saved/row["A_cycles"],5))
        comparison.append(row)
    table(out / "comparison.csv", comparison)
    print(f"Four steps: {totals[0]['cycles']:,} -> {totals[1]['cycles']:,} core cycles ({comparison[-1]['cycle_reduction_pct']:+.2f}% reduction)")
    print(out / "comparison.csv")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Comparison failed: {exc}")
