# DecodeScope

[简体中文](README.zh-CN.md)

DecodeScope measures how changes to the on-chip network or memory system affect Transformer decoding. It replays the same PyTorchSim-compiled grouped-query attention (GQA) decoder block on two four-core configurations. Supply a BookSim topology or a Ramulator2 memory configuration to compare cycles per token, transactions at each memory controller, and flits on each directed link.

[Download v0.1 for Linux x86-64](https://github.com/cute567/DecodeScope/releases/download/v0.1/DecodeScope-v0.1-linux-x86_64.zip) · [Release notes](https://github.com/cute567/DecodeScope/releases/tag/v0.1) · [Measured results](results.csv)

## Quick start

The release includes the simulator, compiled graphs, and example configurations. Replay runs on Linux x86-64 without Docker. The bundled binaries require `GLIBC_2.38` and `GLIBCXX_3.4.32`. The Python dependencies were tested with Python 3.12, NumPy 1.26.4, and ONNX 1.17.0.

If you downloaded the release, extract the ZIP with `unzip` and enter `gqa-hardware-compare/`. If you cloned the repository, run `bash prepare_replay.sh` in the repository root to download and verify the replay assets.

Run these commands in the directory containing `gqa_compare.py`. Choose a new output directory for each run.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python gqa_compare.py --candidate hardware/dram-2x.json --out run-dram
```

This example changes the DRAM driver clock from 940 to 1,880 MHz. Both runs use the same HBM2 timing file, 940 MHz core and network clocks, and default dispatch. Across effective lengths 128–131, the candidate takes **3,882,352 cycles** against **3,979,811 cycles** for the baseline, a **2.45% reduction**.

## Compare hardware configurations

The default baseline is `hardware/hardware.json`. Pass the candidate file with `--candidate`.

| File | What it changes |
| --- | --- |
| `.net` | BookSim AnyNet routers, links, and endpoint connections |
| `.icnt` | BookSim settings and the referenced topology |
| `.yaml` or `.yml` | Ramulator2 memory settings, with the baseline DRAM driver clock |
| `.json` | Clock, network, and memory settings together. Use `--baseline` to supply another baseline JSON. |

Paths in a hardware JSON file are relative to that file. BookSim resolves `network_file` relative to its `.icnt` file. Both accept absolute paths.

To compare controller endpoint placements at effective lengths 4,096–4,099, use the same topology-aware core selection policy on both systems.

```bash
.venv/bin/python gqa_compare.py --candidate hardware/swapped.net --length 4096 --policy topology --out run-endpoints
```

The default workload, `slots`, appends each token's keys and values to a preallocated cache. To test memory timing with the same attention implementation and a cache rebuilt at each step, run:

```bash
.venv/bin/python gqa_compare.py --candidate hardware/hbm-2gbps.yaml --workload matched --out run-memory
```

Both configurations start with the same history, workload, effective length (128 or 4,096), and dispatch policy. Each starts a fresh simulator and retains memory and network state across four steps. The cycle count covers the first decoder kernel through the end of step four. Compilation, host runtime, and one-time cache initialization fall outside this window.

## Read the results

| Output | What to look for |
| --- | --- |
| `config.diff` | Differences between the effective configurations for baseline A and candidate B. |
| `comparison.csv` | Core cycles, persistent K/V traffic, and total DMA bytes per step. The `four_steps` row gives the total. A positive `cycle_reduction_pct` means B used fewer cycles, relative to A. |
| `traffic.csv` | Read and write transactions at each controller and flits on each directed router link. A flit traversing two links is counted once on each link. |
| `A/replay/`, `B/replay/` | Per-kernel and per-step measurements in `kernels.csv` and `steps.csv`. |
| `A/placement_audit.csv`, `B/placement_audit.csv` | Predicted and observed active cores for each mapped attention kernel under `--policy topology`. Each side's `prediction.json` records the mapping before replay. |
| `inputs.json` | Graph, attribute, simulator, library, and configuration hashes for reproducing the comparison. Each side also saves its effective hardware files. |

Replay checks DMA byte totals against controller transactions and checks the addresses used for the K/V prefix, tail reads, and new-slot writes. The `matched` workload also checks history reconstruction. A failed check stops the run and preserves its logs. Use `--keep-dma` to keep packet traces after a successful run. Numerical comparisons come from the CPU reference at capture time.

## Hardware and placement

The supplied graphs use FP32, eight query heads, two K/V groups, and a head dimension of 128. The hardware has four compute cores, two memory controllers, interleaved addressing, and 32-byte DRAM requests. The examples use HBM2 with FRFCFS scheduling and one single-channel Ramulator2 instance per controller.

In the supplied single-subnet AnyNet configurations, endpoints 0–3 are cores and 4–5 are controllers. The topology policy selects a core for each K/V group before replay. It scores placements using the busiest projected return link, total flit-hops, and traffic on paths between controllers. It applies to each group's QK and AV body kernels. Tail copies and the rest of the decoder use default dispatch. The policy supports the supplied shortest-path line topologies without explicit link delays.

## Source

| File | Role |
| --- | --- |
| [gqa_compare.py](gqa_compare.py) | Loads configurations, runs both simulations, and writes the comparison. |
| [placement.py](placement.py) | Selects cores before replay. |
| [replay.py](replay.py) | Drives the simulator and collects DMA and cycle measurements. |
| [audit_attention.py](audit_attention.py) | Checks reads of the valid cache prefix and tail. |
| [audit_history.py](audit_history.py) | Checks read and write addresses during history reconstruction. |

The graphs were captured with [PyTorchSim](https://github.com/PSAL-POSTECH/PyTorchSim) at commit `5ec17ff2d18c08d10ae4bf5b101cd9e131a3fba3`. The bundled simulator includes address-unit corrections, BookSim link counters, and DMA tracing. Dependency notices are in the release archive's `notices/` directory.
