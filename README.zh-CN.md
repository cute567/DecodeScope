# DecodeScope

[English](README.md)

DecodeScope 用同一份 PyTorchSim 编译的 GQA decoder 图比较两套四核硬件配置。提供一份候选 NoC 拓扑、BookSim 配置或 Ramulator2 配置，即可与内置基线连续回放四个解码步，查看每步周期、两个内存控制器的读写次数和每条有向链路的 flit 数。

**[下载 v0.1 完整工具包](https://github.com/cute567/DecodeScope/releases/download/v0.1/DecodeScope-v0.1-linux-x86_64.zip)** · [版本说明](https://github.com/cute567/DecodeScope/releases/tag/v0.1) · [实测结果](results.csv)

## 快速开始

在 Linux x86-64 上运行。已验证 Python 3.12；随包模拟器需要提供 `GLIBC_2.38` 的 glibc 和提供 `GLIBCXX_3.4.32` 的 libstdc++。回放已有编译图无需 Docker。

**从发布包开始**，用 `unzip` 解压后进入 `gqa-hardware-compare` 目录。**从源码开始**，在克隆的仓库根目录运行以下命令。它从 v0.1 Release 下载模拟器、编译图和硬件样例，核对 SHA-256 并保留已有配置。

```bash
bash prepare_replay.sh
```

两种方式都在含有 `gqa_compare.py` 的目录中依次运行以下命令。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python gqa_compare.py --candidate hardware/dram-2x.json --out run-dram
```

这个例子只把 DRAM 驱动时钟从 940 提至 1,880 MHz。默认派发下，有效长度 128–131 的四步核周期从 **3,979,811** 降到 **3,882,352**，减少 **2.45%**。每次回放请为 `--out` 指定一个新目录。

## 比较自己的硬件配置

| 传给 `--candidate` 的文件 | 比较内容 |
|---|---|
| `.net` | 更换 BookSim AnyNet 拓扑或端点连接 |
| `.icnt` | 更换 BookSim 配置及其引用的拓扑 |
| `.yaml` / `.yml` | 更换 Ramulator2 内存配置 |
| `.json` | 使用完整候选硬件配置，也可用 `--baseline` 指定基线 |

例如，以下命令让 A、B 都使用拓扑感知选核，对比交换两个控制器端点前后的 4,096–4,099 token 四步解码。

```bash
.venv/bin/python gqa_compare.py --candidate hardware/swapped.net --length 4096 --policy topology --out run-endpoints
```

默认工作负载 `slots` 原位追加 KV；`--workload matched` 使用相同注意力实现并逐步重建历史。支持起始有效长度 128 和 4096。v0.1 已验证四核、双控制器、32 B 请求、FP32 和交错寻址；拓扑感知选核适用于随包验证的线型最短路拓扑。

## 读结果

1. 打开 `config.diff`，核对两组实际使用的硬件配置差异。
2. 查看 `comparison.csv` 的逐步周期和末行 `four_steps`。正的 `cycle_reduction_pct` 表示候选 B 比基线 A 少用周期。
3. 用 `traffic.csv` 检查控制器读写和有向链路 flit 数。使用 `--policy topology` 时，`A/placement_audit.csv` 和 `B/placement_audit.csv` 还会列出各注意力主体 kernel 的预测核与实测活跃核。

## 源码

[gqa_compare.py](gqa_compare.py) 读取配置并组织 A/B 回放，[placement.py](placement.py) 在回放前选核，[replay.py](replay.py) 驱动模拟器并汇总 DMA 和周期。[audit_attention.py](audit_attention.py) 核对有效前缀与尾行的实际读取，[audit_history.py](audit_history.py) 核对历史重建的读写地址。

编译图基于 PyTorchSim 提交 `5ec17ff2d18c08d10ae4bf5b101cd9e131a3fba3`。发布包的 `notices/` 目录包含随附依赖的许可声明。[上游 PyTorchSim](https://github.com/PSAL-POSTECH/PyTorchSim)
