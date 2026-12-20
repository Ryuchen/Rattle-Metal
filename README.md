# Rattle-Metal

在 Apple Silicon 上开发和验证 Metal 算子。用 Rattle 的 [AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt) 检查手写的整数性质和受限的 `.rt` 后置条件。QSA 的可见性判断、候选块扫描、列循环和缓冲区绑定从同一份源码生成，在 ARM64 和真实 GPU 上逐元素对照。

[实施路线](ROADMAP.md)涵盖原生编译器移植、算子生成、Gabbro 状态与模型迁移，以及各阶段的验收条件。

## 在这台 M1 Max 上运行

在项目根目录执行 `make check`。本机已备好 ARM64 版 AnTT 和上游示例，可以离线运行，无需 Gabbro 或模型权重。第二阶段的构建驱动和性能记录检查使用 Python 3.9+ 标准库，推理服务不依赖 Python。第一阶段的旧工作目录先运行一次 `make setup` 补齐参考前端依赖。

| 命令 | 检查内容 |
| --- | --- |
| `make proofs` | 检查 [proofs/src](proofs/src) 中的 21 条性质和 3 个辅助定义 |
| `make negative` | 历史反例实验，独立于默认构建和迁移检查 |
| `make metal` | 编译 [测试程序](tests/check.mm)，运行时编译 [Metal 内核](metal/operators.metal) 并对照 CPU 结果 |
| `make examples` | 上游 OmegaExamples 的 63 个声明，独立于默认检查 |
| `make frontend` | 检查参考前端，在 ARM64 上核对扫描上界、线程组宽度和槽位顺序 |
| `make scalar` | 从 QSA 列索引函数生成 C++ 和 Metal 共用的函数，在 ARM64 和 GPU 上对照 |
| `make mask` | 生成并检查完整 QSA 掩码，对照手写 CPU、生成 CPU、原版 Metal 和生成 Metal |
| `make offline` | 使用 Xcode Metal Toolchain 编译并运行列索引和掩码的离线库，独立于 `make check` |
| `make replay` | 使用同级 Gabbro 的原生图回放和张量视图，需先构建 Gabbro，无需模型权重 |
| `make model MODEL=/path/to/model` | 先执行回放用例，再用 Qwen4 对照两个会话的掩码子图和后续解码，独立于 `make check` |
| `make profiles` | 验证解码记录统计，拒绝缺步或 token 不一致的记录 |

首轮实验保存在本机的 `.local/first-run/`，包括 QSA 正反例、Metal 源码、可执行文件和日志。可运行 `.local/first-run/mask` 和 `.local/antt check --no-cache .local/first-run/qsa/src` 复查。原始记录和本地工具不进入 Git。

## 第一阶段覆盖范围

| 算子 | AnTT 检查的性质 | M1 Max 实测 |
| --- | --- | --- |
| QSA 因果掩码 | 合法整块与尾部写入不越界，两个区域不重叠 | 52 组，覆盖 2048 切换点、四种尾长和最大行长 262144 |
| Argmax | 整数排名下高分优先，同分取小 ID，最大值归约可重组 | 4 行各 248320 个候选，含组内、跨组同分 |
| MoE Top-8 | 按概率位模式排序，同分优先选大 ID，键非零且能放入 32 位 | 256 选 8，核对输出顺序、专家 ID 和 FP16 权重 |
| KV 缓存 | 追加区间、单头行索引和行宽 136、256 的空间上界 | 两个头，扩容复制和原地覆盖，核对旧缓存 |
| INT8 KV | 分组、缩放因子位置、截断范围及半步输入的舍入误差和偶数规则 | 逐字节比较 4 行打包结果，含零、正负、半步和最小缩放因子 |
| MTP 回滚 | 提交偏移、最后接受行索引和历史窗口的读取范围 | GDN 的 `accepted_history` 保留 1 或 2 行，改写拒绝行后核对全部历史 |

内核是 [Gabbro 54bd9567](https://github.com/Ryuchen/Gabbro/tree/54bd9567896aae1c4b30bb7dc2a96d1fb11fda22/src/gabbro/cpp) 的独立快照，来源见 [NOTICE](NOTICE)。修改算子时，先在 `tests/check.mm` 加能区分对错的输入，更新对应的 `.antt` 性质，再改 `metal/operators.metal` 并运行 `make check`。两个仓库不会自动同步。

使用 AnTT 快速检查器和原生自然数扩展。性质只约束手写公式，检查器没有从 Metal 自动提取语义。GPU 用例只覆盖选定输入，不能证明所有浮点结果、线程同步或整模型回滚都正确。本阶段没有移植 Rattle 的 `.rt` 编译器或 `--kernel proved`，也不生成 Metal 代码。

## 第二阶段实验

[AnTT 导出器](compiler/src/Lib.antt)直接匹配上游参考前端给出的 MIR 对象，将函数和指令编码为 `scalar-v4`。每段以分号分隔。首段依次给出版本、返回类型、参数类型，其余各段记录操作和操作数。`block` 和 `end` 限定作用域，`unless` 在条件为假时退出当前块，`exit N` 从内向外退出第 N 层块，从零计数。`vN` 表示局部变量，`u32_N` 表示无符号常量。掩码的 `|scan` 和 `|kernel` 段携带被调用函数的编号、函数签名和指令。`element` 的长度来自 MIR 类型表，`loop` 和 `repeat` 界定循环体。驱动只读取导出器返回的字符串，不解析 MIR 的调试打印。

```sh
python3 compiler/scalar.py --ir tests/frontend/mask.rt
python3 compiler/scalar.py --check tests/frontend/mask.rt
make scalar mask
make offline
```

**列索引**　[乘加样例](tests/frontend/qsa.rt)通过 `--emit-unchecked` 生成共享函数。溢出时返回无效状态，测试用独立的 64 位计算核对 65,536 个块的四个位置和四个边界样例。这条路径不检查后置条件。

**掩码**　[mask.rt](tests/frontend/mask.rt) 包含三个函数。

- `visible` 判断单个候选块是否让当前列可见。驱动核对源码和 MIR 的签名，将 6 条后置条件和 5 条执行路径交给 AnTT，共 30 个证明目标。
- `any_block` 遍历 `&[u32; 512]`，调用 `visible`，命中时提前返回。最小 core 声明了 `Copy`，使前端能按值读取整数元素。驱动从 MIR 还原命中、递增和耗尽三条路径，检查索引从零开始、步长为一、常量上界不超过数组长度，然后生成 CPU 和 Metal 共用的循环。
- `causal_mask` 从 `lane` 起步，逐列写入 `mask[row * stride + col]`。编译器从 MIR 提取递增步长作为线程组宽度，根据数组类型计算候选块起点，并用函数参数顺序生成 Metal 的 `[[buffer(n)]]` 和 C++ 的 `MaskLayout::bind`。每行对应一个线程组，`row` 取组坐标的 Y 分量，`lane` 取组内线程编号。

**调度和绑定**　生成的 `.build/mask.metal` 同时供 Metal 和 C++ 编译。当前源码用 256 个线程分担一行，原版 Gabbro 为 512 个线程。槽位按下表映射。`make frontend` 另编译一个只读两个候选块的变体，使用 128 个线程并交换输出与跨度的槽位。

| Metal 槽位 | 参数 | 每次调度的读写范围 | Gabbro 张量 |
| --- | --- | --- | --- |
| 0 | `start` | 读取非负的 32 位起始位置 | 输入 1 |
| 1 | `blocks` | 每行读取至多 512 个 `u32` | 输入 0 |
| 2 | `stride` | 读取 32 位行跨度，单位为字节 | 输入 2 |
| 3 | `mask` | 每行写入 `stride` 个 `u8`，包含填充 | 输出 0 |

[生成模板](compiler/mask.in)约定按行连续存放候选块，输出切片的长度检查由宿主在调度前完成。CPU 还会检查长行块索引的范围和唯一性，真实模型沿用 Gabbro 的 Top-512 输入约束。[对照测试](tests/mask.mm)对 52 组输入分别使用紧凑布局和额外 13 字节的行跨度，核对输入输出非零偏移、输出保护区和填充内容，并在提交 GPU 命令前检查偏移对齐、容量和重叠。

### 在 Gabbro 中回放

先在同级 Gabbro 运行 `make build`，然后在 Rattle-Metal 根目录执行 `make replay` 或 `make model MODEL=/path/to/model`。[构建脚本](tests/model.sh)仅修改临时目录里的头文件副本。两个目标都在真实 Metal 设备上运行。

[MaskReplay](integration/gabbro_mask.h) 把生成的调度和绑定交给 `native::Plan`，用 Gabbro 的 `replay::Graph` 保留最近一次执行计划。块索引张量和起始位置在每次调用时重新绑定。输入形状或输出行跨度变化时重新建图，返回的布尔张量形状为 `[1, 1, rows, stride]`。

输入是每行 512 个 `uint32` 的二维张量。适配器按元素计算切片起点与跨度，按字节校验底层缓冲区偏移。连续切片直接使用原缓冲区。带行间填充或转置的视图在每次绑定前通过 `gbr::contiguous` 整理为连续输入，转换开销由调用方承担。输出由 Gabbro 分配，支持下游切片读取。

[回放测试](tests/model.cpp)先丢弃一次未执行的结果，再切换输入位置和布局，跨越 2048 分界点。逐字节核对完整输出、裁剪视图和原输入，检查越界视图在调度前被拒绝。行数和输出跨度分别变化时各重建一次图。

真实模型测试将原版和生成版放在独立会话里。先预填 2048 个 token，再输入 7 个 token 走稠密掩码。候选版在多个注意力层之间复用掩码子图，在编码命令时按流水线对象计数。随后逐个输入 5 个 token，核对全部 logits 和整模型回放次数。单 token 解码走分区索引路径，掩码子图复用和整模型解码回放分别计数。

**验证边界**　参考前端使用含 `Copy` 和简化 `MutSlice` 的最小 core，仍带有 x86-64 目标假设。契约检查仅支持无符号整数、比较、蕴含和正整数常量除法，最多 64 条路径。需要信任 MIR 导出、契约翻译、AnTT 原生扩展及平台编译器。当前生成器只支持上述 QSA 签名、定长查找、单行线程组和连续输出。参数名和类型由驱动读取并与 MIR 核对，线程组宽度取自常量列步长。`--check` 的证明目标只覆盖 `visible`。扫描、GPU 绑定与整张掩码靠结构检查和执行对照验收。上游正式编译器的借用检查、完整契约检查和 Darwin 自举仍待移植。

### 采集 Gabbro 解码基线

在 Gabbro 构建完成后，从 Rattle-Metal 根目录运行。将 `MODEL` 设为实际模型目录。固定模型、构建版本、机器和设置，逐轮串行运行。保留原始记录及环境信息，不把它们提交到仓库。

```sh
set -e
out=$(mktemp -d "$PWD/.local/decode.XXXXXXXX")
for i in 1 2 3; do
    ../Gabbro/src/gabbro/profile-decode "${MODEL:?set MODEL}" 2048 32 > "$out/$i.tsv"
done
python3 tests/decode_profile.py --steps 32 "$out/"*.tsv > "$out/summary.json"
```

统计工具读取 Gabbro 的 `step` 记录，先对齐步号和 token，再按每轮测量时间之和计算吞吐。延迟以毫秒计，P95 取最接近的向上整数排名。内存为各步完成时的进程占用采样最大值。该工作负载跳过四步预热，不能代表首 token 延迟、MTP 或服务吞吐。

## 从新副本准备环境

需要 macOS ARM64、Xcode 命令行工具、Git 和由 rustup 管理的 Cargo。GPU 测试要求 SIMD 宽度为 32，Argmax 每组需要 1024 个线程。首次准备需要联网。

```sh
rustup toolchain install nightly-2026-08-15 --profile minimal
make setup
make check
```

`make setup` 拉取 Makefile 指定的 Rattle 提交，按上游 Cargo.lock 编译缺失的 `.local/antt`，再检查本地证明。只跑 `make metal` 无需 Rust 或 Rattle 源码。
