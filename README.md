# Rattle-Metal

An independent, experimental port of [Rattle](https://github.com/anthropics/rattle) to Apple Silicon. Generate Metal kernels from a subset of Rattle, compare CPU and GPU results, and compile selected MIR functions to ARM64 Mach-O. The quick start below needs no model weights or Gabbro checkout. Use trusted inputs only. Native Darwin self-hosting and full standard library code generation are still in progress.

在 Apple Silicon 上开发和验证 Metal 算子。用 Rattle 的 [AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt) 检查手写的整数性质和受限的 `.rt` 后置条件。QSA 的可见性判断、候选块扫描、列循环和缓冲区绑定从同一份源码生成，在 ARM64 和真实 GPU 上逐元素对照。

[实施路线](ROADMAP.md)涵盖原生编译器移植、算子生成、Gabbro 状态与模型迁移，以及各阶段的验收条件。

这是独立的实验性移植，与 Anthropic 无隶属关系。项目按 [Apache-2.0](LICENSE) 发布，来源和改动见 [NOTICE](NOTICE)。上游依赖按其各自许可单独获取。只使用可信的源码、MIR、缓存和工具链。这里的检查只覆盖列明的性质和实际运行用例，尚未完成 Darwin 原生自举。

## 在 Apple Silicon 上运行

需要 macOS ARM64、Xcode 命令行工具、Git、Python 3.9+ 和 rustup。GPU 测试要求 SIMD 宽度为 32，Argmax 每组需要 1024 个线程。首次准备需要联网，无需 Gabbro 或模型权重。

```sh
git clone https://github.com/Ryuchen/Rattle-Metal.git
cd Rattle-Metal
rustup toolchain install nightly-2026-08-15 --profile minimal
make setup
make check
```

`make setup` 拉取 Makefile 固定的 Rattle 提交，按上游 Cargo.lock 编译缺失的 `.local/antt`，再检查本地证明。只跑 `make metal` 无需 Rust 或 Rattle 源码。`make offline` 还需要 Xcode 的 Metal Toolchain，可用 `xcrun -sdk macosx -f metal` 检查安装情况。使用 Gabbro 的命令另需同级源码目录。

| 命令 | 检查内容 |
| --- | --- |
| `make proofs` | 检查 [proofs/src](proofs/src) 中的 21 条性质和 3 个辅助定义 |
| `make negative` | 历史反例实验，独立于默认构建和迁移检查 |
| `make metal` | 编译 [测试程序](tests/check.mm)，运行时编译 [Metal 内核](metal/operators.metal) 并对照 CPU 结果 |
| `make examples` | 上游 OmegaExamples 的 63 个声明，独立于默认检查 |
| `make frontend` | 检查参考前端，在 ARM64 上核对扫描上界、线程组宽度和槽位顺序 |
| `make scalar` | 从 QSA 列索引函数生成 C++ 和 Metal 共用的函数，在 ARM64 和 GPU 上对照 |
| `make mask` | 生成并检查完整 QSA 掩码，对照手写 CPU、生成 CPU、原版 Metal 和生成 Metal |
| `make offline` | 使用 Xcode Metal Toolchain 编译并运行列索引、掩码、融合选择、归约和五个迁移算子的离线库，独立于 `make check` |
| `make group` | 编译并运行单内核 Top-512 掩码和 FP16 输入、FP32 累加的点积 |
| `make generated` | 在同一套 CPU 用例上核对旧版和生成版 Argmax、KV、INT8 KV、GDN 历史及 MoE 路由 |
| `make state-check` | 把五个 MTP 状态函数合成 Mach-O 对象，和生成的 C++ 逐项对照，覆盖 1 至 4 行接受组合、重置、快照和停止条件 |
| `make arm64` | 检查 MIR 解码、泛型实例化、局部结构体读写、原生可执行文件、跨对象调用、内存映射和线程隔离 |
| `make headers` | 生成供 Gabbro 使用的六个 Metal 源码头和一个状态头 |
| `make verify-header` | 从 `.rt` 重新生成头文件，与同级 Gabbro 使用的版本逐字节比较 |
| `make benchmark` | 在同级 Gabbro 上交替测量旧版两次调度和新版单次调度的 GPU 耗时 |
| `make replay` | 在同级 Gabbro 的原生图上核对跨步视图和 Top-512 与 Mask 融合，需先构建 Gabbro，无需模型权重 |
| `make model MODEL=/path/to/model` | 先执行回放用例，再用 Qwen4 对照两个会话的掩码子图和后续解码，独立于 `make check` |
| `make profiles` | 验证解码记录统计，拒绝缺步或 token 不一致的记录 |

## 第一阶段覆盖范围

| 算子 | AnTT 检查的性质 | M1 Max 实测 |
| --- | --- | --- |
| QSA 因果掩码 | 合法整块与尾部写入不越界，两个区域不重叠 | 52 组，覆盖 2048 切换点、四种尾长和最大行长 262144 |
| Argmax | 整数排名下高分优先，同分取小 ID，最大值归约可重组 | 4 行各 248320 个候选，含组内、跨组同分 |
| MoE Top-8 | 按概率位模式排序，同分优先选大 ID，键非零且能放入 32 位 | 256 选 8，核对输出顺序、专家 ID 和 FP16 权重 |
| KV 缓存 | 追加区间、单头行索引和行宽 136、256 的空间上界 | 两个头，扩容复制和原地覆盖，核对旧缓存 |
| INT8 KV | 分组、缩放因子位置、截断范围及半步输入的舍入误差和偶数规则 | 逐字节比较 4 行打包结果，含零、正负、半步和最小缩放因子 |
| MTP 回滚 | 提交偏移、最后接受行索引和历史窗口的读取范围 | GDN 的 `accepted_history` 保留 1 或 2 行，改写拒绝行后核对全部历史 |

内核是 [Gabbro 54bd9567](https://github.com/Ryuchen/Gabbro/tree/54bd9567896aae1c4b30bb7dc2a96d1fb11fda22/src/gabbro/cpp) 的独立快照，来源见 [NOTICE](NOTICE)。保留快照作为独立对照。修改算子时更新 `kernels/*.rt`、相应的性质和 `tests/check.mm` 用例，再运行 `make check offline`。两个仓库不会自动同步。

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
- `causal_mask` 从 `lane` 起步，逐列写入 `mask[row * stride + col]`。编译器从 MIR 提取递增步长作为线程组宽度，按运行时行步长定位候选块起点，并用函数参数顺序生成 Metal 的 `[[buffer(n)]]` 和 C++ 的 `MaskLayout::bind`。每行对应一个线程组，`row` 取组坐标的 Y 分量，`lane` 取组内线程编号。

**调度和绑定**　生成的 `.build/mask.metal` 同时供 Metal 和 C++ 编译。当前源码用 256 个线程分担一行，原版 Gabbro 为 512 个线程。槽位按下表映射。`make frontend` 另编译一个只读两个候选块的变体，使用 128 个线程并交换输出与跨度的槽位。

| Metal 槽位 | 参数 | 每次调度的读写范围 | Mask 节点绑定 |
| --- | --- | --- | --- |
| 0 | `start` | 读取非负的 32 位起始位置 | 输入 1 |
| 1 | `blocks` | 每行读取至多 512 个 `u32` | 输入 0 |
| 2 | `stride` | 读取 32 位行跨度，单位为字节 | 输入 2 |
| 3 | `mask` | 每行写入 `stride` 个 `u8`，包含填充 | 输出 0 |
| 4 | `block_steps` | 读取两个 `u32`，分别为行、列步长，单位为元素 | 输入 3 |

[生成模板](compiler/mask.in)在逻辑参数之后追加步长缓冲区。第 `row` 行、第 `i` 个候选块的元素偏移为 `row * block_steps[0] + i * block_steps[1]`。连续输入使用 `[512, 1]`。宿主在调度前检查输出切片长度。CPU 还会检查长行块索引的范围和唯一性，真实模型沿用 Gabbro 的 Top-512 输入约束。[对照测试](tests/mask.mm)对 52 组输入分别使用紧凑布局和额外 13 字节的行跨度，核对输入输出非零偏移、输出保护区和填充内容，并在提交 GPU 命令前检查偏移对齐、容量和重叠。

### 从分数直接生成掩码

[内核源码](kernels/top_mask.rt)从非负 FP32 分数选出 512 个完整块并写掩码。每行一个 256 线程的线程组，SIMD 宽度为 32。完整块不超过 512 个时，当前行的所有已有位置都可见。更长的行按分数位模式从高到低筛选四个字节，在线程组内共享直方图和截止分数。截止分数上的块全部入选时直接写结果。若只能选一部分，则从大编号开始计算同分排名。尾部仅保留已出现的位置，未来列及填充清零。输入只覆盖完整块，不能把未完成块的分数计入排名。

[线程组生成器](compiler/group.py)读取参考前端导出的 MIR，将定界循环、分支、FP32 四则运算与比较、位操作和外部函数调用映射为 Metal。各入口的缓冲区和线程组数组由模板声明。外部函数提供 FP16 读取并提升至 FP32、SIMD 求和与排他前缀和、线程组存取、原子直方图和屏障。[点积](kernels/reduce.rt)用 8 个 SIMD 组各自产生部分和，再由第一个组完成归约。参考前端没有原生 `f16` 标量，这里的半精度限于缓冲区存储。浮点归约用可精确表示的输入对照 CPU。

### 生成算子和会话状态

| Rattle 入口 | Gabbro 调用方 | 保留行为 |
| --- | --- | --- |
| [top_token](kernels/top_token.rt) | `metal_head.h` | 完整词表或候选表内取最大值，同分取较小位置 |
| [cache_rows](kernels/cache_rows.rt) | `metal_attention.h` | 复制旧行、追加、扩容清零与原地写入 |
| [kv_pack](kernels/kv_pack.rt) | `kv_int8.h` | 32 元素一组，FP16 缩放因子，最近偶数舍入 |
| [accepted_history](kernels/accepted_history.rt) | `gdn.h` | 接受 1 或 2 行后只拼接有效历史。至少 3 行时宿主直接取视图 |
| [select_eight](kernels/select_eight.rt) | `verify.h` | 256 选 8，同分优先大 ID，保持 FP16 归一化顺序 |

[state](state) 里的 `verify` 决定是否继续核对下一行。`settle` 在 1 ≤ keep ≤ width 时计算提交位置、已接受草稿数、最近两个 token 的历史、GDN 和 PLE 恢复位置。`delivery` 先排除结束标记，再调用输出回调，区分取消、达到上限和继续生成。`checkpoint` 决定保存时点，`resume` 给出预填充或命中快照后的草稿输入区间。张量、回调异常清理、快照存储和磁盘格式仍由 Gabbro 管理。

运行 `make headers`，把 `.build/` 中对应的六个算子头和 `rattle_state.h` 更新到同级 Gabbro 的 `src/gabbro/cpp/`。运行 `make verify-header` 逐字节核对，再分别执行两个仓库的回归。Gabbro 构建不需要相邻仓库，运行时沿用现有的 Metal 源码加载和安全数学模式。

### Darwin ARM64 和上游自举

日常生成用 [Darwin 目标](compiler/Darwin.antt) 和临时挂载的参考前端。指针为 64 位，小端，最大整数对齐 16 字节，页大小 16 KiB。参考前端负责描述目标布局。独立的 [Darwin 运行时](runtime/darwin.c) 负责页大小、标准输出和匿名映射，每个线程同时持有至多一块临时内存，必须在本线程退出前显式释放。原始上游文件保持不变。

在已安装 AnTT 的机器上先运行 `make setup-bootstrap` 补齐固定提交的源码。以下检查开销较大，独立于默认检查。

- `make bootstrap-inputs` 用 macOS 自带 Bash 和 BSD 工具执行上游源码生成步骤，构建 ABI 表、逻辑摘要和编译器源码摘要，检查 `.build/bootstrap/bootstrap.crates` 中的依赖顺序。这些输入对应上游 Linux x86-64 基线。
- `make bootstrap-core` 用原生 AnTT 执行上游 Stage 0 的解析、命名和声明处理，将完整 `library/core/src` 的名称和类型交给参考前端，逐个比较 `kernels/` 和 `state/` 与日常最小 core 导出的 `scalar-v4`。该检查不编译 core 的全部函数体。建议与模型回归串行执行。
- `make bootstrap-std` 依次处理 core、os、access、global、alloc、heap、std。按[完整路径](compiler/Std.antt)提取上游函数体并编译成 ARM64 对象，由 [C 调用方](tests/stdlib.c)检查 B 树、哈希表、向量 I/O 和堆分配器中的整数计算。成功解析的声明缓存到 `.build/names`，上游版本、工具链、源码或前序包变化时重新生成。
- `make bootstrap-bodies` 用上游 `batch_ends` 和 `translate_batch` 分批翻译七个包的全部条目。可重跑，已保存的 MIR 与跳过原因在 `.build/bodies/<摘要>/`。翻译错误会中止，存在跳过的定义时会继续翻译剩余批次并在最后报错。该目标只生成参考前端的类型化 MIR，不产生完整的 Darwin 标准库。
- `make compare-std LINUX_STAGE1=/path/to/bootstrap.work` 独立比较七个包的完整结果。Linux 端从 `rattle/build/stage1/bootstrap.work/` 复制 `Ends`、`Crate_std_lemmas` 和 `Mir<数字>` 文件。检查会核对条目范围，按顺序拼接批次内的定义和跳过原因，分别比较 SHA-256。两端一致仍可能含有上游跳过项。
- `make std-objects` 读取已经写完的连续批次，生成 `.build/library.o`，校验 Mach-O 导出符号，并在本机调用六个 core 函数。有多份缓存时用 `BODIES=.build/bodies/<摘要>` 选择。报告 `.build/library.json` 分列已编译入口、泛型模板、静态数据、含跳过项的批次和无法编译的函数及原因。命令成功只说明所列入口可生成机器码。
- `make antt-host` 使用 Rust nightly-2026-08-15 和上游 Release 配置把 `compiler/antt-facade` 静态链接到 Darwin 程序。需要该版本的 rustup 工具链和 Cargo 依赖缓存，初次构建可能联网。[C 接口](runtime/antt.h) 接收缓存路径、AnTT 前置定义和求值表达式。表达式类型为 `Option (List ℕ)`，按上游约定计算字节。返回所需容量，缓冲区太小时不写入，失败返回 `SIZE_MAX`。测试用返回的两个字节调用原生 `block_col`。
- 同一目标从固定版本的 `compiler/antt/src/facade.rt` 生成 `.build/antt-host/facade.h` 和 Rust 调用代码。C 调用方可使用全部 125 个函数及 16 个不透明类型的析构入口。`T *` 按值转移所有权，`T **` 借用句柄，借用时不能销毁对象。未转移的对象要调用对应的 `rattle_facade_drop_*` 一次。字符串须为合法 UTF-8，空切片也须使用非空指针。返回的视图依赖原对象，修改或释放前应复制所需内容。回归核对全部导出名，并实际运行公开函数名查询、接口导出、导入和求值。Darwin 使用 `rattle_facade_*` 名称。
- `make formal-antt ANTT_SHIMS=/path/to/build/stage2/antt.shims` 从同一提交的 Linux 自举结果中读取正式符号，用 Rust 编译这份源码，核对 125 个函数和 16 个析构入口的签名及带哈希的 Mach-O 符号。C 端通过生成的头文件直接调用正式函数，执行接口导出、导入和求值，再调用 ARM64 的 `block_col`。正式析构入口读取句柄的地址，C 调用方仍传入要释放的句柄，头文件负责取址。只传入自己构建或信任的文件。

[上游正式自举](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source)以支持 AVX2 的 Linux x86-64 为基线，构建需要 32 GiB 内存。Mac 端现有的 [ARM64 后端](compiler/arm64.py) 是独立工具。仍需覆盖编译器自身用到的其余布局、泛型约束、标准库函数体和系统接口，再在 Darwin 上连续自举两轮。

#### 标准库对照结果

固定上游提交 `3237c149`，在 M1 Max 上处理了七个包的全部 31,672 个条目。macOS 使用 232 个批次，Linux 使用 938 个批次。两端的 27,488 个 MIR 定义和 146 条跳过记录逐项一致。`make bootstrap-bodies` 要求零跳过，因此处理完最后一批后返回非零。`make compare-std` 独立检查结果与 Linux 是否一致。

| 参与机器码生成的函数 | 数量 |
| --- | ---: |
| 生成 ARM64 入口 | 1,112 |
| 泛型模板，按调用实例化 | 7,179 |
| 当前后端无法编译 | 9,164 |

这三类合计 17,455 个函数。其余定义包括类型、实现和静态数据。主要限制包括隐式枚举布局、空聚合类型和部分 MIR 表达式。`make std-objects` 校验对象文件的导出集合，并抽测六个函数的实际行为。其他入口尚未逐一运行。

#### 从 MIR 生成本机程序

```sh
python3 -B compiler/arm64.py --entry checkpoint state/checkpoint.rt -o .build/checkpoint
.build/checkpoint 2048 4096 128
python3 -B compiler/arm64.py --entry pair_sum tests/frontend/pair.rt -o .build/pair-sum
.build/pair-sum 31 11
python3 -B compiler/arm64.py -c state/*.rt -o .build/arm64-state.o
```

`.rt` 走参考前端，单个文件可包含结构体、普通函数和泛型函数。`.mir` 只走 [二进制解码器](compiler/packed.py)，要求固定上游版本的 `rattle mir` 输出，检查文件头、分段校验和与类型深度。两种输入共用[实例化和字段拆分](compiler/specialize.py)。每组具体类型和 trait 实现只实例化一次，静态方法调用按实现、trait ID 和方法序号解析，支持泛型实现继续调用约束的方法，也可将关联类型用于返回值。单变体结构体按字段自然对齐，支持嵌套、构造、复制、读写和按值传返。整数结构体不超过 16 字节时用一个或两个寄存器，更大的值通过地址传递，返回时由调用方通过 `x8` 提供存储。

枚举支持稀疏标签、重叠载荷、显式对齐和字段顺序。两变体枚举可用布尔值的空余编码或函数空指针表示空变体。支持函数指针间接调用和通过方法表分派。动态泛型调用限于在调用方构造的单张表，候选实现必须能提前实例化。暂不支持栈上传参、浮点聚合、关联常量或任意外部传入的类型表。只编译可信来源的输入，校验和只能检查文件损坏。

后端直接生成 AArch64 汇编，交给 Xcode 汇编和链接。`-c` 导出 `rattle_函数名` 的 C ABI 符号，回调由调用方提供。最多 8 个寄存器参数，栈帧按 16 字节对齐，局部槽总计不超过 4080 字节。命令行入口只接受 `u32` 参数并返回一个 `u32`。整数溢出和除零触发陷阱。

默认回归里的二进制样例是手工编码的。正式对照需要在 Linux 上游 `rattle/` 目录中使用匹配的编译器和 core 接口，将本项目的 `tests/frontend/qsa.rt` 放在 `/tmp/probe/lib.rt`，然后运行

```sh
build/stage1/bootstrap mir --library-crates core,os,access,heap,global,alloc,std \
    --crate-name probe --interface build/stage2/core.interface \
    --output /tmp/probe/qsa.mir /tmp/probe/lib.rt
```

把生成文件传回 Mac，在项目根目录运行 `make formal-arm64 MIR=/path/to/qsa.mir`。该目标直接编译二进制 MIR 并核对列索引。它不执行上游证明检查。用同样的步骤将 `tests/frontend/pair.rt` 导出为 `pair.mir`，在 Mac 上执行 `make formal-pair MIR=/path/to/pair.mir`。输入 `31 11` 应返回 42，输入 `11 31` 应返回 11。

### 在 Gabbro 中回放

先在同级 Gabbro 运行 `make build`，然后在 Rattle-Metal 根目录执行 `make replay` 或 `make model MODEL=/path/to/model`。[构建脚本](tests/model.sh)仅修改临时目录里的头文件副本。两个目标都在真实 Metal 设备上运行。

[MaskReplay](integration/gabbro_mask.h) 用 Gabbro 的 `replay::Graph` 保留最近一次执行计划，输出为 `[1, 1, rows, stride]` 布尔张量。输入形状、类型或输出行跨度变化时重新建图。每次执行重新绑定输入、起始位置和两个非负步长，直接读取带偏移、行间填充或转置的视图。宿主按元素检查可访问范围，编码器按字节绑定缓冲区起点。

| 二维输入 | 执行计划 |
| --- | --- |
| 每行 512 个 `uint32` 块索引 | 直接执行生成的 Mask |
| 非负 `float32` 分数，覆盖各行的完整块 | 直接使用 Gabbro 的 `top_mask_plan`，一次调度生成掩码，省去中间索引缓冲区 |

[回放测试](tests/model.cpp)检查计划直接绑定原视图、只含一次融合调度且没有索引临时区。CPU 排序和掩码对照覆盖同分、跨步和跨 2048 分界点。单独的 Mask 用例还核对丢弃未执行结果、越界拒绝、输出裁剪和尺寸变化后的重建。

真实模型测试在临时副本中加入原版两次调度作为对照，候选会话走 Gabbro 正常调用。两个会话分别预填 2048 个 token，再输入 7 个 token，统计实际编码的流水线并核对隐藏状态。随后逐个输入 5 个 token，核对全部 logits 和整模型回放次数。单 token 解码走分区索引，长批次的有序块列表仍使用原路径。

`make benchmark` 使用固定随机种子 42 和相同的分数、起始位置与行数。两条路径各预热 2 轮，交替运行 21 轮，每轮重复 64 次并逐字节比较结果。输出依次为原版和融合版的 GPU 中位数、P95，单位为微秒。计时取命令缓冲区的 GPU 起止时间，排除编译、上传和模型其他算子。

**验证边界**　日常生成用含 `Copy` 和简化 `MutSlice` 的最小 core。契约检查仅支持无符号整数、比较、蕴含和正整数常量除法，最多 64 条路径。`--check` 的证明目标只覆盖 `visible`。Top-512、浮点运算、屏障、扫描、GPU 绑定与整张掩码靠结构检查和执行对照验收。需要信任 MIR 导出、契约翻译、AnTT 原生扩展及平台编译器。上游正式编译器的借用检查、完整契约检查和 Darwin 自举仍待移植。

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
