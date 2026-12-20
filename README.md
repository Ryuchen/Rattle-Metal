# Rattle-Metal

在 Apple Silicon 上开发和验证 Metal 算子。用 Rattle 的 [AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt) 检查手写的整数性质，再把同一组输入交给 CPU 参考实现和真实 GPU，逐元素比较结果。

[实施路线](ROADMAP.md)涵盖原生编译器移植、算子生成、Gabbro 状态与模型迁移，以及各阶段的验收条件。

## 在这台 M1 Max 上运行

在项目根目录执行 `make check`。本机已备好 ARM64 版 AnTT 和上游示例，可以离线运行，无需 Gabbro、模型权重或 Python 环境。

| 命令 | 检查内容 |
| --- | --- |
| `make proofs` | 检查 [proofs/src](proofs/src) 中的 19 条性质和 3 个辅助定义 |
| `make negative` | 把 QSA 的 `lane < 4` 放宽为 `lane ≤ 4`，要求检查器给出 `lane = 4` 的反例。记录在 `.build/negative.log` |
| `make metal` | 编译 [测试程序](tests/check.mm)，运行时编译 [Metal 内核](metal/operators.metal) 并对照 CPU 结果 |
| `make examples` | 检查上游 OmegaExamples 的 63 个声明 |

首轮实验保存在本机的 `.local/first-run/`，包括 QSA 正反例、Metal 源码、可执行文件和日志。可运行 `.local/first-run/mask` 和 `.local/antt check --no-cache .local/first-run/qsa/src` 复查。原始记录和本地工具不进入 Git。

## 第一阶段覆盖范围

| 算子 | AnTT 检查的性质 | M1 Max 实测 |
| --- | --- | --- |
| QSA 因果掩码 | 合法整块与尾部写入不越界，两个区域不重叠 | 36 组，覆盖 2048 切换点、四种尾长和最大行长 262144 |
| Argmax | 整数排名下高分优先，同分取小 ID，最大值归约可重组 | 4 行各 248320 个候选，含组内、跨组同分 |
| MoE Top-8 | 按概率位模式排序，同分优先选大 ID，键非零且能放入 32 位 | 256 选 8，核对输出顺序、专家 ID 和 FP16 权重 |
| KV 缓存 | 追加区间、单头行索引和行宽 136、256 的空间上界 | 两个头，扩容复制和原地覆盖，核对旧缓存 |
| INT8 KV | 分组、缩放因子位置、截断范围及半步输入的舍入误差和偶数规则 | 逐字节比较 4 行打包结果，含零、正负、半步和最小缩放因子 |
| MTP 回滚 | 提交偏移、最后接受行索引和历史窗口的读取范围 | GDN 的 `accepted_history` 保留 1 或 2 行，改写拒绝行后核对全部历史 |

内核是 [Gabbro 54bd9567](https://github.com/Ryuchen/Gabbro/tree/54bd9567896aae1c4b30bb7dc2a96d1fb11fda22/src/gabbro/cpp) 的独立快照，来源见 [NOTICE](NOTICE)。修改算子时，先在 `tests/check.mm` 加能区分对错的输入，更新对应的 `.antt` 性质，再改 `metal/operators.metal` 并运行 `make check`。两个仓库不会自动同步。

使用 AnTT 快速检查器和原生自然数扩展。性质只约束手写公式，检查器没有从 Metal 自动提取语义。GPU 用例只覆盖选定输入，不能证明所有浮点结果、线程同步或整模型回滚都正确。本阶段没有移植 Rattle 的 `.rt` 编译器或 `--kernel proved`，也不生成 Metal 代码。

## 从新副本准备环境

需要 macOS ARM64、Xcode 命令行工具、Git 和由 rustup 管理的 Cargo。GPU 测试要求 SIMD 宽度为 32，Argmax 每组需要 1024 个线程。首次准备需要联网。

```sh
rustup toolchain install nightly-2026-08-15 --profile minimal
make setup
make check
```

`make setup` 拉取 Makefile 指定的 Rattle 提交，按上游 Cargo.lock 编译缺失的 `.local/antt`，再检查本地证明。只跑 `make metal` 无需 Rust 或 Rattle 源码。
