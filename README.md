# Rattle-Metal

Write an operator in [Rattle](https://github.com/anthropics/rattle), generate Metal code, and compare the result with a CPU implementation on Apple Silicon. Rattle-Metal also compiles a subset of Rattle's intermediate representation (MIR) into native ARM64 executables and Mach-O objects.

**[v0.1.0](https://github.com/Ryuchen/Rattle-Metal/releases/tag/v0.1.0) is an experimental preview.** The project is independent of Anthropic. It uses the upstream reference frontend and [AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt) to check selected properties. The [Linux bootstrap](#bootstrap-results) is reproducible. Native Darwin self-hosting and full standard library code generation remain incomplete.

[Quick start](#quick-start) · [Kernel walkthrough](#kernel-walkthrough) · [Verification scope](#verification-scope) · [ARM64 backend](#arm64-backend) · [Bootstrap results](#bootstrap-results) · [Gabbro integration](#gabbro-integration) · [Speculative decoding](#speculative-decoding) · [Roadmap](ROADMAP.md)

## Status on develop

The current backend generates code for all 40 layers of [Gabbro's Qwen4-35B-A3B engine](https://github.com/Ryuchen/Gabbro/tree/develop). The two projects share a build boundary. Gabbro owns the model-specific Rattle sources and ships the generated code. Rattle-Metal supplies the compiler, shared kernels, state functions and integration tests.

| Goal | What runs today |
| --- | --- |
| Develop a kernel on macOS | Generate Metal from Rattle, inspect the dispatch layout and compare GPU output with independent CPU examples. Start with the [mask walkthrough](#kernel-walkthrough). |
| Build a model execution plan | Translate packed MIR into Darwin ARM64 plans, C++ callback bindings and Metal code. The [layer workflow](#generate-the-qwen4-layer-plans) still uses the upstream Linux Stage 5 compiler to export MIR. |
| Check speculative execution | Exercise native MTP, segmented DFlash2 verification and joint DMTP verification in [ARM64 dispatch tests](tests/layers.cpp). Gabbro runs the model with real weights. |
| Build the compiler itself | Linux Stages 4 and 5 match byte for byte. The Darwin backend emits selected library and compiler entry points. It cannot yet rebuild the full compiler. |

## Quick start

Use an Apple Silicon Mac with Git and the Xcode command line tools. The tests run on a real Metal device. They assume 32 lanes per SIMD group and require up to 1,024 threads per threadgroup. The preview was tested on an M1 Max.

### Run the reference kernels

```sh
git clone https://github.com/Ryuchen/Rattle-Metal.git
cd Rattle-Metal
make metal
```

This builds the [test harness](tests/check.mm), compiles the [reference kernels](metal/operators.metal) at runtime, and compares six operators with CPU results. You can run it without Rust, Gabbro, or model weights.

### Generate kernels from Rattle

Install Python 3.9 or later and [rustup](https://rustup.rs/). From the repository root, run

```sh
rustup toolchain install nightly-2026-08-15 --profile minimal
make setup
make check
```

The first setup requires network access. It fetches [Rattle at commit `3237c149`](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56), builds AnTT with the upstream Cargo lockfile, and checks the local proofs. Dependencies live in `.local/` and generated files in `.build/`. Neither directory is tracked by Git.

`make check` runs the CPU, GPU, frontend, proof, state, and ARM64 tests. To also compile and execute the offline Metal libraries, check that Xcode's Metal Toolchain is available and run

```sh
xcrun -sdk macosx -f metal
make offline
```

> [!WARNING]
> Use trusted source files, MIR, build caches, and toolchains. The build runs generated code. MIR checksums detect corruption and provide no guarantee about the safety of the input.

## Kernel walkthrough

The [causal mask example](tests/frontend/mask.rt) turns a list of selected four-token blocks into a byte mask. A row may see past tokens in selected blocks and the visible part of its current block. Future positions and padding must be zero.

```sh
python3 -B compiler/scalar.py --ir tests/frontend/mask.rt
python3 -B compiler/scalar.py --check tests/frontend/mask.rt
make mask
```

The second command prints `PASS claims=6 paths=5`. The third writes `.build/mask.metal` and compares four implementations on the same inputs, using handwritten and generated code on both CPU and GPU.

| Function | What the compiler extracts | How it is checked |
| --- | --- | --- |
| `visible` | Whether one selected block makes a column visible | AnTT checks six postconditions along five paths, for 30 proof obligations. |
| `any_block` | A scan over 512 block IDs with an early return | The driver checks the initial index, unit increment, array bound, and exit paths. |
| `causal_mask` | Row and lane indices, column stride, and buffer order | The host checks view bounds and the tests compare every output byte, including padding. |

Each threadgroup handles one row. The generated code reads `row` from the group's Y coordinate and `lane` from the thread index. The source expression `col += 256` sets the group width. The original kernel uses 512 threads. `make frontend` also checks a 128-thread variant with a shorter scan and reordered arguments.

### Buffer layout

The [mask template](compiler/mask.in) adds the view strides after the source arguments. The compiler emits both Metal buffer attributes and the C++ `MaskLayout::bind` function.

| Slot | Argument | Meaning | Graph binding |
| ---: | --- | --- | --- |
| 0 | `start` | Nonnegative 32-bit start position | Input 1 |
| 1 | `blocks` | Up to 512 unsigned 32-bit block IDs per row | Input 0 |
| 2 | `stride` | Output row width in bytes | Input 2 |
| 3 | `mask` | One byte per column, including padding | Output 0 |
| 4 | `block_steps` | Input row and column strides in elements | Input 3 |

The element offset for candidate `i` is `row * block_steps[0] + i * block_steps[1]`. Contiguous input uses `[512, 1]`. The [mask tests](tests/mask.mm) cover nonzero offsets, tightly packed rows, 13 extra bytes per row, and guard regions. The host checks alignment, capacity, and overlap before submitting GPU work.

<details>
<summary>Inspect the scalar intermediate representation</summary>

The [AnTT exporter](compiler/src/Lib.antt) reads typed MIR directly from the reference frontend. The [scalar driver](compiler/scalar.py) consumes a versioned string. In `scalar-v4`, the first segment gives the result and parameter types. Semicolons separate instructions.

- `vN` names a local and `u32_N` names an unsigned constant.
- `block` and `end` delimit scopes. `unless` exits the current block on a false condition. `exit N` counts outward from zero.
- `|scan` and `|kernel` carry function IDs, signatures, and instructions. The array length comes from the MIR type table. `loop` and `repeat` delimit the loop body.

The smaller [column index example](tests/frontend/qsa.rt) computes `block * 4 + lane`. `make scalar` generates a shared C++ and Metal function with `--emit-unchecked`. It returns an invalid status on overflow. The tests compare 262,148 cases against independent 64-bit arithmetic. This path skips postcondition checking.

</details>

### Fuse selection and masking

[`top_mask.rt`](kernels/top_mask.rt) accepts nonnegative FP32 scores for complete blocks. It selects the top 512 and writes the mask in one dispatch, without an intermediate index buffer.

For rows with at most 512 complete blocks, every existing position is visible. Longer rows use a shared histogram to examine the four score bytes from most to least significant. At the cutoff, higher block IDs win ties. The incomplete block stays out of the ranking.

```sh
make group
```

Inspect `.build/top_mask.metal` and `.build/reduce.metal` to see the generated kernels. The [threadgroup generator](compiler/group.py) lowers bounded loops, branches, FP32 arithmetic, comparisons, bit operations, and external calls. Templates supply buffer declarations and threadgroup storage. Device helpers implement SIMD operations, barriers, and atomic histograms.

The [dot product](kernels/reduce.rt) loads FP16 values, accumulates in FP32 across eight SIMD groups, and reduces their partial sums in the first group. The test uses exactly representable inputs. Half precision is currently a storage format in this path.

## Verification scope

The [proofs](proofs/src) contain 21 properties and three helper definitions. They describe integer formulas written by hand. AnTT does not infer those formulas from Metal source. The table separates what the formulas cover from what ran on the M1 Max.

| Operator | Property checked by AnTT | Device test |
| --- | --- | --- |
| QSA causal mask | Complete blocks and the tail write disjoint, in-bounds regions | 52 cases including the 2,048-token boundary, four tail lengths, and rows up to 262,144 positions |
| [Argmax](kernels/top_token.rt) | Higher rank wins, ties favor the lower ID, and maxima can be regrouped | Four rows of 248,320 candidates, SIMD ties and partitioned score and index reductions |
| [MoE routing](kernels/select_eight.rt) | A nonzero 32-bit key orders probability bits and favors larger IDs on ties | Top 8 of 256, including expert order, cutoff ties, and normalized FP16 weights |
| [KV cache](kernels/cache_rows.rt) | Append ranges, per-head indices, and storage bounds for widths 136 and 256 | Two heads, growth, copying, and in-place writes |
| [INT8 KV packing](kernels/kv_pack.rt) | Group and scale offsets, clamping, and round-to-even behavior at half steps | Byte comparisons on four rows, including signed values, zeros, ties, and minimum scales |
| [MTP rollback](kernels/accepted_history.rt) | Commit offsets, last accepted row, and history window bounds | Retain one or two accepted rows and change rejected rows to check that history stays intact |

The scalar contract checker supports unsigned integers, comparisons, implication, and division by positive constants, with up to 64 paths. In the mask example it proves only the postconditions of `visible`. The everyday frontend uses a minimal `core` with `Copy` and a simplified `MutSlice`.

The tests give evidence for the selected inputs. They do not prove floating-point behavior, thread synchronization, GPU bindings, model-wide rollback, or the final machine code. The trusted components include the MIR exporter, contract translation, native AnTT extensions, and platform compilers.

### Choose a smaller test

| Target | Scope |
| --- | --- |
| `make proofs` | Check the local AnTT properties. |
| `make frontend` | Check the reference frontend, scan bounds, threadgroup width, and buffer slots. |
| `make scalar mask group` | Run the column, causal mask, fused selection, and reduction examples. |
| `make generated` | Compare the generated Argmax, KV, INT8 KV, history, router, GDN activation, and attention gate kernels with CPU results. |
| `make state-check` | Compare five native session-state functions with generated C++ for acceptance widths one through four, reset, snapshots, and stopping. |
| `make arm64` | Exercise MIR decoding, specialization, aggregate layouts, dynamic calls, linking, memory mapping, and thread isolation. |
| `make profiles` | Check decode statistics and reject incomplete or mismatched token traces. |

`make examples` runs upstream Omega examples. `make negative` reproduces a historical counterexample experiment. Both are separate from `make check`.

## ARM64 backend

[`compiler/arm64.py`](compiler/arm64.py) accepts Rattle source or binary MIR. It emits AArch64 assembly and invokes the Xcode assembler and linker. Try a generic pair, a checkpoint decision, and a relocatable object.

```sh
python3 -B compiler/arm64.py --entry pair_sum tests/frontend/pair.rt -o .build/pair-sum
.build/pair-sum 31 11     # 42
.build/pair-sum 11 31     # 11

python3 -B compiler/arm64.py --entry checkpoint state/checkpoint.rt -o .build/checkpoint
.build/checkpoint 2048 4096 128     # 1

python3 -B compiler/arm64.py -c state/*.rt -o .build/arm64-state.o
```

The command-line entry point takes `u32` arguments and returns one `u32`. Object mode exports C ABI symbols named `rattle_<function>`. The caller supplies external callbacks.

- **Inputs.** The reference frontend handles `.rt`. The [binary decoder](compiler/packed.py) checks the header, section checksums, and type depth of `.mir` files from the pinned compiler. Both paths share the [specializer](compiler/specialize.py).
- **Layout.** Empty marker structs consume no argument registers. The backend can take the address of a nested field, read and write borrowed fields and whole aggregates, and materialize addressable local storage. It uses the field order in MIR, including for tuple projections. Callers must supply valid, aligned storage for the referenced type. Nested integer aggregates up to 16 bytes use one or two registers. Larger aggregates pass by address, with caller-provided return storage in `x8`. Supported enum layouts include sparse tags, overlapping payloads, explicit alignment, and field order. For automatic enums the backend compares a leading tag with unused bit patterns in the largest variant. It considers field offsets, Boolean values, non-null pointers, nested tags, and space for the other payloads. Raw pointers allow zero, so an enum with a raw pointer payload needs a separate tag when no other field offers a niche. Custom validity ranges and hidden niches remain unsupported.
- **Integer and pointer operations.** The backend checks integer addition, subtraction, and multiplication for overflow. It supports signed comparisons, bitwise operations, and unsigned 32-bit and 64-bit division, remainder, and shifts. Pointer offsets and differences use bytes. Address conversions preserve the machine address. They do not track pointer provenance.
- **Calls.** The backend specializes concrete types and trait implementations. It supports associated return types, indirect calls, and method tables. Dynamic generic calls require a single table constructed in the caller and a finite set of implementations that can be specialized in advance.
- **Limits.** Calls use up to eight argument registers. Stack frames have 16-byte alignment and up to 4,080 bytes of local slots. Stack arguments, floating-point aggregates, associated constants, and arbitrary external type tables remain unsupported.

The [Darwin target](compiler/Darwin.antt) uses little-endian 64-bit pointers, up to 16-byte integer alignment, and 16 KiB pages. The [runtime](runtime/darwin.c) provides page-size queries, standard output, anonymous mappings, and the four global allocation functions. Link it with the library objects. The backend checks the two-word allocation result layout before calling the runtime. Each thread can hold one scratch mapping and must release it before exiting.

## Bootstrap results

The [upstream bootstrap](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source) completed on Linux x86-64 with AVX2 and 32 GiB of memory. The Stage 4 and Stage 5 output directories matched byte for byte. On macOS, the reference frontend translated the seven standard library packages and all sixty-nine compiler packages through typed MIR; both ranges hash-match the Linux reference exactly. The Darwin backend now emits native code across the whole manifest, but building the compiler itself still requires broader layout models, ARM64 instruction coverage, and MIR expression support.

| Comparison at upstream commit `3237c149` | Result |
| --- | ---: |
| Items processed across `core`, `os`, `access`, `global`, `alloc`, `heap`, and `std` | 31,672 |
| Translation batches on macOS / Linux | 232 / 938 |
| Matching MIR definitions | 27,488 |
| Matching skipped items and reasons | 146 |
| Items processed across the 69 compiler packages (`std_lemmas` through `bootstrap`) | 33,620 |
| Matching MIR definitions (compiler side) | 41,243 |
| Matching skipped items and reasons (compiler side) | 0 |

Of the 17,455 standard library function definitions, the Darwin backend emitted **2,873 ARM64 entry points**, deferred 7,179 generic templates for specialization, and could not compile 7,403 functions. Common obstacles include opaque types, unsupported MIR expressions, and unresolved library calls; scalar and writable static data now encode correctly, which cut missing-static failures from 509 to 158. The [object test](tests/library.c) calls nine core functions and four allocation functions. It checks alignment, zeroing, empty allocations, and prefix preservation across resizing and allocation failure. Most emitted functions have yet to be exercised individually.

### Reproduce the standard library checks

Start with `make setup-bootstrap` after the quick start. This fetches the additional sources required by the following targets. They are separate from `make check`.

| Target | Output or comparison |
| --- | --- |
| `make bootstrap-inputs` | Generate ABI tables, logic and source digests, and the dependency manifest in `.build/bootstrap/` using macOS shell tools. |
| `make bootstrap-core` | Compare the scalar IR for `kernels/` and `state/` using full core declarations and the minimal core. |
| `make bootstrap-std` | Resolve [selected functions](compiler/Std.antt) by full path and [exercise](tests/stdlib.c) B-tree, hash table, vectored I/O, and heap calculations on ARM64. |
| `make bootstrap-bodies` | Translate all seven packages in batches. Reruns reuse declarations in `.build/names/` and translated batches in `.build/bodies/<digest>/`. |
| `make std-objects` | Emit `.build/library.o` from completed contiguous batches, validate the exports, and write function-level results to `.build/library.json`. |

> [!IMPORTANT]
> `make bootstrap-bodies` stops immediately on translation errors. For skipped definitions it finishes all batches, saves the reasons, and exits nonzero. This happens at the pinned revision. To distinguish upstream skips from a porting regression, compare the saved results with Linux.

Copy `Ends`, `Crate_std_lemmas`, and the numbered `Mir` files from the Linux directory `rattle/build/stage1/bootstrap.work/` to your Mac. Then run

```sh
make compare-std LINUX_STAGE1=/path/to/bootstrap.work
```

The comparison checks the item range and hashes the ordered definitions and skipped entries separately, so batch sizes may differ. The expected result is

```text
PASS 31672 items, 27488 MIR definitions, 146 identical skips
```

If you have multiple translation caches, pass `BODIES=.build/bodies/<digest>` to `make compare-std` and `make std-objects` to select one.

### Translate the full compiler on Darwin

For the full compiler comparison, use the Linux reference directory containing `Crate_std_lemmas`, `Ends`, and the numbered `Mir` files through `bootstrap`. The comparison reads the complete package list from the local bootstrap manifest. Kernel generation does not require a self-hosted Darwin compiler.

```sh
make bootstrap-compiler
make compare-compiler LINUX_STAGE1=/path/to/bootstrap.work
make compiler-objects
```

The frontend translates all sixty-nine packages from `std_lemmas` through `bootstrap` in 118 batches of at most 512 items each; every batch is staged atomically, so a rerun reuses completed ranges and translates only what is missing. All 33,620 items match the Linux reference across 41,243 MIR definitions with no skips. The 512-item window keeps packages like `types` within AnTT's default 8 GiB per-task limit; large packages such as `driver` exceed it and need a raised `--memory-limit` on rerun.

Of the 25,645 compiler-package function definitions, the Darwin backend emitted 6,533 ARM64 entry points, deferred 772 generic templates for specialization, and could not compile 18,340 functions. Of those, 7,652 depend on unknown layouts, 4,720 hit unsupported ARM64 or MIR constructs, 3,304 have unknown result types, and 342 reference statics that are undefined upstream; the rest are frame, scalar, struct-field, and type-shape gaps. The [native test](tests/compiler.c) links the Mach-O object and calls eighteen functions covering configuration, item IDs, decoding error construction and borrowed field access, a MIR reader, a list of byte constants, a borrowed list element, both bounds of a parallel work range (`Cut`), integer classification, language defaults, and type table indices.

Use `COMPILER_BODIES=.build/compiler-bodies/<digest>` to select a specific translation for comparison or compilation. The object and JSON report are in `.build/compiler/`. The source list also includes the batches of the seven standard library packages, which the compiler translations resolve dependencies against, but function counts cover only the sixty-nine compiler packages. Translation is complete end to end; what remains before a self-hosted Darwin compiler is emit-side work on those 18,340 deferred functions.


### Use MIR from the upstream compiler

The default binary tests use hand-encoded fixtures. To exercise the upstream compiler, use the matching Stage 1 compiler and Stage 2 core interface on Linux. From the upstream `rattle/` directory, point `RATTLE_METAL` at a copy of this repository.

```sh
export RATTLE_METAL=/path/to/Rattle-Metal
probe=$(mktemp -d)
for example in qsa pair; do
    cp "$RATTLE_METAL/tests/frontend/$example.rt" "$probe/lib.rt"
    build/stage1/bootstrap mir --library-crates core,os,access,heap,global,alloc,std \
        --crate-name probe --interface build/stage2/core.interface \
        --output "$probe/$example.mir" "$probe/lib.rt"
done
echo "$probe"
```

Copy both MIR files to your Mac and run the following commands from Rattle-Metal.

```sh
make formal-arm64 MIR=/path/to/qsa.mir
make formal-pair MIR=/path/to/pair.mir
```

These tests compile and run the binary MIR. They check column indices and both branches of the generic pair example. They do not run upstream proof checking.

### Call AnTT from C

After `make setup-bootstrap`, run `make antt-host` to build the upstream Rust facade with the pinned nightly toolchain. The first build may fetch Cargo dependencies. The [C API](runtime/antt.h) accepts a cache path, a prelude, and an expression of type `Option (List ℕ)`. It returns the required byte count, leaves an undersized buffer untouched, and returns `SIZE_MAX` on failure.

The local bridge generates `.build/antt-host/facade.h` with `rattle_facade_*` names. To link the upstream symbols instead, copy `build/stage2/antt.shims` from a trusted Linux bootstrap and run

```sh
make formal-antt ANTT_SHIMS=/path/to/antt.shims
```

This compiles the supplied Rust source and checks the signatures and linked Mach-O names of **125 functions and 16 destructors**. The [C test](tests/antt.c) looks up public functions, exports and imports an interface, evaluates an expression, and passes the resulting bytes to ARM64 `block_col`. For block 127 and lane 3 the result is 511.

A `T *` argument transfers ownership. A `T **` argument borrows the handle. Release each untransferred handle exactly once with the matching `rattle_facade_drop_*` function. The generated header handles the extra indirection of upstream destructors. Strings must be valid UTF-8 and even empty slices need a non-null pointer. Copy returned views before mutating or releasing their owner.

## Gabbro integration

Use sibling checkouts of the `develop` branches with [Gabbro](https://github.com/Ryuchen/Gabbro/tree/develop) at `../Gabbro`. The integration results below use Gabbro `5efeb4c1` and Rattle-Metal `557337d`. Check compatibility with `make verify-header` before running integration tests. The standalone tests above work without this checkout.

```sh
make headers
make verify-header
make -C ../Gabbro build
make replay
make benchmark
make model MODEL=/path/to/qwen4
```

`make headers` writes five standalone operator headers under `.build/`. `make verify-header` compares them byte for byte with `../Gabbro/src/gabbro/cpp/`. Neither command modifies Gabbro. Only `make model` requires weights.

### Generate the Qwen4 layer plans

The 235 model and runtime programs in `Gabbro/engine/layers` describe projection layouts, the PLE window, GDN recurrence, attention and sparse selection, expert routing, residuals, and graph capture and replay. The stack runs 30 GDN layers and 10 attention layers. External drafts can collect five intermediate representations during the same pass. The restore plan rolls the PLE window and 30 GDN states back to the accepted prefix.

Rattle resolves weight names and quantization overrides, validates layouts and packs projection groups. It pairs LoRA tensors, checks their target layers and schedules the two products. It also drives vocabulary loading, the byte-pair merge heap, chat formatting, incremental UTF-8 decoding and token selection under JSON schema constraints. The host reads JSON and mapped files, runs PCRE2 and stores the vocabulary.

The runtime plans compute tensor strides, offsets and allocation sizes, walk dependencies for graph capture and execution, and schedule Metal bindings and barriers. Graph capture checks input aliasing and connectivity. Capture, scheduling and replay use the same 64-bit slot encoding for constants. The ANE plans group MTP tiles by available slots and order shared expert launches and merges. The native host owns the IOSurfaces, command buffers and completion events.

The generation plans select the draft policy, control cancellation checks and track the remaining output budget. The prefix plans enumerate snapshot slots, restore cache state, split and search radix tree edges, probe disk checkpoints longer than the best in-memory match, and evict snapshots under byte and block limits. PLE row selection and prompt indexing use the low 64 bits of each wrapping operation. The host owns the tables, mapped files and snapshot contents.

The prefill plan resumes from a cached prefix, separates the final prompt row, and schedules checkpoint saves and the first token. If the caller stops on that token, the plan returns before seeding the next draft. The proposal window bounds speculation by the verification partition and chooses between prompt lookup, native MTP and external drafts. The draft chain publishes the pending MTP state on a lookup hit and stops expanding guesses at a turn boundary.

The decode round settles drafts before delivering accepted rows. Model execution coordinates capture and replay with state bindings, buffer dependencies and output ranges. The attention and router plans select dispatch dimensions and scratch space.

The native MTP draft plan schedules input projection, attention, expert routing and residuals. It selects the short-window path only for text without adapters, with at most four rows reaching or crossing the end of the prompt. The graph plan chooses eager execution, capture, or replay for a given window. Rattle assigns unique exports, rebinds each dispatch in a fused graph, and schedules input moves and copies for unfused replay. Replay requires matching KV capacity, attention partition count, and sparse mode. Partition selection also limits the verification depth so a window never changes the reduction order of an earlier row.

The sampling plan selects forced, constrained, greedy, or stochastic draws and applies top-k, min-p, and top-p in order. The plan searches the cumulative probabilities for the selected token. Rattle applies bias and penalties and computes the cumulative probabilities with scalar FP64 arithmetic. Rattle ranks candidates with a heap and advances MT19937 twice for each uniform draw, even with a single candidate. Gabbro stores the generator state and supplies exponential and logarithm functions. The generation window stops at the first mismatch. Only tokens through that row update the thinking budget and penalty counts.

During graph capture, the Rattle plan walks the dependency graph with an explicit stack and records the final read of each temporary. The slot selector chooses the smallest suitable block whose last read precedes a retained Metal barrier. Inputs, constants, scratch space, and returned tensors stay separate.

Rattle selects the draft vocabulary, refreshes the shortlist, excludes alignment padding from confidence estimates and updates the per-depth timing and acceptance estimates. The GPU proposes the highest-scoring draft token. Only the target consumes the random stream and updates penalties and thinking budgets. Cost scheduling can stop a chain before the next draft when its expected gain falls below the measured incremental cost or the entire window is projected to be slower than serial decoding. A Metal reduction estimates the maximum probability over distinct shortlist entries. Fixed-depth requests do not use this decision.

The depth plans price each legal verification window against serial decoding. Prompt matching can still find a continuation when the cost policy pauses model proposals. Stochastic decoding projects the target scores without computing an unused argmax.

The scratch layout plan aligns operator and graph allocations to 256 bytes. The encoder plan prepares outputs, orders dispatches and inserts barriers for shared scratch storage. The host binds Metal buffers and submits commands. GDN capture and replay use the same plan to map checkpoint rows to graph inputs and outputs.

The bundled GDN projection accepts one to eight rows. Native MTP verification uses up to four rows and joint DMTP verification can use all eight. Multi-row verification writes the final state and retains keys, decay and FP32 update factors. On a rejection, the recovery kernel reconstructs the accepted prefix from the original state in the same arithmetic order. Text attention combines RMS normalization and rotary embedding while preserving the intermediate half rounding.

Grouped expert routing builds tile ranges directly from the route histogram and omits the per-route expert ID buffer. The grouped gate and up projections reuse an input tile and write only the gated result. Both target and draft decode can apply the expert residual before storing the four hidden streams. Draft HC packs compatible down and injection weights together and writes the activated and injection outputs in a single dispatch.

The draft vocabulary plan keeps the standard shortlist when a rejected proposal is corrected by an in-range token without adapters. Target verification always uses the full vocabulary.

The GEMM plan selects tile dimensions, grid size, and thread count for quantized prefill, FP16, and grouped experts. The HC plan schedules two down-projection rows per SIMD group for single-token decoding and four for verification. Each up-projection group shares activations across 128 outputs.

The packed MIR workflow also generates ten Metal kernels. Six implement accepted history, [GDN activation](kernels/gdn_activation.rt), recurrent updates and checkpoints, normalization and gating, rotary embeddings, and [attention output gating](kernels/gate_heads.rt).

The other four kernels use Metal SIMD-group matrices. Gabbro's `engine/kernels/tiles/bindings.json` maps opaque `u32` handles to per-lane fragments or matrix values using the [shared matrix primitives](compiler/tiles.py). The Rattle programs specify indexing, arithmetic order, synchronization, and tile traversal. Metal provides the load, shuffle, and matrix instructions.

| Program | Inference path |
| --- | --- |
| `quant_tile.rt` | Wide quantized projections use 256 threads per 64×64 tile. Projections with up to 32 columns use 128 threads, with a 32×8 tile for up to eight columns. Grouped experts and dense FP16 use 128 threads per 32×32 tile. The unpacker supports 2, 3, 4, 5, 6, and 8-bit affine weights. |
| `prompt_matrix.rt` | Short, wide projections with cross-byte extraction, FP32 dequantization, and four accumulation stripes. |
| `prompt_delta.rt` | An eight-row triangular solve for GDN, including the partial final block and FP32 state handoff. |
| `sparse_tiles.rt` | Indexed attention over 512 selected blocks and the causal tail. The online softmax uses an explicit fused multiply-add for its denominator. |

Tile templates use `@const(name)` to read positive `u32` constants from the kernel's MIR. The Rattle source can also specify `split_tile_step` for separate full and partial tiles or `unroll_bound`, `unroll_step`, and `unroll_count` for a fixed loop.

The [Metal generator](compiler/group.py) turns single-use MIR loop guards into loop conditions and exposes constant steps to the Metal compiler. It requests full unrolling for small fixed tile loops. For GDN, it emits the same MIR body twice, once with eight valid rows and once for the partial tile. The GPU tests cover 7, 8, 9, and 23 rows and compare both the output and final state. Quantized projections require each split to contain whole weight groups of 32, 64, or 128 elements. Dense FP16 projections still mask the last tile.

The generator specializes the KV reader for packed or plain storage and emits buffer bindings. The [standalone fixture](tests/tiles.metal) selects 3-bit weights and plain KV. The [GPU checks](tests/check.mm) run both source and offline libraries. Gabbro's model suite checks more weight formats, grouped expert routing, strided V, and packed KV.

Eight Rattle helpers in `Gabbro/engine/kernels/tiles/helpers` handle expert offsets, tail reads, unpacking, panel initialization, loads, accumulation, gating and stores in the tiled matrix product. Four more handle transposed row loads, tile scaling, subtraction and recurrent state updates in GDN.

The 94 Rattle bodies in `Gabbro/engine/kernels/decode` cover strided copies, ANE packing and scaling, embeddings, PLE, HC normalization and projections, affine and dense products, LoRA, GDN, QSA, attention, MoE and the DFlash2 and DMTP drafts. The [fragment generator](compiler/fragments.py) maps typed operations to Metal loads, stores, SIMD reductions and matrix instructions. The [dispatch generator](compiler/programs.py) lowers 101 functions from the packed MIR of `engine/dispatch.rt` into inline host calls. Rattle selects the grid, threadgroup size and buffer slots, including conditional layouts. `engine/dispatch.json` describes the host and device interfaces. `engine/constants.rt` supplies model dimensions, weight names, tokenizer patterns and grammar strings.

Templates in `Gabbro/engine/metal` define Metal address spaces, scalar types and specialization parameters. `@model(name)` reads a numeric scalar from `Gabbro/engine/constants.rt`. Each `@kernel` produces an entry name and a signature. Each `@body` expands a Rattle function from packed MIR. The source digest covers templates as well as Rattle programs. Changes to templates alone can reuse existing MIR. The generator writes the ANE kernels to `rattle/ane_hybrid.metal` for offline compilation.

Radix selection shares one cutoff and compaction algorithm across direct, local and merge dispatches. Equal scores favor later blocks. Partition indexing packs four-token blocks into 16-bit entries. Split attention reads the actual KV strides and publishes partial results and normalization statistics for the merge.

Model sources live in `Gabbro/engine`. This repository provides the backend, shared kernels, and five [state programs](state). From this checkout on Linux, export the sources and packed MIR with a trusted Stage 5 compiler at the pinned revision.

```sh
sh compiler/export-layers.sh /path/to/rattle/rattle /tmp/qwen4-mir ../Gabbro/engine
```

Copy the output directory to the Mac. Alternatively, run the export on the Mac with `RATTLE_CONTAINER` set to a running Linux container and the first argument pointing to the Stage 5 checkout inside it. After `make setup`, run these commands from Rattle-Metal.

```sh
export MIR_DIR=/path/to/qwen4-mir
make -C ../Gabbro engine
make -C ../Gabbro verify-engine
make verify-layers
make -C ../Gabbro check-all MODEL=/path/to/qwen4
```

`make engine` in Gabbro checks the backend and shared sources against `engine/toolchain.sha256` and rejects stale MIR sources. It emits `rattle/plans.s`, declarations, callback bindings, `rattle/decode.h`, `rattle/programs.h` and ten kernel headers under `src/gabbro/cpp/`. A normal Gabbro build verifies the checked-in artifacts and assembles the plans locally without a sibling checkout.

The service and model checks link the same 240 Darwin ARM64 functions (235 model and runtime plans plus five shared state functions). Scalar calls use the C ABI with 32-bit or 64-bit unsigned arguments and results. Callback plans receive a context, a pointer to scalar arguments and a callback. Plans without scalar arguments receive a null argument pointer. The host maps opaque handles to typed, invocation-local slots using `engine/handles.json`. If a callback throws, the plan exits immediately and the host rethrows the exception. The host owns tensor storage and submits commands. Callbacks carry unsigned 32-bit and 64-bit integers and double-precision values in 64-bit words. The callback returns value bits in `x0` and an independent exception flag in `x1`. Standalone scalar FP64 calls use the Darwin floating-point registers. The ARM64 backend lowers `half_from_f32_bits` and `half_via_f32` to `fcvt` conversions. The latter rounds to FP32 before converting to FP16. `root_f32` uses single-precision `fsqrt`.

`make formal-layers` runs the [ARM64 dispatch cases](tests/layers.cpp) and tests Metal source and offline libraries. `make verify-layers` also compares the generated files byte for byte with Gabbro. Gabbro's model checks reconstruct all 40 layers during prefill and check cache state, single-token decoding, verification widths two through four, 160 graph captures and 200 replays. These checks do not prove floating-point equivalence.

### Speculative decoding

A verification window includes one known token plus the proposed continuation. The [decode plan](https://github.com/Ryuchen/Gabbro/blob/develop/engine/layers/decode_round.rt) commits the matching prefix before delivering tokens to the caller. Only target sampling advances the random stream.

| Path | Candidate generation | Target verification |
| --- | --- | --- |
| Native MTP | Chain up to three predictions on the GPU. The cost policy can shorten the chain or choose serial decoding. | Up to four rows. The target uses the full vocabulary even when proposals use a shortlist. |
| DFlash2 | Project five target features into the external draft. Gabbro can offload prompt context and KV projections to the Apple Neural Engine. | Up to two four-row segments. The second runs only after the first passes and the boundary token matches. |
| DMTP | Use the MTP head for the first candidate. Condition a five-layer Metal draft on that prediction and propose up to six further candidates. | One joint window of up to eight rows. A rejection restores the accepted GDN and PLE state and preserves the QSA history needed for the next block. |

The [DMTP block](https://github.com/Ryuchen/Gabbro/blob/develop/engine/layers/dmtp_block.rt) uses the known token, the first prediction and six consecutive mask IDs. Gabbro collects features from layers 0, 10, 20, 30 and 39. Six new Rattle kernels handle input conditioning, convolution, rotary embedding, attention, gating and history updates. Four draft layers use sliding attention and the fifth reads the full confirmed context.

The [adaptive router](https://github.com/Ryuchen/Gabbro/blob/develop/engine/layers/dmtp_route.rt) compares moving averages of microseconds per emitted token. It samples both paths when the window permits, probes the alternative every 16 rounds and chooses native MTP when fewer than four candidate slots remain. Fixed-depth requests can use DMTP with as few as two slots.

The Metal backend specializes bounded loops, converts Boolean indices to `u32` and preserves explicit half-precision rounding at gate boundaries. [Token selection](kernels/top_token.rt) can reduce packed candidates or emit a score and index per partition. The target resolves ties in favor of the lower token ID.

#### Integration evidence

- **Compiler and dispatch.** `make verify-layers` checks generated artifacts, executes ARM64 tests for routing and segment boundaries, and runs selected kernels from source and offline Metal libraries. The tests exercise shared ANE tile scheduling through callbacks.
- **On-device generation.** Gabbro's native and MLX fingerprints matched across 1,526 lines. Additional M1 Max checks covered all eight rollback lengths, a 4,096-token prompt and seeded sampling. A separate FP32 calculation on a small fixture reproduced the six tail candidates with a final hidden-state relative L2 error of 0.14%. The fixture used a fixed first candidate and shared target scores.
- **Throughput.** Across 96 measured oQ4e requests, every configuration produced the same token IDs for a given prompt. Three-candidate DMTP reached 55.0 decode tokens/s versus 41.4 for DFlash2 and 64.2 for native MTP at the same depth. Native adaptive MTP led at 70.0 tokens/s. See [Gabbro's benchmark table and methodology](https://github.com/Ryuchen/Gabbro/blob/develop/README.md#m1-max-results).

These are measurements on one M1 Max. The [proof scope](#verification-scope) covers selected integer properties. Full-model equivalence, maximum-context execution and end-to-end parity with the upstream CUDA implementation remain open.

### Replay a mask graph

[`MaskReplay`](integration/gabbro_mask.h) caches the last execution plan and returns a Boolean tensor shaped `[1, 1, rows, stride]`. Changes to shape, type, or output row stride rebuild the plan. Each execution rebinds the input, start position, and two nonnegative element strides. This supports offsets, padded rows, and transposed views without copying.

| Two-dimensional input | Execution plan |
| --- | --- |
| 512 `uint32` block IDs per row | Run the generated mask directly. |
| Nonnegative `float32` scores for all complete blocks | Use `top_mask_plan` to select blocks and write the mask in one dispatch. |

The [replay tests](tests/model.cpp) check direct view binding, a single fused dispatch, and the absence of a temporary index buffer. They compare ties, noncontiguous input, and the 2,048-token boundary against a CPU reference. They also exercise output slicing, plan rebuilding, discarded results, and invalid bounds.

The [model harness](tests/model.sh) modifies a temporary copy of Gabbro's headers to include the original two-dispatch path. Two sessions prefill 2,048 tokens and process seven more. The test compares encoded pipelines and hidden states, then decodes five single tokens and compares all logits and replay counts.

### Session state and profiling

The [state functions](state) separate five decisions from tensor storage and callbacks. `verify` controls whether to check the next row. `settle` computes the commit position, accepted draft count, token history, and recovery positions. `delivery` handles end tokens, cancellation, and output limits. `checkpoint` chooses when to save a snapshot. `resume` selects the next draft input range. Gabbro owns the tensors, snapshot storage, and on-disk format.

`make benchmark` compares the original and fused GPU paths using the same inputs and seed 42. It warms up each path twice, alternates 21 rounds of 64 repetitions, and compares output bytes. It reports median and P95 GPU time in microseconds using command-buffer timestamps. Compilation, uploads, and other model operations are outside that interval.

To collect a decode baseline, set `MODEL` to the model directory and run from the project root with the same machine, build, and settings for every trial.

```sh
export MODEL=/path/to/qwen4
out=$(mktemp -d "$PWD/.local/decode.XXXXXXXX")
for i in 1 2 3; do
    ../Gabbro/src/gabbro/profile-decode "$MODEL" 2048 32 > "$out/$i.tsv"
done
python3 tests/decode_profile.py --steps 32 "$out/"*.tsv > "$out/summary.json"
```

The [profile reader](tests/decode_profile.py) aligns step numbers and token IDs, computes throughput from measured step times, and reports latency in milliseconds, nearest-rank P95, and peak sampled process memory. The workload excludes four warmup steps. It measures steady-state decoding only.

## Contributing

For a kernel change, start with the corresponding [Rattle source](kernels), [properties](proofs/src), and [device tests](tests/check.mm). Keep the reference snapshot independent so it can catch changes in generated behavior. Run `make check offline` and include the device, toolchain, commands, and any untested cases in your report. For changes that affect Gabbro, check the generated headers and run the relevant integration tests.

The [roadmap](ROADMAP.md) covers the compiler port, kernel generation, and the planned migration of inference workloads.

## License and acknowledgments

Rattle-Metal is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and modifications. The reference kernels come from [Gabbro at `54bd9567`](https://github.com/Ryuchen/Gabbro/tree/54bd9567896aae1c4b30bb7dc2a96d1fb11fda22/src/gabbro/cpp), including routing work derived from oMLX. The toolchain builds on Anthropic's Rattle and AnTT. Separately downloaded dependencies retain their own licenses.
