# Rattle-Metal and Gabbro roadmap

The goal is to write, verify, and compile Gabbro's inference core in Rattle on Apple Silicon. The first target is Qwen4 on an M1 Max. End users should need only the native Gabbro application and model weights.

The first milestone is a reproducible QSA causal mask. One `.rt` file must generate an ARM64 reference function and a Metal kernel. Both must agree with independent implementations in standalone tests and run through the intended path in a real model. Each phase records what runs, what has been proved, which cases have been tested, and which components still need to be trusted.

## 1. Starting point and current status

### Starting point

| Baseline | What worked | What remained open |
| --- | --- | --- |
| Rattle-Metal `bb0bcc8` | 19 handwritten integer properties, three helper definitions, six families of Metal operators, and independent CPU references | No automatic link between the properties and the semantics of the Metal snapshot |
| Early native experiment | AnTT checked 91 reference frontend modules. The QSA column calculation produced MIR, and the frontend caught type errors. | The experiment used an empty `core` and relied on printed MIR. It accepted a function that returned 7 despite promising 8. |
| [Gabbro at `54bd9567`](https://github.com/Ryuchen/Gabbro/tree/54bd9567896aae1c4b30bb7dc2a96d1fb11fda22) | Native tensors, command submission, graph replay, MTP rollback, prefix snapshots, and model regression tests | Model rules and hardware scheduling were intertwined. Generated code had yet to enter the execution path. |

### What works today

- **Kernel generation.** Run `make check offline` to reproduce the [kernel walkthrough](README.md#kernel-walkthrough). The compiler derives visibility decisions, fixed-length scans, row and column indices, threadgroup width, and buffer slots from Rattle source. AnTT checks scalar postconditions along each supported path. The backend assigns one threadgroup per row, and the host checks view bounds.
- **Graph replay.** With a [compatible Gabbro checkout](README.md#gabbro-integration), `make replay` exercises the [replay adapter](integration/gabbro_mask.h). It checks direct access to noncontiguous views, plan reuse at different positions, and rebuilding after a shape change.
- **Operator integration.** The Gabbro integration uses a [single dispatch for Top-512 selection and masking](kernels/top_mask.rt) when it needs a dense mask. Generated routines also build partitioned indices and ordered block lists. The integration also covers Argmax, KV appends, GDN history recovery, INT8 KV packing, MoE Top-8, and MTP state decisions.
- **Layer plans.** The [packed MIR workflow](README.md#generate-the-qwen4-layer-plans) generates the shared GDN and attention execution plans, projection layouts, PLE, QSA, and MoE decisions. The same input produces ARM64 objects for callback tests. Gabbro runs all 30 GDN and 10 attention layers with generated C++ plans, including DFlash taps and state restoration. Nine generated kernels cover activation, recurrent updates, normalization, RoPE, attention gating, tiled and striped projections, the GDN prompt solve, and indexed sparse attention. The [decode programs](kernels/decode) generate 54 additional Metal bodies for embeddings, HC, PLE, GDN, dense and quantized projections, QSA, prompt and decode attention, routing, and expert execution. Plans also select GEMM and HC threadgroup layouts, schedule the MTP draft layer, and decide when to capture or replay a graph. Attention and verification share the same partition thresholds. Generated plans resume prefill, schedule prompt lookup and draft proposals, and control sampling. They commit thinking and penalty state through the first mismatch and reuse graph temporaries after their last read and a barrier. The decode round, graph output bindings, dependency barriers, router layout and attention dispatch use generated plans. The host supplies sampling probabilities, the random stream, Metal resource bindings and command submission.
- **Device tests.** The [mixed-precision dot product](kernels/reduce.rt) exercises FP16 reads, FP32 arithmetic, SIMD reductions, and threadgroup memory. With Gabbro, `make benchmark` measures the two dispatch strategies. `make model MODEL=/path/to/model` compares the dispatched pipelines, hidden states, subsequent logits, and full-model replay.
- **Compiler port.** The [Linux bootstrap and standard library comparison](README.md#bootstrap-results) are complete. Linux Stages 4 and 5 produced identical files. All seven packages matched across Linux and macOS, including 146 upstream skips. The [first twelve compiler packages](README.md#translate-the-first-compiler-packages-on-darwin) matched Linux across 7,244 MIR definitions. The Darwin backend emitted 824 compiler and 2,474 standard library entry points. Native tests cover configuration, item IDs, decoding errors, MIR readers and constants, parallel work ranges, type table indices, integer classification, language defaults, and duration conversions. The backend now selects leading or embedded tags and addresses borrowed and local aggregate fields. Raw pointers retain the null value when stored in enums. Darwin supplies the global allocator. Native tests exercise allocation failure, pointer arithmetic, and checked integer operations. Opaque layouts, unsupported MIR expressions, and unresolved calls still block self-hosting.

Native Darwin self-hosting, full standard library code generation, proofs for loops and synchronization, and release validation on both model formats remain open. The existing kernel suite uses the reference frontend. The layer plans and their nine kernels use the upstream Linux compiler. Both workflows rely on handwritten device bindings and platform compilers.

## 2. Target architecture and ownership

| Component | Owner | Responsibilities |
| --- | --- | --- |
| Compiler and verifier | Rattle-Metal | Upstream compiler frontend, MIR, proof obligations, target semantics, ARM64 and Metal code generation, generated interfaces, and verification records |
| Shared operator library | Rattle-Metal | Scalars, tensor views, reductions, parallel memory access, quantization primitives, and their specifications |
| Model and inference core | Rattle sources in Gabbro | Qwen4 layers, model-specific operators, sampling, draft acceptance, session transitions, and execution plans |
| Device runtime | Gabbro C++ and Objective-C++ | Weight mapping, buffer allocation, command queues, synchronization, pipelines, ANE calls, and disk I/O |
| Service | Gabbro C++ | Model lifecycle, tokenization, resource budgets, cancellation, protocols, streaming, tools, and user interface |

Keep the repositories independent. Rattle-Metal will publish a versioned toolchain and interface definitions. Gabbro will pin a toolchain version and compile its model sources at build time. The first operators use Gabbro's existing Metal source loader. The release build should ship precompiled ARM64 objects, Metal libraries, and interface descriptions. Installation should require no Rust, AnTT, Bazel, or adjacent source checkout.

Gabbro retains a single tensor allocator and owns command queues. Generated plans describe reads, writes, and lifetimes. At binding time the host validates shapes, byte ranges, aliasing, and device capabilities. Preserve the single active model, serial generation, existing APIs, weight formats, adapters, and cache compatibility. Concurrent scheduling is a separate project.

## 3. Delivery phases

| Phase | When work can start | Evidence needed to advance |
| --- | --- | --- |
| 1. Baseline | Complete | Repeatable property checks, historical counterexamples, and CPU and GPU comparisons |
| 2. Toolchain | In progress | Demonstrate QSA generation and execution, then separately show that verified MIR from the upstream compiler feeds the same generator. |
| 3. Operators | A generated kernel and stable interface are available for a test build. | Each of the first six operator families passes contract, model, and performance checks before its production call sites switch. |
| 4. Inference state | Specifications and regression traces can proceed now. Production use depends on the contracts and host interface. | Partial acceptance, cancellation, snapshot restoration, and branching continuations agree with the reference. |
| 5. Model and plans | State interfaces are stable and the required operators have defined interfaces. | Both Qwen4 formats pass full-model generation, graph replay, and standalone installation tests. |
| 6. Performance and backend proofs | Target semantics and benchmarks can start now. Optimization needs a stable reference. | Each replacement meets its performance target and publishes the proof scope and remaining assumptions. |

The phases describe delivery order. Compiler bootstrapping, kernel generation, state specifications, performance baselines, and target semantics can progress in parallel. Run the two repositories' tests serially on the same M1 Max to avoid contention for unified memory.

## 4. Phase 2 implementation

### 2A. Make the frontend experiment reproducible

1. Track the four examples, AnTT driver, and dependency manifest. Pin the [upstream revision](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) and reproduce the build from an empty directory. Keep raw logs, caches, and binaries local.
2. Export a versioned, structured MIR subset from typed AnTT values. Preserve signatures, bit widths, overflow behavior, control flow, memory accesses, and source locations. Keep the diagnostic output of `antt nf` out of the long-term interface.
3. Record a contract as verified only after formal verification succeeds. Block a verified release if a proof is missing, an instruction is unknown, a type is unresolved, or the target mismatches. Report the source file and reason.

Check the QSA multiply-add, fixed-size array reads, and loops with different upper bounds. The minimal `core` contains `Copy` and a simplified `MutSlice`. Validate the full standard library separately.

### 2B. Run the same source on CPU and GPU

Start with fixed-width integers, Booleans, branches, bounded loops, and contiguous tensor views. Exercise `block * 4 + lane` before generating the complete mask. Specify valid inputs, out-of-bounds behavior, and overflow conditions for every operation.

| Output | Initial implementation | Failure cases to catch |
| --- | --- | --- |
| ARM64 function | Generate restricted C, compile it with the host Clang, and invoke it through the C ABI. | Incorrect sign extension, multiply-add overflow, and confusion between byte and element offsets |
| Metal kernel | Generate Metal Shading Language (MSL) from structured IR, with explicit per-thread write ranges and barriers. | Incorrect threadgroup sizes, duplicate writes, missing barriers, and tail overruns |
| Binding description | Derive host argument order and kernel bindings from one signature, including access modes, lengths, and alignment. | Misplaced outputs, views outside their buffers, and illegal overlap between inputs and outputs |

The initial CPU path trusts Clang and the platform ABI. Keep an independent handwritten CPU reference to catch mistakes shared by both generators. Any parallel transformation that changes evaluation order needs its own proof or test.

### 2C. Validate the first candidate in Gabbro

Use `causal_mask` in `qsa.h` as the first candidate. Start with preselected block IDs. Validate block scoring, Top-512 selection, and sparse attention separately.

- Short rows use dense causal visibility. Long rows select complete blocks, retain the visible tail of zero to three positions, and clear every future column. Specify ID validity, uniqueness, and output row stride. Check those preconditions at the real call sites.
- Start with the original 36 cases and 3,645,640 output bytes. Add nonzero offsets, row padding, guard regions, invalid indices, and undersized buffers. Rule out invalid inputs by proof or reject them at the call boundary before GPU submission.
- Match the [test harness](tests/check.mm) to `MathModeSafe` in Gabbro's `metal_plan.h`. Record the SDK, compiler flags, and device. Compare handwritten CPU, generated CPU, original Metal, and generated Metal outputs.
- Exercise real `gbr::Tensor` objects, `native::Plan`, and graph replay in a Gabbro test build. Cover offsets, threshold crossings, cancellation, and continuation. Record the kernel identifiers that actually ran.

**Acceptance requires byte-for-byte agreement across all four paths.** Guard regions must remain intact, tests must detect deliberately incorrect tails or bindings, and the model must execute the generated kernel. These results establish device coverage. A production switch also requires the [release checks](#9-production-acceptance-and-rollback).

### 2D. Port the upstream compiler in parallel

Use the [reference frontend](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/reference/README.md) for generation experiments. The upstream compiler handles borrow checking, contracts, and proof obligations. Review the following milestones independently.

1. **Establish the Linux reference.** Pin the Linux x86-64 toolchain and follow the [upstream bootstrap procedure](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/bootstrap/README.md). Retain the standard library results, language tests, and verified MIR for development and cross-checking.
2. **Separate host and target.** Remove assumptions about GNU tools, musl, Linux paths, and cache identities from the Darwin build. Define the ARM64 layout, calling convention, object format, linking, startup, threading, allocator, and AnTT interface. Test each in native programs.
3. **Build the first Darwin compiler.** Add a Darwin cross-compilation target on a supported host. Implement the language features needed to compile the compiler, then link the native runtime and AnTT. The resulting compiler must start on an M1 Max. The restricted scalar C backend alone cannot build it.
4. **Complete native self-hosting.** Rebuild the compiler on the Mac and compare two consecutive builds with identical settings. Investigate every difference. Check the minimal core, full standard library, borrow checker, and contract integration separately. Keep independent AnTT checks and document platform differences and coverage gaps.

The [ARM64 backend and runtime](README.md#arm64-backend) support nested integer aggregates, selected enum layouts, function pointers, and limited dynamic generic dispatch. `make std-objects` generates machine code for supported library entries. `make formal-antt` checks the hashed Stage 2 symbols. `make formal-arm64` and `make formal-pair` exercise binary MIR exported on Linux.

The next step is to feed the exact MIR covered by verification into the generator and trace each output back to its input. If the two frontends disagree, use the verified upstream compiler output for the release. Running the experimental frontend alone cannot establish this link.

## 5. Phase 3 operator migration

Treat each row as an independent replacement. Introduce the candidate in a test build, then switch production calls after it passes [Section 9](#9-production-acceptance-and-rollback). Keep the independent test reference and remove the old production implementation once it has no callers.

| Order | Gabbro entry point | Behavior to preserve | Cases that expose errors |
| ---: | --- | --- | --- |
| 1 | `qsa.h` | Dense and sparse masks match the reference byte for byte. | Row lengths 2,047, 2,048, and 2,049, plus transitions between complete blocks and tails |
| 2 | `metal_head.h` | The smallest token ID wins a tie for the highest score across the vocabulary. | Ties across SIMD groups and a maximum at the final token |
| 3 | `metal_attention.h` | KV appends, growth, and in-place writes preserve snapshot isolation. | Grow past the capacity boundary from 127 rows, then branch from an earlier snapshot. |
| 4 | `gdn.h` | Retain the last three rows of accepted convolution history. | Corrupt rejected rows after keeping one or two rows. Check the view when keeping at least three. |
| 5 | `kv_int8.h` | Scales, rounding, and packed layout match exactly. | All-zero groups, minimum scales, positive and negative half steps, and both ends of every group |
| 6 | `verify.h` | MoE ties favor larger expert IDs. Preserve output order and normalization. | A tie between ranks eight and nine, and ties introduced by FP16 rounding |

Validate discrete decisions first. Add floating-point paths as FP16, FP32, and SIMD reduction support becomes available. Specify the input range, special values, accumulation order, rounding points, and error bounds for each operation. Token choices, expert IDs, and cache addresses must match exactly even when a numerical tolerance applies to scores.

## 6. Phase 4 inference state

Extract pure state transitions from `decode.h::generate` and `model.h::Session::settle`. Initially, C++ applies the returned update plan to existing buffers, and tests compare old and new decisions. Once production switches, only one implementation may decide how to commit each piece of state.

```text
Committed state S and input window X
    |
    +-- Verify candidates using temporary state and checkpoints
          |
          +-- Error or cancellation
          |     Discard uncommitted results and invalidate affected snapshots.
          |
          +-- Target model keeps k rows
                Commit the first k rows of X.
                Update visible ranges and confirmed history.
```

The central acceptance condition is

```text
Visible(Commit(Verify(S, X), k)) ≈ Visible(Serial(S, X[0:k]))
```

Both executions start from the same snapshot and use the same chunking and reduction policies. Compare next-step logits, output after branching, valid history, and logical positions. Unused capacity and unreachable discarded bytes may differ.

- **Count inputs and drafts separately.** A window contains the current token and up to three drafts. Keeping `k` input positions accepts `k - 1` drafts. A corrected token from the target model becomes input on the next iteration. Keeping two rows of a four-row window advances the position by two and the accepted draft count by one.
- **Restore all dependent state.** Expose only committed KV and QSA rows. Restore the matching FP32 GDN recurrence checkpoint and three rows of convolution history. Align PLE, the previous two tokens, draft progress, DFlash2 captures, and deferred computation.
- **Track delivery independently.** Distinguish processed inputs, confirmed outputs, and outputs already sent. Preserve the existing rules for random sampling, penalty counters, constraints, thinking budgets, and stopping. Cover rejection, EOS, length limits, and callbacks that stop a stream.
- **Preserve complete prefix checkpoints.** Truncating a longer branch's KV cache cannot reconstruct recurrent state. Retain cache restrictions for packed KV, vision, and external drafts until compatibility has been established separately. Version disk layout changes and reject incompatible snapshots.
- **Handle failures atomically.** Simulate command failures, allocation failures, and cancellation. Never publish incomplete state as a snapshot. If an in-place write destroys recoverable state, discard that request's session and restart from a valid checkpoint. Never send a token twice.

Exhaust every legal retained length for window widths one through four. Cross each attention partition and cache growth boundary. After every commit, continue with different suffixes and compare multiple steps. Cover ordinary decoding, MTP, prompt lookup, and DFlash2. Changing rejected rows must leave confirmed state unchanged.

## 7. Phase 5 Qwen4 and execution plans

1. **Migrate one layer of each kind.** Define tensor shapes, weight layouts, and preconditions in Rattle. Wrap the validated generated operators and the native operators still in use. Migrate one GDN layer and one attention layer, comparing HC, PLE, MoE, residuals, and layer outputs at each boundary.
2. **Expand to the full model.** Cover all 40 layers, chunked prefill, single-token decoding, verification windows of two to four rows, drafting, and full-vocabulary output. Preserve the supported configurations for LoRA, vision, and ANE. Locate the first divergence by layer and token.
3. **Generate execution plans.** Start with an inspectable, unfused plan. Introduce fusion, reuse, and replay separately. Record the weight version, tensor layout, window width, KV format and capacity, attention partition, sparse path, and adapter compatibility. Bind tokens, actual positions, valid lengths, and PLE inputs on every iteration. Select a new plan when compatibility conditions change.
4. **Manage memory and synchronization.** Separate model constants, session state, verification windows, workspaces, and immutable snapshots. Each plan describes read and write ranges, last use, and synchronization dependencies. Delay buffer reuse until outstanding commands, snapshots, and callers have released their references.
5. **Validate the installed application.** Load both model formats in a clean environment without the development toolchain. Test model switching, warm caches, disk recovery, cancellation, and service restarts. Check the CLI, API, streaming behavior, and existing settings. Record the build tool, model format, and operator artifact versions.

## 8. Phase 6 performance and backend proofs

Profile prefill, single-token decoding, speculative verification, and long contexts separately. Use the measurements to prioritize quantized projections, GEMM, GDN, sparse attention, or fused MoE. Change one factor at a time and compare each optimization with the unoptimized plan on identical inputs.

| Boundary | Evidence required |
| --- | --- |
| Source to MIR | Formal contracts, borrow checks, independently checkable proof terms, and a list of frontend components that still require trust |
| MIR to ARM64 | Semantics for ARM64 and the Darwin ABI. Verify instruction selection, register allocation, stack layout, relocations, and calls using independent translation validation or a proved backend. |
| MIR to Metal | Semantics for the supported parallel subset. Prove index coverage, disjoint non-atomic writes, consistent barrier participation, memory visibility, and reduction behavior. Verify each optimization separately. |
| MSL to device execution | Record Apple compiler, driver, and hardware versions and test multiple devices. Machine-code correctness claims also require checkable semantics for the final instructions and evidence for the translation. |
| End-to-end inference | Compose operator contracts into properties of layers, full forward passes, state commits, and snapshot restoration. Document assumptions about external calls. |

The [upstream backend theorem](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/compiler/backend/refinement/README.md) uses a Linux x86-64 model. Define separate proof boundaries for ARM64, Metal, external calls, and Apple's private ANE interfaces. Retain independent checks and track unresolved proof work. List anything that cannot be checked as a trusted assumption. Record successful hardware runs as test evidence.

## 9. Production acceptance and rollback

### Correctness

- Verify the relevant contracts and check that counterexamples produce the expected outcomes. Trace each artifact to its source, MIR, compiler options, and binding description. Report unsupported features explicitly.
- Build the native reference and candidate separately. Confirm that the candidate actually ran. Cross-check the independent CPU implementation, existing handwritten kernels, generated code, and an MLX reference where applicable.
- Preserve exact discrete results and existing bitwise checks. Set operator-specific floating-point tolerances before testing. For random sampling, compare decisions with a fixed random stream and separately test distributions across seeds.
- Run the [Gabbro test suite](https://github.com/Ryuchen/Gabbro/blob/54bd9567896aae1c4b30bb7dc2a96d1fb11fda22/docs/TESTING.md) end to end. Validate oQ3e and oQ4e separately. If a script covers only one format, add the missing case and identify any combinations that remain untested.

Run the standalone checks from Rattle-Metal.

```sh
make check
```

From the compatible Gabbro checkout, repeat the following command for each model format.

```sh
make check-all METAL_CPP=/path/to/metal-cpp MLX_SDK=/path/to/mlx-sdk MODEL=/path/to/model
```

### Performance and capacity

Compare Gabbro's `main`, a pinned pre-migration revision, and the candidate on the same M1 Max. Hold the OS, compiler, weights, prompt tokens, output length, chunking, sampling, draft settings, KV format, cache conditions, and power state constant. Measure baseline variability and set acceptable regression limits before evaluating the candidate. Alternate runs and report raw measurements, medians, tail latency, and variability.

| Scenario | Required measurements |
| --- | --- |
| Cold start, warm start, and prefix hit | Load time, time to first token, prefill throughput, and matched prefix length |
| Single-token and speculative decoding | Generation throughput, latency per token, acceptance rate, time per iteration, and GPU dispatch count |
| Long contexts and snapshot branches | Peak unified memory, workspace size, disk I/O, swap activity, and energy use |

Cover the 128-row capacity boundary, the 2,048-token mask transition, the 16,384-position reservation path, each attention partition boundary, and the longest context the model allows. The code caps context length at 262,144. Model and request settings can impose lower limits. Report inference runs separately from synthetic boundary tests.

### Rollback

Keep the existing production path if any contract, output, performance, or compatibility check fails. Switch one component per commit and record the last working build and cache format. If a release regresses, restore the corresponding build and reject incompatible snapshots. Never silently change implementations during a request. Release toolchain, operator, and model changes separately so each can be traced and reverted independently.

## 10. Initial work items

| Order | Repository | Deliverable | Acceptance criterion |
| --- | --- | --- | --- |
| 01 | Rattle-Metal | Reproducible frontend experiment | Rebuild and run the QSA multiply-add and scan examples from an empty directory. |
| 02 | Rattle-Metal | Structured MIR and target capability checks | Decode the QSA multiply-add correctly and reject unsupported semantics. |
| 03 | Rattle-Metal | ARM64 scalar generation and C ABI | Invoke the function on an M1 Max and compare valid boundary cases and overflow behavior. |
| 04 | Rattle-Metal | MSL generation and bindings | Generate the complete QSA mask from one source file and match all four implementations. |
| 05 | Gabbro | QSA integration in a test build | Confirm that a real model runs the candidate and report the first difference or evidence of agreement. |
| Parallel A | Rattle-Metal | Upstream compiler reference and bootstrap | Compare upstream and native standard library results and compiler artifacts. |
| Parallel B | Gabbro | State specifications and regression baseline | Replay every retained length, branching continuation, cancellation, and snapshot case. |
| Parallel C | Both | Numerical, performance, and version baselines | Align Metal compilation settings and fix the test inputs and performance criteria before comparison. |

The first review covers one QSA source file, two generated artifacts, four sets of results, and a trace of actual dispatches. The second review follows verified MIR from the upstream compiler through the same generator. Review the first production replacement after both demonstrations pass.
