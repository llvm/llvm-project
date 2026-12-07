# mlir-opt-fuzzer

A libFuzzer target that runs a fixed MLIR pass pipeline over fuzzed
inputs. The in-tree piece is deliberately thin: the pass pipeline is
selected by slug from `MlirOptFuzzerPipelines.def`, and out-of-tree
mutators can be linked in at build time through
`MLIR_OPT_FUZZER_MUTATOR_LIBS` (see below).

## Building with an out-of-tree mutator engine

`mlir-opt-fuzzer` declares a weak reference to
`LLVMFuzzerCustomMutator`. Mutator libraries that define this symbol can
be linked in at LLVM configure time through `MLIR_OPT_FUZZER_MUTATOR_LIBS`
(empty by default). Entries must be wrapped in `-Wl,--whole-archive ...
-Wl,--no-whole-archive`: the target's reference is weak, and weak
references do not extract archive members on their own.

Example using [mlir-mutator](https://github.com/LiRvs-Miria/mlir-mutator)
as the mutation engine. Build it against the same LLVM build tree first
(same compiler and flags — for example
`-DCMAKE_CXX_FLAGS="-fsanitize=fuzzer-no-link"` to match a fuzzer-instrumented
LLVM build; its CMake picks up `-fno-rtti` from the LLVM configuration):

```shell
% cmake -S <mlir-mutator> -B <mutator-build> -DMLIR_BUILD_DIR=<llvm-build> \
    -DCMAKE_CXX_FLAGS="-fsanitize=fuzzer-no-link"
% cmake --build <mutator-build>
```

Then point the LLVM build at the resulting libraries and rebuild the
target:

```shell
% cmake -S <llvm>/llvm -B <llvm-build> \
    -DMLIR_OPT_FUZZER_MUTATOR_LIBS="-Wl,--whole-archive <mutator-build>/lib/Mutator/FuzzerAdapter/libMutatorFuzzerAdapter.a -Wl,--no-whole-archive <mutator-build>/lib/Mutator/libMutatorCore.a <mutator-build>/lib/libMutatorSeedDialect.a"
% ninja -C <llvm-build> mlir-opt-fuzzer
```

With the mutator linked, libFuzzer reports
`INFO: found LLVMFuzzerCustomMutator` at startup. Mutator details
(what is mutated and how) live in the mutator project; the in-tree target
only supplies the input/output handling and the pass pipeline.

## Usage

```shell
% bin/mlir-opt-fuzzer <corpus-dir> [<seeds-dir>] -seed=1 \
    -jobs=4 -workers=4 -max_total_time=300 -max_len=4096 \
    -artifact_prefix=artifacts/ -print_final_stats=1 \
    -ignore_remaining_args=1 --pipeline=cse
```

Everything after `-ignore_remaining_args=1` belongs to the target and is
parsed as cl options. A missing or unknown `--pipeline` slug is a startup
error.

## Findings and the oracle

The target defines mechanically what counts as a finding:

| Stage | Behaviour | Finding? |
|---|---|---|
| Input does not parse | silently ignored | no |
| Input fails verification | silently ignored | no |
| Pass pipeline signals failure | polite exit, no output check | no |
| Pipeline output fails verification | `post-pipeline verification failed` | gated by `--verify-failure-as-finding` |
| LLVM fatal error or signal during execution | routed to `abort` | yes, always |

Rationale: mutation is expected to produce garbage — inputs that do not
parse or fail verification are the harness's job to filter, not findings.
A pass signalling failure is a polite exit. Only two conditions are
findings: the target crashing outright, and valid input being transformed
into verification-invalid output.

## --verify-failure-as-finding (default: true)

- `true` (default): a post-pipeline verification failure aborts the target
  and is recorded by libFuzzer as a crash artifact. Use when hunting
  transformations that break verification-valid IR (for example, constant
  folding that invalidates a previously valid module). Such findings
  require human triage: the oracle cannot tell whether the pass itself is
  at fault or the mutation led the pipeline to produce
  verification-invalid output.
- `false`: the diagnostic is printed to stderr and execution continues
  normally — the worker survives and the campaign keeps running. Use for
  crash-only hunts, or when verification failures would otherwise stop a
  campaign early (for example, all workers dying during seed corpus
  execution).

## Crash artifacts

Artifacts are written as `crash-<SHA1>` where SHA1 is the hash of the
input content — not the fuzzer RNG seed. Identical crashing inputs map to
identical filenames, so multiple workers crashing on the same input
produce a single distinct artifact name. The RNG seed used by a worker is
recorded separately as `INFO: Seed: <N>` in its log.

## Pipelines

The closed pipeline vocabulary lives in `MlirOptFuzzerPipelines.def`:
one row per slug, pipeline text relative to the `builtin.module` anchor.
Adding a pipeline is one row — no other file changes.
