# Reproducing and root-causing a libc++ performance regression

This page describes how to take a performance regression recorded in LNT, reproduce it on your own
machine, and find out why it happened. It is written as a step-by-step procedure that can be followed by
a person or handed to an AI agent. Finding regressions in the first place is described in
[detect.md](detect.md).

## Before you start

- **Learn LNT from its own documentation.** Read `https://lnt.llvm.org/llms.txt` for LNT's concepts and
  REST API; you'll need it to read the regression and the benchmark history. The results of libc++ are in
  the `microbenchmarks` suite of the `libcxx` project.
- **Pick a work directory outside the checkout** for everything this procedure produces (virtual
  environment, builds, benchmark results, probes), referred to as `<work>` below. Build each commit in its
  own install directory inside it, and work in a separate `git worktree`.
- **Install the tools' dependencies in a virtual environment** inside it, rather than globally:

  ```bash
  python3 -m venv <work>/venv
  <work>/venv/bin/pip install -r libcxx/utils/requirements.txt
  ```

  Then either activate it (`source <work>/venv/bin/activate`) in the shell you run the tools from, or run
  the tools with its interpreter (e.g. `<work>/venv/bin/python libcxx/utils/compare-benchmarks`), which
  also works when every command runs in a fresh shell. The tools used below all live in `libcxx/utils`:
  - `build-at-commit` builds and installs libc++ as of a given commit;
  - `test-at-commit` runs the test suite (here, the benchmarks) as of a given commit against an installed
    libc++;
  - `consolidate-benchmarks` gathers the results of a benchmark run;
  - `compare-benchmarks` compares two sets of results, with statistics.
- **Use a machine as close as possible to the one that saw the regression:** the same OS, architecture and
  compiler. Different hardware is fine (absolute timings will differ, so compare relative changes), but a
  different compiler or OS may not reproduce the issue at all. This may not always be practical; try to
  isolate what you can.

## Step 1: Gather the inputs

From the regression in LNT, note:

- the suspected commit, and the last measured commit before it on the machine you're reproducing (the
  *baseline*);
- the affected benchmarks, and how much they changed on each machine (use the benchmark history in LNT to
  get the values right before and after the commit);
- whether the change is a fixed amount per call (the same absolute increase at every input size) or
  grows with the input size. This is a strong hint: a fixed amount points to call overhead, a change of
  dispatch or lost inlining, while growth points to the inner loop.

From [`../machines.json`](../machines.json), note the configuration of the machine that saw the
regression: the compiler, the CMake cache, the test configuration, etc... As you work, make sure the
benchmarks are always run from the same commit on both sides of the comparison.

## Step 2: Build libc++ at both commits

Build and install libc++ at the baseline and at the suspected commit, with the machine's CMake cache,
compiler and any other required settings like optimization level:

```bash
for side in baseline candidate; do
  case ${side} in baseline) commit=<baseline>;; candidate) commit=<suspect>;; esac
  libcxx/utils/build-at-commit --git-repo . --commit ${commit} --install-dir <work>/install/${side} \
      -- -C <cmake-cache> -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang <etc...>
done
```

## Step 3: Reproduce the regression with an A/B comparison

Run the affected benchmarks against both installations, using the right benchmark suite version. Only run
the benchmark files that contain the affected benchmarks, run them one at a time (`-j1`), and
**alternate between the two sides** for several rounds, so that changes in the machine's load affect both
sides equally. Also make sure to use the Lit parameters from `machines.json`:

```bash
SUITE=<benchmark-suite-version>
for i in $(seq 1 5); do
  for side in baseline candidate; do
    libcxx/utils/test-at-commit --git-repo . --test-suite-commit ${SUITE} --tmp-src-dir <work>/suite \
        --test-config installed-libc++.cfg.in --compiler clang++ -B <work>/build/${side} \
        -- -j1 --param libcxx_installation=<work>/install/${side} <lit parameters...> \
        <work>/suite/libcxx/test/benchmarks/algorithms/modifying/fill.bench.cpp <etc...>
    libcxx/utils/consolidate-benchmarks <work>/build/${side} >> <work>/${side}.lnt
  done
done
libcxx/utils/compare-benchmarks <work>/baseline.lnt <work>/candidate.lnt
```

If the benchmarks fail to build because of new compiler warnings, add `--param enable_werror=False`.

The regression is reproduced when the affected benchmarks change in the same direction and by a similar
relative amount as in LNT, with the samples of the two sides clearly separated. Also look at the other
benchmarks in the same files: a commit that slows some cases down often speeds others up, which matters
when deciding whether the slowdown is acceptable.

If a benchmark doesn't reproduce, check whether the code it exercises changed at all in the commit (see
step 4). If it didn't, the step seen in LNT was most likely noise, and the benchmark should be removed
from the regression's indicators.

## Step 4: Find the mechanism

Now find out what changed in the code that the benchmark runs. The installed headers of the two builds
make this easy: compile a small program exercising the affected operation against each of them, with the
same compiler and optimization level as the benchmarks, and compare. Useful techniques, roughly from
cheapest to most involved:

- **Check which code path is selected.** Libc++ often picks an implementation through overloads, traits or
  specializations. A `static_assert` on the relevant trait, or the mangled names of the functions called
  in an unoptimized (`-O0`) build, show which one is selected on each side.
- **Compare the generated code.**

  ```bash
  clang++ -std=c++26 -O3 -nostdinc++ -isystem <work>/install/<side>/include/c++/v1 -S -o probe.<side>.s probe.cpp
  ```

  and diff the two outputs (dropping assembler directives such as `.cfi_*` and `.loh` makes the diff much
  smaller). Look for calls that appeared or disappeared, and for extra work in the hot path.
- **Look at the inlining decisions.** Adding `-Rpass=inline -Rpass-missed=inline` prints why each call was
  or wasn't inlined, including the estimated cost and the threshold it was compared with. If a function
  stopped being inlined, compare its attributes in the LLVM IR before optimization
  (`-Xclang -disable-llvm-passes -S -emit-llvm`). For example, Clang only gives the `inlinehint` attribute,
  which raises the inlining threshold, to functions explicitly declared `inline`.
- **Write a focused micro-benchmark** that isolates the suspected cost (for example, the same loop
  inlined versus behind a function call), to check that it accounts for the whole slowdown.

## Step 5: Confirm the explanation

The strongest confirmation is to undo the cause and see the slowdown disappear. Copy the candidate's
installation to `<work>/install/fixed`, apply the suspected fix to its installed headers, and add
`fixed` as a third side to the A/B comparison of step 3. If the fixed side matches the baseline,
the explanation is complete.

## Step 6: Draw conclusions

Decide which kind of regression this is:

- **An avoidable inefficiency**, e.g. a lost inlining or fast path: this is a bug that should be fixed.
- **An intended trade-off**, e.g. a new code path that has a higher fixed cost but is much faster for
  larger inputs: describe what got slower and what got faster, and over which range of inputs. Whether the
  trade-off is acceptable is for a maintainer to decide.
- **Not reproducible** on hardware close to the original, and with no change in the code that runs: likely
  noise.

Also check whether the problem is still present on `main`, both in the latest data in LNT and by
compiling your probe against the current headers.

## Step 7: Update the regression in LNT

- Remove the indicators that turned out to be noise.
- Set the state to `confirmed` if you reproduced the slowdown and it is still present, or to `fixed` if
  it has since gone away. Otherwise, leave it as `detected`. Don't set `not_to_be_fixed` or `false_positive`
  yourself: those are judgement calls for a maintainer. Recommend one in the verdict instead, and point it
  out when you report back.
- Link the bug report in the `bug` field, if there is one.
- Rewrite the notes, as described below.

The notes are read by someone who needs to act on the regression, so lead with the conclusion and keep
them short. Replace the notes left by the detection step rather than adding to them, and don't repeat what
LNT already shows (the commit, the state, the list of affected benchmarks). Use these labels, in this
order:

- **Verdict:** the kind of regression (see step 6), and the state you recommend if it isn't one you can
  set yourself.
- **Status:** "still affected as of `<commit>`", naming the commit of `main` you checked, or "fixed by
  `<commit>`".
- **Cause:** the mechanism, in a few sentences.
- **Possible fix:** a high level explanation of a potential fix, if there is one. If you suggest something,
  make sure you validated it.

Leave out side findings and the details of how you got there. If the investigation produced more than fits
in the notes, ask whether to file a GitHub issue for it.
