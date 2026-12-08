# Detecting libc++ performance regressions using LNT

This page describes how to go through the historical benchmark data of libc++ in LNT, find the points
where performance clearly got worse, and record them as regressions in LNT. It is written as a
step-by-step procedure that can be followed by a person or handed to an AI agent.

The result is a set of LNT regressions, each of which names a single libc++ commit, explains why that
commit is responsible, and lists the benchmarks (on each machine) that got slower because of it. Finding
out *why* a commit made things slower is a separate step, described in [root-cause.md](root-cause.md).

## Before you start

- **Learn LNT from its own documentation.** Read `https://lnt.llvm.org/llms.txt`. It describes LNT's
  concepts and its API, and commonly useful workflows. This page doesn't repeat any of that.
- **Know where the libc++ data lives.** The results of libc++ are in the `microbenchmarks` suite of the
  `libcxx` project. The machines we benchmark on, and how they are configured, are listed in
  [`../machines.json`](../machines.json): use the `lnt-machine` of each entry that has a `coverage` key,
  which are the machines we gather historical data on. Other machines on the instance are either retired
  or hold throwaway experiments (e.g. the `-ab` machines used for PR benchmarking).
- **Have a checkout of the monorepo with full history.** The ordinal of a commit of the `main` branch in
  LNT is its `git rev-list --count`, and narrowing a change down to a commit requires the history. A
  blobless clone is enough.
- **Pick a work directory outside the checkout** for everything this procedure produces (downloaded data,
  intermediate results), referred to as `<work>` below.
- **Install the Python dependencies of the tools in a virtual environment** inside it, rather than
  globally:

  ```bash
  python3 -m venv <work>/venv
  <work>/venv/bin/pip install -r libcxx/utils/ci/lnt/requirements.txt
  ```

  Then either activate it (`source <work>/venv/bin/activate`) in the shell you run the tools from, or run
  the tools with its interpreter (e.g. `<work>/venv/bin/python libcxx/utils/ci/lnt/detect-changepoints`),
  which also works when every command runs in a fresh shell.
- **Reading LNT needs no credentials.** Recording regressions needs an API key with the `triage` scope.

## What we are looking for

The goal is to only record changes that are *obvious*, so that every recorded regression is worth
someone's time. In practice, we record a change when all of the following hold:

1. **It is a slowdown** in the metric we care about (normally `execution_time`), of at least 10%.
2. **It is narrowed down to a single libc++ commit:** on that machine, there is no other commit touching
   `libcxx/include` or `libcxx/src` between the last measured commit before the change and the first one
   after it. Changes that still span several commits are not recorded; the benchmarking cron job keeps
   benchmarking commits inside such ranges, so they get narrowed down over time.
3. **The commit plausibly explains it:** the benchmarks that got slower exercise code that the commit
   changed. A step in `std::fill(vector<bool>)` at a commit that rewrote the `vector<bool>` fill
   algorithm is obvious; a step in a dozen unrelated algorithms at a commit that only touched
   `std::string` is not.

When in doubt, leave it out.

## Step 1: Download the data

For each machine, download its whole history for the metric on the `main` branch:

```bash
curl -sS --fail --compressed -G https://lnt.llvm.org/api/projects/libcxx/suites/microbenchmarks/series \
     --data-urlencode machine=<machine> --data-urlencode metric=execution_time \
     --data-urlencode has_ordinal=true --data-urlencode branch=main > <work>/<machine>.jsonl
```

Each line is one sample: a test, a commit, its ordinal and the value of the metric (under `metrics`).
Most commits have several samples per test. Expect several GB of data per machine.

## Step 2: Find candidate changes

Run the changepoint detection on every test of the machine:

```bash
libcxx/utils/ci/lnt/detect-changepoints --input <work>/<machine>.jsonl --y metrics.execution_time \
                                        --series-by test --aggregate median --p-value 0.01 \
                                        --output <work>/<machine>.changes.jsonl
```

Each output line is one change in one test: the last commit before the change (`before_x`), the first
commit after it (`after_x`), the typical value on each side and the relative change. Expect thousands of
them: most are small or noise, and the next steps are about finding the few that matter.

## Step 3: Keep the slowdowns that are narrowed down to one commit

Keep the changes with `change >= 0.10`, and among those, the ones where the change is narrowed down to a
single libc++ commit:

```bash
git rev-list --first-parent <before_x>..<after_x> -- libcxx/include libcxx/src
```

The change is narrowed down when that command prints exactly one commit, `after_x`. This is what
`select-refinement-commits` calls "fully refined".

Also check that the change is a clean step rather than noise: the 3 measured commits after the change
should all be slower than the 3 before it (comparing the median of each commit's samples), and the
individual samples at `after_x` should all be slower than the samples at `before_x`.

This is done separately for each machine, since each machine has its own set of measured commits.

## Step 4: Group by commit and review

Group what's left by commit (`after_x`), across machines. For each commit, read what it changed
(`git show <commit> -- libcxx/include libcxx/src`) and compare it with the names of the benchmarks that
got slower. Keep the commits where the benchmarks clearly exercise the code that changed, and drop the
others.

Things that indicate noise rather than a real change caused by the commit:

- **The same benchmarks jump at many unrelated commits.** Some benchmarks flip between two levels from time to
  time on some machines. Look at a test's whole history, or count how many changepoints it has, before trusting
  a step in it.
- **A commit only changes code that the benchmarks can't be using**, yet many benchmarks step at it. For
  example, a commit that only changes the unstable ABI can still produce steps on machines that exercise
  the stable ABI through code layout effects. Such commits are useful as a reminder of how much noise to
  expect.
- **Many unrelated benchmarks move a little at once.** This is typical of code layout or inlining side
  effects. They can be real, but they are not obvious; record them only if you can explain them.

Reverts deserve a mention: reverting an optimization makes the affected benchmarks slower, and that is a
regression too, even if it only brings performance back to where it was before the optimization landed.
If the optimization was later re-landed, the regression is already fixed (see step 7).

## Step 5: Find every affected benchmark at the commit

The changepoint detection is used to find *which commits* to look at, and for that it only needs to
notice a change in a few benchmarks on one machine. It is much less reliable at finding *every* benchmark
that changed at a given commit: it judges each benchmark's history separately, and it easily misses
changes that only last a few commits, such as an optimization that gets reverted shortly after landing.
It can even miss such changes entirely, so this procedure may not find every regression of that kind.

So once a commit has been identified, don't take the list of affected benchmarks from step 2. Instead,
check every related benchmark directly at that commit, on every machine. A benchmark on a machine
counts as affected by commit C when all of the following hold, where "the value at a commit" means the
median of that commit's samples:

1. **C is the only suspect:** the narrowing check of step 3 passes between the last measured commit
   before C and C itself.
2. **It clearly went up at C:** the 3 measured commits from C onwards are all slower than the 3 measured
   commits before C, and the samples at C are all slower than the samples at the commit before C.
3. **It went up by enough:** the median of the 3 commits from C onwards is at least 10% above the value at
   the commit before C, *and* at least 10% above the median of the 3 commits before C. The second
   comparison protects against a fluke measurement at the commit before C (e.g. a single unusually fast
   sample).
4. **The jump happens at C, not next to it:** the jump from the commit before C to C itself is at least
   half of the total increase from rule 3, and at least 5%. Without this rule, a jump that happened one
   commit earlier or later can be credited to C, because it falls inside the 3-commit windows.

Two more things to do while selecting benchmarks:

- **Only look at related benchmarks.** Write a pattern matching the benchmarks that exercise what the
  commit changed (e.g. `fill.*vector<bool>`, or `^std::num_put::`) and only check those. Checking every
  benchmark makes it likely to pick up a few that happen to step at the same commit by chance.
- **Estimate how often the check passes by chance.** Run the same check with C replaced by the measured
  commits just before and just after it. It typically passes for a handful of benchmarks at most at
  those neighbouring commits. If it passes for about as many benchmarks at the neighbours as at C, the
  change isn't obvious after all.

A machine where no benchmark is selected doesn't mean the commit didn't affect that machine. Often, that
machine simply has no measurement at C, or the change isn't narrowed down there yet. Don't describe the
regression as platform-specific for that reason.

## Step 6: Check what's already known

- **Already in LNT:** check whether the (machine, test, metric) triples are already tracked at that commit.
- **Already reported on GitHub:** look at the issues and PRs that reference the commit's pull request
  (e.g. `gh api repos/llvm/llvm-project/issues/<PR>/timeline`, keeping the `cross-referenced` events), and
  search libc++ issues for the names of the affected algorithms together with words like "slow" or
  "regression". An issue that tracks the regression goes in the regression's `bug` field. Issues that
  merely motivated the commit (e.g. "investigate the performance of X", opened before the commit) don't.

## Step 7: Record the regressions

Record one regression per commit, covering every machine where the commit caused a slowdown, with one
indicator per affected (machine, test, metric). See `llms.txt` for how to create a regression.

- **Title:** short and specific, e.g. "fill/fill_n on vector<bool> slowdown".
- **Commit:** the commit identified above.
- **Notes:** see below.
- **UUID:** choose it yourself, derived from the commit (e.g. a UUIDv5 of the commit hash), so that
  re-running the procedure can't record the same regression twice.
- **State:** start with `detected`. Use `fixed` if the slowdown has since gone away (e.g. a revert of an
  optimization that was later re-landed). `confirmed` is set after reproducing the regression (see
  [root-cause.md](root-cause.md)), and `not_to_be_fixed` and `false_positive` are left to a maintainer.

The notes are read by someone deciding whether the regression deserves their time, so keep them short and
let them judge the claim at a glance. Don't repeat what LNT already shows (the commit, the state, the list
of affected benchmarks) or how the regression was found. Use these labels, in this order:

- **Why this commit:** one or two sentences connecting the commit to the benchmarks: what it changed, and
  that the benchmarks use that code. This is not a full root cause analysis.
- **Impact:** one line giving the size of the change across all indicators, its shape if there is a
  clear one (e.g. a fixed cost per call, or only large inputs), and one example with its values before and
  after. Don't list machines or benchmarks: the indicators already do.
- **Status:** only for a regression recorded as `fixed`: "fixed by `<commit>`", naming the commit that
  fixed it.
