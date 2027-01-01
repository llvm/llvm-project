---
myst:
  enable_extensions:
    - attrs_block
    - colon_fence
    - substitution
---

{#release-notes-release-releasenotestitle}
# Release Notes {{ env.config.release }} {{ (('(In-Progress) ' if env.app.tags.has('PreRelease') else '') ~ ' Release Notes') }}

In Polly {{ env.config.version }} the following important changes have been incorporated.

::::{only} PreRelease

:::{warning}
These release notes are for the next release of Polly and describe
the new features that have recently been committed to our development
branch.
:::
::::

- Polly's options are passed to `opt` with `-plugin-arg=Polly,<option>`,
  whether Polly is linked into `opt` or loaded as a plugin, e.g.
  `opt -load-pass-plugin=LLVMPolly.so -plugin-arg=Polly,-polly-process-unprofitable`.
  When Polly is linked into `opt`, the plain `-polly-*` options remain
  accepted for now.
- The matrix multiplication optimization allocates packed arrays larger than
  `-polly-pattern-matching-max-stack-array-size` (1 MiB by default) on the
  heap instead of the stack. `-1` keeps all of them on the stack.
- Polly can now separate the complete tiles of a tiled loop nest from the
  partial ones. The point loops of the complete tiles then have constant
  bounds, which lets the loop vectorizer vectorize them without a scalar
  epilogue. This is enabled with `-polly-isolate-complete-tiles`, and is off
  by default because it increases code size. The options
  `-polly-isolate-complete-tiles-2nd-level` and
  `-polly-isolate-complete-register-tiles` do the same for the second level
  of tiling and for register tiling.
- With `-polly-parallel` and an explicit `-polly-num-threads` greater than one,
  Polly can collapse a perfectly nested prefix of independent, constant-bound
  loops when the outermost parallel loop has too few iterations to occupy the
  requested threads. Set `-polly-parallel-force` to let Polly include the
  innermost loop in the collapse.
- Polly now distributes the innermost point loop of a tile over its statements
  if this makes the loop of every statement parallel, so that the loop
  vectorizer can vectorize each of them. This mainly affects time-iterated
  stencils such as jacobi-1d, jacobi-2d and heat-3d. It is enabled by default
  and can be disabled with `-polly-distribute-point-loops=false`.
