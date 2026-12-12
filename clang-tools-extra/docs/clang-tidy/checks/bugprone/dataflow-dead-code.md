# bugprone-dataflow-dead-code

Finds unreachable `if` and `else` branches using path-sensitive dataflow
analysis.

The check tracks boolean variables, logical expressions, and control-flow
paths to detect conditions that are guaranteed to evaluate to either `true`
or `false` at a given program point.

Example:

```c++
void example(bool x) {
  if (x) {
    x = false;
  }

  // `x` is guaranteed to be `false` here.
  if (x) {
    doSomething(); // warning: unreachable code
  }
}
```

## Limitations

The checker is experimental and has a couple of limitations:

- only boolean variables are supported, with a limited subset of boolean operations
- only `if` and `else` branches are supported. `while` or `for` loops are not analyzed
- because of some framework issues, context sensitive analysis is not enabled. This may result in missing diagnostics and/or false positives (see https://github.com/llvm/llvm-project/issues/248376)
