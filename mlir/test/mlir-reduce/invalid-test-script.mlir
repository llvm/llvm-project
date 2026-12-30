// RUN: not mlir-reduce %s -reduction-tree='traversal-mode=0' 2>&1 | FileCheck %s --check-prefix=NO-TEST --implicit-check-not='LLVM ERROR'
// RUN: not mlir-reduce %s -reduction-tree='traversal-mode=0 test=%S/does-not-exist.sh' 2>&1 | FileCheck %s --check-prefix=BAD-TEST --implicit-check-not='LLVM ERROR'
// RUN: not mlir-reduce %s -opt-reduction-pass='opt-pass=symbol-dce' 2>&1 | FileCheck %s --check-prefix=NO-TEST --implicit-check-not='LLVM ERROR'
// RUN: not mlir-reduce %s -opt-reduction-pass='opt-pass=symbol-dce test=%S/does-not-exist.sh' 2>&1 | FileCheck %s --check-prefix=BAD-TEST --implicit-check-not='LLVM ERROR'

// A missing or wrong 'test' option is a user error. It must give a normal
// diagnostic, not a fatal LLVM ERROR from posix_spawn.

// NO-TEST: error: no interestingness test script given, set it with the 'test' pass option
// BAD-TEST: error: interestingness test script '{{.*}}does-not-exist.sh' does not exist or is not executable

func.func @f() {
    return
  }
