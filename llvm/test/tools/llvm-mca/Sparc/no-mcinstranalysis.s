# Sparc does not register an MCInstrAnalysis. Check that llvm-mca does not crash.
# RUN: llvm-mca -mtriple=sparc -mcpu=leon5 -iterations=1 %s -o /dev/null

add %o1, %o2, %o3
