# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+c --verify %s
# RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y,+c --verify %s
# RUN: llvm-mc --triple=riscv32 --mattr=+c,+experimental-zyhybrid --verify %s
# RUN: llvm-mc --triple=riscv64 --mattr=+c,+experimental-zyhybrid --verify %s

jalr a1, 0(a0), %tlsdesc_call(sym) # expected-error:12 {{the output operand must be t0/x5 when using %tlsdesc_call specifier}}
c.jr zero # expected-error:6 {{register must be a GPR excluding zero (x0)}}
c.jalr zero # expected-error:8 {{register must be a GPR excluding zero (x0)}}
