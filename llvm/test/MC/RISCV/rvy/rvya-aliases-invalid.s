## Check zero-offset memory operand diagnostics in RVY capability mode and
## Zyhybrid integral pointer mode.
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+a --verify=expected,cap %s
# RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y,+a --verify=expected,cap %s
# RUN: llvm-mc --triple=riscv32 --mattr=+a,+experimental-zyhybrid --verify=expected,int %s
# RUN: llvm-mc --triple=riscv64 --mattr=+a,+experimental-zyhybrid --verify=expected,int %s

lr.w a1, foo    # expected-error:10 {{expected '(' or optional integer offset}}
lr.w a1, 1(a0)  # expected-error:10 {{optional integer offset must be 0}}
lr.w a1, (foo)  # expected-error:11 {{expected register}}
lr.w a1, 0(foo) # expected-error:12 {{expected register}}
lr.w a1, (f0)
# cap-error@-1:11 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:11 {{register must be a GPR}}
lr.w a1, 0(f0)
# cap-error@-1:12 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:12 {{register must be a GPR}}
lr.w a1, (null)
# cap-error@-1:11 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:11 {{register must be a GPR}}
lr.w a1, 0(a0   # expected-error:17 {{expected ')'}}
lr.w a1, (a0    # expected-error:17 {{expected ')'}}

sc.w a2, a1, foo    # expected-error:14 {{expected '(' or optional integer offset}}
sc.w a2, a1, 1(a0)  # expected-error:14 {{optional integer offset must be 0}}
sc.w a2, a1, (foo)  # expected-error:15 {{expected register}}
sc.w a2, a1, 0(foo) # expected-error:16 {{expected register}}
sc.w a2, a1, (f0)
# cap-error@-1:15 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:15 {{register must be a GPR}}
sc.w a2, a1, 0(f0)
# cap-error@-1:16 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:16 {{register must be a GPR}}
sc.w a2, a1, 0(a0   # expected-error:21 {{expected ')'}}
sc.w a2, a1, (a0    # expected-error:21 {{expected ')'}}

amoswap.w a2, a1, foo    # expected-error:19 {{expected '(' or optional integer offset}}
amoswap.w a2, a1, 1(a0)  # expected-error:19 {{optional integer offset must be 0}}
amoswap.w a2, a1, (foo)  # expected-error:20 {{expected register}}
amoswap.w a2, a1, 0(foo) # expected-error:21 {{expected register}}
amoswap.w a2, a1, (f0)
# cap-error@-1:20 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:20 {{register must be a GPR}}
amoswap.w a2, a1, 0(f0)
# cap-error@-1:21 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:21 {{register must be a GPR}}
amoswap.w a2, a1, 0(a0   # expected-error:26 {{expected ')'}}
amoswap.w a2, a1, (a0    # expected-error:26 {{expected ')'}}
