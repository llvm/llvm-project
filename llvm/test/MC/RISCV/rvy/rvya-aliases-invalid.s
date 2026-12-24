## Check zero-offset memory operand diagnostics in RVY capability mode and
## Zyhybrid integral pointer mode.
# RUN: llvm-mc --triple=riscv32 --mattr=+experimental-y,+a --verify=expected,cap %s
# RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y,+a --verify=expected,cap %s
# RUN: llvm-mc --triple=riscv32 --mattr=+a,+experimental-zyhybrid --verify=expected,int %s
# RUN: llvm-mc --triple=riscv64 --mattr=+a,+experimental-zyhybrid --verify=expected,int %s
# RUN: llvm-mc --triple=riscv32 --mattr=+a --defsym=NO_Y=1 --verify=no-y %s
# RUN: llvm-mc --triple=riscv64 --mattr=+a --defsym=NO_Y=1 --verify=no-y %s

.ifndef NO_Y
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

lr.y a1, a0 # expected-error:10 {{expected '(' or optional integer offset}}
lr.y a1, foo # expected-error:10 {{expected '(' or optional integer offset}}
lr.y a1, 1(a0) # expected-error:10 {{optional integer offset must be 0}}
lr.y a1, (foo) # expected-error:11 {{expected register}}
lr.y a1, 0(foo) # expected-error:12 {{expected register}}
lr.y a1, (f0)
# cap-error@-1:11 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:11 {{register must be a GPR}}
lr.y a1, 0(f0)
# cap-error@-1:12 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:12 {{register must be a GPR}}
lr.y f0, (a0) # expected-error:6 {{register must be a GPR}}
lr.y a1, 0(a0 # expected-error:15 {{expected ')'}}
lr.y a1, (a0 # expected-error:14 {{expected ')'}}
.endif
lr.y a1, (a0) # no-y-error:1 {{instruction requires the following: 'Base Y' (CHERI) or 'Zyhybrid' (Hybrid Extension for RVI Compatibility)}}

.ifndef NO_Y
sc.y a2, a1, a0 # expected-error:14 {{expected '(' or optional integer offset}}
sc.y a2, a1, foo # expected-error:14 {{expected '(' or optional integer offset}}
sc.y a2, a1, 1(a0) # expected-error:14 {{optional integer offset must be 0}}
sc.y a2, a1, (foo) # expected-error:15 {{expected register}}
sc.y a2, a1, 0(foo) # expected-error:16 {{expected register}}
sc.y a2, a1, (f0)
# cap-error@-1:15 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:15 {{register must be a GPR}}
sc.y a2, a1, 0(f0)
# cap-error@-1:16 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:16 {{register must be a GPR}}
sc.y f0, a1, (a0) # expected-error:6 {{register must be a GPR}}
sc.y a2, f0, (a0) # expected-error:10 {{register must be a GPR}}
sc.y a2, a1, 0(a0 # expected-error:19 {{expected ')'}}
sc.y a2, a1, (a0 # expected-error:18 {{expected ')'}}
.endif
sc.y a2, a1, (a0) # no-y-error:1 {{instruction requires the following: 'Base Y' (CHERI) or 'Zyhybrid' (Hybrid Extension for RVI Compatibility)}}

.ifndef NO_Y
amoswap.y a2, a1, a0 # expected-error:19 {{expected '(' or optional integer offset}}
amoswap.y a2, a1, foo # expected-error:19 {{expected '(' or optional integer offset}}
amoswap.y a2, a1, 1(a0) # expected-error:19 {{optional integer offset must be 0}}
amoswap.y a2, a1, (foo) # expected-error:20 {{expected register}}
amoswap.y a2, a1, 0(foo) # expected-error:21 {{expected register}}
amoswap.y a2, a1, (f0)
# cap-error@-1:20 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:20 {{register must be a GPR}}
amoswap.y a2, a1, 0(f0)
# cap-error@-1:21 {{register must be a GPR excluding zero (x0)}}
# int-error@-2:21 {{register must be a GPR}}
amoswap.y f0, a1, (a0) # expected-error:11 {{register must be a GPR}}
amoswap.y a2, f0, (a0) # expected-error:15 {{register must be a GPR}}
amoswap.y a2, a1, 0(a0 # expected-error:24 {{expected ')'}}
amoswap.y a2, a1, (a0 # expected-error:23 {{expected ')'}}
.endif
amoswap.y a2, a1, (a0) # no-y-error:1 {{instruction requires the following: 'Base Y' (CHERI) or 'Zyhybrid' (Hybrid Extension for RVI Compatibility)}}
