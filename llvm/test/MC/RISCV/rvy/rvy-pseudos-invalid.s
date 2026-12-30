## In RVY capability mode we should get the same diagnostics as in rvi-pseudos-invalid.s
# RUN: llvm-mc --verify=expected,rv32 -triple=riscv32 -mattr=+experimental-y < %S/../rvi-pseudos-invalid.s
# RUN: llvm-mc --verify=expected,rv64 -triple=riscv64 -mattr=+experimental-y < %S/../rvi-pseudos-invalid.s
# RUN: llvm-mc -triple=riscv32 -mattr=+experimental-y,+f --verify %s
# RUN: llvm-mc -triple=riscv64 -mattr=+experimental-y,+f --verify %s
# RUN: llvm-mc -triple=riscv32 -mattr=+experimental-zyhybrid,+f --verify %s
# RUN: llvm-mc -triple=riscv64 -mattr=+experimental-zyhybrid,+f --verify %s
# RUN: llvm-mc -triple=riscv32 -mattr=+experimental-y,+f,+xqcilo,+xqcili --defsym=XQCI=1 --verify=expected,xqci %s
# RUN: llvm-mc -triple=riscv32 --defsym=NO_Y=1 --verify=no-y %s
# RUN: llvm-mc -triple=riscv64 --defsym=NO_Y=1 --verify=no-y %s

.ifndef NO_Y
ly x0, a_symbol # expected-error:4 {{register must be a GPR excluding zero (x0)}}
sy a2, a_symbol, x0 # expected-error:18 {{register must be a GPR excluding zero (x0)}}
flw ft1, a_symbol, x0 # expected-error:20 {{register must be a GPR excluding zero (x0)}}
fsw ft2, a_symbol, x0 # expected-error:20 {{register must be a GPR excluding zero (x0)}}
.else
ly a0, a_symbol # no-y-error:1 {{instruction requires the following: 'Base Y' (CHERI) or 'Zyhybrid' (Hybrid Extension for RVI Compatibility)}}
sy a2, a_symbol, t0 # no-y-error:1 {{instruction requires the following: 'Base Y' (CHERI) or 'Zyhybrid' (Hybrid Extension for RVI Compatibility)}}
.endif

.ifdef XQCI
qc.e.lb a0, a_symbol # xqci-error:1 {{qc.e.* load/store pseudos are not supported in capability mode}}
qc.e.sb a0, a_symbol, t0 # xqci-error:1 {{qc.e.* load/store pseudos are not supported in capability mode}}
.endif
