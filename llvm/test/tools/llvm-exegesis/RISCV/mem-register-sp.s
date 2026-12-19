# DEFINE: %{assemble} = llvm-exegesis --benchmark-phase=assemble-measured-code --mcpu=generic
# DEFINE: %{throughput} = %{assemble} --mode=inverse_throughput --min-instructions=100 \
# DEFINE:     --repetition-mode=loop --loop-body-size=100 --dump-object-to-disk=%t.o
# DEFINE: %{dump} = llvm-objdump -M numeric -d %t.o
# DEFINE: %{check} = FileCheck %s --implicit-check-not='x2, x10'

# RUN: %{assemble} --mode=latency -mtriple=riscv32 -mattr=+c -opcode-name=C_LWSP 2>&1 | \
# RUN:     FileCheck %s --check-prefix=RV32

RV32: C_LWSP: No strategy found to make the execution serial

# Ordinary loads can still form a dependency chain through the scratch buffer.
# RUN: %{assemble} --mode=latency -mtriple=riscv64 -opcode-name=LD --dump-object-to-disk=%t.o
# RUN: %{dump} | FileCheck %s --check-prefix=SCRATCH --implicit-check-not='addi x2, x2,'

SCRATCH: ld x10, 0x0(x10)

# Throughput snippets use SP as the base without clobbering it.
# RUN: %{throughput} -mtriple=riscv32 -mattr=+c -opcode-name=C_LWSP
# RUN: %{dump} | %{check} --check-prefixes=FRAME,LW
# RUN: %{throughput} -mtriple=riscv64 -mattr=+c -opcode-name=C_LWSP
# RUN: %{dump} | %{check} --check-prefixes=FRAME,LW
# RUN: %{throughput} -mtriple=riscv64 -mattr=+c -opcode-name=C_LDSP
# RUN: %{dump} | %{check} --check-prefixes=FRAME,LD
# RUN: %{throughput} -mtriple=riscv32 -mattr=+c -opcode-name=C_SWSP
# RUN: %{dump} | %{check} --check-prefixes=FRAME,SW
# RUN: %{throughput} -mtriple=riscv64 -mattr=+c -opcode-name=C_SDSP
# RUN: %{dump} | %{check} --check-prefixes=FRAME,SD
# RUN: %{throughput} -mtriple=riscv32 -mattr=+c,+f -opcode-name=C_FLWSP
# RUN: %{dump} | %{check} --check-prefixes=FRAME,FLW
# RUN: %{throughput} -mtriple=riscv64 -mattr=+c,+d -opcode-name=C_FLDSP
# RUN: %{dump} | %{check} --check-prefixes=FRAME,FLD
# RUN: %{throughput} -mtriple=riscv32 -mattr=+c,+f -opcode-name=C_FSWSP
# RUN: %{dump} | %{check} --check-prefixes=FRAME,FSW
# RUN: %{throughput} -mtriple=riscv64 -mattr=+c,+d -opcode-name=C_FSDSP
# RUN: %{dump} | %{check} --check-prefixes=FRAME,FSD
# RUN: %{throughput} -mtriple=riscv32 -mattr=+c,+zfinx -opcode-name=C_LWSP_INX
# RUN: %{dump} | %{check} --check-prefixes=FRAME,LW
# RUN: %{throughput} -mtriple=riscv32 -mattr=+c,+zfinx -opcode-name=C_SWSP_INX
# RUN: %{dump} | %{check} --check-prefixes=FRAME,SW

# Reserve at least 512 bytes, plus any space needed for callee-saved registers.
FRAME: addi x2, x2, -[[SIZE:0x2[0-9a-f][0-9a-f]]]
LW-COUNT-100: lw x{{[13-9]|[12][0-9]|3[01]}}, 0x0(x2)
LD-COUNT-100: ld x{{[13-9]|[12][0-9]|3[01]}}, 0x0(x2)
SW-COUNT-100: sw x{{[0-9]+}}, 0x0(x2)
SD-COUNT-100: sd x{{[0-9]+}}, 0x0(x2)
FLW-COUNT-100: flw f{{[0-9]+}}, 0x0(x2)
FLD-COUNT-100: fld f{{[0-9]+}}, 0x0(x2)
FSW-COUNT-100: fsw f{{[0-9]+}}, 0x0(x2)
FSD-COUNT-100: fsd f{{[0-9]+}}, 0x0(x2)
FRAME: addi x2, x2, [[SIZE]]
