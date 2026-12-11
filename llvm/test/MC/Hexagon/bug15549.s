# RUN: not llvm-mc -triple=hexagon-- -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck --implicit-check-not=error: %s

.Ltmp352:
 {
   r2 = ##__tracepoint_rpc_socket_state_change+4
   r17 = memw(r18+#428)
   if (cmp.eq(r17.new, #0)) jump:nt .LBB19_23
 }
# CHECK: :[[@LINE-2]]:4: error: Branch target out of range and packet is full
# CHECK: :[[@LINE-3]]:4: error: value 1024 out of range: -1024-1023 when resolving B9_PCREL fixup

.p2align 10,0x0
.LBB19_23:
