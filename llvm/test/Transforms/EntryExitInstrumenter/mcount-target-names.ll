; RUN: split-file %s %t
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/x86-linux.ll | FileCheck --check-prefix=X86-LINUX %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/x86-freebsd.ll | FileCheck --check-prefix=X86-FREEBSD %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/mips-linux.ll | FileCheck --check-prefix=MIPS-LINUX %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/x86-netbsd.ll | FileCheck --check-prefix=X86-NETBSD %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/x86-darwin.ll | FileCheck --check-prefix=X86-DARWIN %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/arm-musl.ll | FileCheck --check-prefix=ARM-MUSL %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/arm-gnu.ll | FileCheck --check-prefix=ARM-GNU %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/aarch64-linux.ll | FileCheck --check-prefix=AARCH64-LINUX %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/riscv64-linux.ll | FileCheck --check-prefix=RISCV64-LINUX %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/aix.ll | FileCheck --check-prefix=AIX %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/arm-musl-unprefixed.ll | FileCheck --check-prefix=ARM-MUSL-UNPREFIXED %s
; RUN: opt -passes='require<runtime-libcall-info>,ee-instrument<post-inline>' -S %t/aarch64-linux-unprefixed.ll | FileCheck --check-prefix=AARCH64-LINUX-UNPREFIXED %s

; Each target's mcount function, as named by clang for -pg.

; X86-LINUX: call void @mcount()
; X86-LINUX: declare void @mcount()

; X86-FREEBSD: call void @.mcount()
; X86-FREEBSD: declare void @.mcount()

; MIPS-LINUX: call void @_mcount()
; MIPS-LINUX: declare void @_mcount()

; X86-NETBSD: call void @__mcount()
; X86-NETBSD: declare void @__mcount()

; X86-DARWIN: call void @"\01mcount"()
; X86-DARWIN: declare void @"\01mcount"()

; ARM-MUSL: call void @"\01mcount"()
; ARM-MUSL: declare void @"\01mcount"()

; ARM-GNU: call void @llvm.arm.gnu.eabi.mcount()
; ARM-GNU: declare void @llvm.arm.gnu.eabi.mcount()

; AARCH64-LINUX: [[RETADDR:%.*]] = call ptr @llvm.returnaddress.p0(i32 0)
; AARCH64-LINUX-NEXT: call void @"\01_mcount"(ptr [[RETADDR]])
; AARCH64-LINUX: declare void @"\01_mcount"(ptr)

; RISCV64-LINUX: [[RETADDR:%.*]] = call ptr @llvm.returnaddress.p0(i32 0)
; RISCV64-LINUX-NEXT: call void @_mcount(ptr [[RETADDR]])
; RISCV64-LINUX: declare void @_mcount(ptr)

; AIX: [[COUNTER:@[0-9]+]] = internal global i32 0
; AIX: call void @__mcount(ptr [[COUNTER]])
; AIX: declare void @__mcount(ptr)

; The same functions without the \01 prefix, which has no effect on these
; targets.

; ARM-MUSL-UNPREFIXED: call arm_aapcscc void @mcount()
; ARM-MUSL-UNPREFIXED: declare arm_aapcscc void @mcount()

; AARCH64-LINUX-UNPREFIXED: [[RETADDR:%.*]] = call ptr @llvm.returnaddress.p0(i32 0)
; AARCH64-LINUX-UNPREFIXED-NEXT: call void @_mcount(ptr [[RETADDR]])
; AARCH64-LINUX-UNPREFIXED: declare void @_mcount(ptr)

;--- x86-linux.ll
target triple = "x86_64-unknown-linux-gnu"

define void @f() "instrument-function-entry-inlined"="mcount" {
  ret void
}

;--- x86-freebsd.ll
target triple = "x86_64-unknown-freebsd"

define void @f() "instrument-function-entry-inlined"=".mcount" {
  ret void
}

;--- mips-linux.ll
target triple = "mips-unknown-linux-gnu"

define void @f() "instrument-function-entry-inlined"="_mcount" {
  ret void
}

;--- x86-netbsd.ll
target triple = "x86_64-unknown-netbsd"

define void @f() "instrument-function-entry-inlined"="__mcount" {
  ret void
}

;--- x86-darwin.ll
target triple = "x86_64-apple-macosx10.8.0"

define void @f() "instrument-function-entry-inlined"="\01mcount" {
  ret void
}

;--- arm-musl.ll
target triple = "armv7-unknown-linux-musleabi"

define void @f() "instrument-function-entry-inlined"="\01mcount" {
  ret void
}

;--- arm-gnu.ll
target triple = "armv7-unknown-linux-gnueabihf"

define void @f() "instrument-function-entry-inlined"="llvm.arm.gnu.eabi.mcount" {
  ret void
}

;--- aarch64-linux.ll
target triple = "aarch64-unknown-linux-gnu"

define void @f() "instrument-function-entry-inlined"="\01_mcount" {
  ret void
}

;--- riscv64-linux.ll
target triple = "riscv64-unknown-linux-gnu"

define void @f() "instrument-function-entry-inlined"="_mcount" {
  ret void
}

;--- aix.ll
target triple = "powerpc-ibm-aix7.2.0.0"

define void @f() "instrument-function-entry-inlined"="__mcount" {
  ret void
}

;--- arm-musl-unprefixed.ll
target triple = "armv7-unknown-linux-musleabi"

define void @f() "instrument-function-entry-inlined"="mcount" {
  ret void
}

;--- aarch64-linux-unprefixed.ll
target triple = "aarch64-unknown-linux-gnu"

define void @f() "instrument-function-entry-inlined"="_mcount" {
  ret void
}
