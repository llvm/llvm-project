! Test to check the -fmemory-profile flag.

! RUN: %flang -### %s 2>&1 | FileCheck %s --check-prefix=NO-MEMPROF,FC1
! RUN: %flang -### %s -fmemory-profile 2>&1 | FileCheck %s --check-prefixes=MEMPROF,MEMPROF-RT,FC1
! RUN: %flang -### %s --target=x86_64-unknown-linux-gnu -fmemory-profile 2>&1 | FileCheck %s --check-prefixes=MEMPROF,MEMPROF-RT,FC1
! RUN: %flang -### %s -fmemory-profile=/foo/bar 2>&1 | FileCheck %s --check-prefixes=MEMPROF-DIR,MEMPROF-RT,FC1
! RUN: %flang -### %s -fmemory-profile -fno-memory-profile 2>&1 | FileCheck %s --check-prefixes=NO-MEMPROF,FC1
! RUN: %flang -### %s -fno-memory-profile 2>&1 | FileCheck %s --check-prefixes=NO-MEMPROF,FC1
! RUN: %flang -### %s -fmemory-profile-use=foo 2>&1 | FileCheck %s --check-prefixes=MEMORY-USE,FC1

! FC1: "-fc1"
! NO-MEMPROF-NOT: "-fmemory-profile"

! MEMPROF: "-fmemory-profile"
! MEMPROF-DIR: "-fmemory-profile=/foo/bar"

! MEMPROF-RT: "--whole-archive"
! MEMPROF-RT-SAME: libclang_rt.memprof.a
! MEMPROF-RT-SAME: "--no-whole-archive"
! MEMPROF-RT-SAME: "--dynamic-list={{.*}}libclang_rt.memprof.a.syms"
! MEMPROF-RT-NOT: libclang_rt.memprof_cxx

! NO-MEMPROF-NOT: "-fmemory-profile"
! NO-MEMPROF-NOT: libclang_rt.memprof

! MEMORY-USE: "-fmemory-profile-use=foo"
