! Test that -fmemory-profile-use=<path> is rejected when combined with-fmemory-profile[=<dir>] or with
! -fprofile-generate.

! RUN: not %flang -### -fmemory-profile -fmemory-profile-use=foo %s 2>&1 | FileCheck %s --check-prefix=CONFLICT-WITH-MEMPROF-INSTR
! RUN: not %flang -### -fmemory-profile=/foo/bar -fmemory-profile-use=foo %s 2>&1 | FileCheck %s --check-prefix=CONFLICT-WITH-MEMPROF-INSTR-DIR
! RUN: not %flang -### -fmemory-profile -fno-memory-profile -fmemory-profile-use=foo %s 2>&1 | FileCheck %s --check-prefix=CONFLICT-WITH-NOMEMPROF-INSTR
! RUN: not %flang -### -fprofile-generate -fmemory-profile-use=foo %s 2>&1 | FileCheck %s --check-prefix=CONFLICT-WITH-PGO-INSTR

! CONFLICT-WITH-MEMPROF-INSTR: error: invalid argument '-fmemory-profile-use=foo' not allowed with '-fmemory-profile'
! CONFLICT-WITH-MEMPROF-INSTR-DIR: error: invalid argument '-fmemory-profile-use=foo' not allowed with '-fmemory-profile=/foo/bar'
! CONFLICT-WITH-NOMEMPROF-INSTR: error: invalid argument '-fmemory-profile-use=foo' not allowed with '-fno-memory-profile'
! CONFLICT-WITH-PGO-INSTR: error: invalid argument '-fmemory-profile-use=foo' not allowed with '-fprofile-generate'
