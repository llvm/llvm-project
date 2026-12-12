! UNSUPPORTED: offload-cuda
! UNSUPPORTED: system-windows

! Addresses bug: [flang-rt]  Fortran I/O from a C++ static destructor spins forever with the static runtime
! https://github.com/llvm/llvm-project/issues/243074

! Run using both static and shared flang runtime library.
!
! RUN: %clang -c %S/243074-cpp.cpp -o %t-cpp.o
! RUN: %flang -c %S/243074-f90.f90 -o %t-fortran.o
! RUN: %flang %t-cpp.o %t-fortran.o -lstdc++ -o %t -static-libflangrt
! RUN: env LD_LIBRARY_PATH="$LD_LIBRARY_PATH:%libdir" %t | FileCheck %s
! RUN: %flang %t-cpp.o %t-fortran.o -lstdc++ -o %t
! RUN: env LD_LIBRARY_PATH="$LD_LIBRARY_PATH:%libdir" %t | FileCheck %s
!
! CHECK: PASS
!
! Original bug is that the Fortran runtime has shutdown the I/O stack
! at the completion of MAIN()
! The C++ destructor, "Reporter()" [in source file 243074-cpp.cpp]
! then calls Fortran subroutine "report_at_exit()", which subsequently
! tries to write to standard output, thus requiring some parts of the
! runtime to restart.
!

subroutine report_at_exit() bind(c)
  print *, 'Subroutine report_at_exit called from C++ static destructor'
  print *, 'PASS'
end subroutine

program main
  print *, 'main done'
end program
