! RUN: bbc -fcuda -gpu=managed -emit-fir %s -o - | fir-opt --cuf-add-constructor | FileCheck %s

! The only managed allocation in this file is a pointer component. It is
! allocated by the Fortran runtime with the allocator index kept in the
! descriptor, so the allocators have to be registered.

module types
  type :: holder
    real, pointer :: p(:)
  end type
end module

subroutine init(x, n)
  use types
  type(holder) :: x
  integer :: n
  allocate(x%p(n))
end subroutine

! CHECK-LABEL: llvm.func internal @__cudaFortranConstructor() {
! CHECK: llvm.call @_FortranACUFRegisterAllocator()
