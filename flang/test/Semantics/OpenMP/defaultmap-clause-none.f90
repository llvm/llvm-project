! RUN: %python %S/../test_errors.py %s %flang -fopenmp -fopenmp-version=51

subroutine defaultmap_all_none_no_errors
    implicit none
    real :: array(10)
    integer,  pointer :: ptr(:)
    real, allocatable :: alloca
    integer :: index

    !$omp target defaultmap(none) map(to: index, alloca) map(tofrom: array, ptr)
        do index = 1, 10
            ptr(index) = array(index) + alloca
        end do
    !$omp end target
end subroutine defaultmap_all_none_no_errors

subroutine defaultmap_all_none
    implicit none
    real :: array(10)
    integer,  pointer :: ptr(:)
    real, allocatable :: alloca
    integer :: index
    !$omp target defaultmap(none)
!ERROR: The DEFAULTMAP(NONE) clause requires that 'index' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
        do index = 1, 10
!ERROR: The DEFAULTMAP(NONE) clause requires that 'ptr' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
!ERROR: The DEFAULTMAP(NONE) clause requires that 'index' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
!ERROR: The DEFAULTMAP(NONE) clause requires that 'array' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
!ERROR: The DEFAULTMAP(NONE) clause requires that 'index' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
!ERROR: The DEFAULTMAP(NONE) clause requires that 'alloca' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
            ptr(index) = array(index) + alloca
        end do
    !$omp end target
end subroutine defaultmap_all_none

subroutine defaultmap_scalar_none
    implicit none
    real :: array(10)
    integer,  pointer :: ptr(:)
    real, allocatable :: alloca
    integer :: index

    !$omp target defaultmap(none: scalar)
!ERROR: The DEFAULTMAP(NONE) clause requires that 'index' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
        do index = 1, 10
!ERROR: The DEFAULTMAP(NONE) clause requires that 'index' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
!ERROR: The DEFAULTMAP(NONE) clause requires that 'index' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
            ptr(index) = array(index) + alloca
        end do
    !$omp end target
end subroutine defaultmap_scalar_none

subroutine defaultmap_pointer_none
    implicit none
    real :: array(10)
    integer,  pointer :: ptr(:)
    real, allocatable :: alloca
    integer :: index

    !$omp target defaultmap(none: pointer)
        do index = 1, 10
!ERROR: The DEFAULTMAP(NONE) clause requires that 'ptr' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
            ptr(index) = array(index) + alloca
        end do
    !$omp end target
end subroutine defaultmap_pointer_none

subroutine defaultmap_allocatable_none
    implicit none
    real :: array(10)
    integer,  pointer :: ptr(:)
    real, allocatable :: alloca
    integer :: index

    !$omp target defaultmap(none: allocatable)
        do index = 1, 10
!ERROR: The DEFAULTMAP(NONE) clause requires that 'alloca' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
            ptr(index) = array(index) + alloca
        end do
    !$omp end target
end subroutine defaultmap_allocatable_none

subroutine defaultmap_aggregate_none
    implicit none
    real :: array(10)
    integer,  pointer :: ptr(:)
    real, allocatable :: alloca
    integer :: index

    !$omp target defaultmap(none: aggregate)
        do index = 1, 10
!ERROR: The DEFAULTMAP(NONE) clause requires that 'array' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
            ptr(index) = array(index) + alloca
        end do
    !$omp end target
end subroutine defaultmap_aggregate_none

! Verify we do not catch null in defaultmap(none)
subroutine defaultmap_builtin_none
    implicit none
    integer,  pointer :: ptr(:)

    !$omp target defaultmap(none) map(ptr)
!CHECK-NOT: The DEFAULTMAP(NONE) clause requires that 'null' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
            ptr => null()
    !$omp end target
end subroutine defaultmap_builtin_none

module pro
 implicit none
contains

 function test_procedure() result(ret)
    integer :: ret
    ret = 1
 end function test_procedure

! Verify we do not catch a function symbol in defaultmap(none)
! but do catch procedure pointers
subroutine defaultmap_func_and_procedure_pointer()
    implicit none
    procedure(test_procedure), pointer :: f1
    integer :: i

    f1 => test_procedure

    !$omp target defaultmap(none) map(i)
!ERROR: The DEFAULTMAP(NONE) clause requires that 'f1' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
        i = f1()
        i = test_procedure()
    !$omp end target
end subroutine defaultmap_func_and_procedure_pointer

! Verify we do not crash on a derived-type name in a structure constructor,
! which has no declared type of its own, in defaultmap(none)
subroutine defaultmap_structure_constructor_none
    implicit none
    type t
    end type
    type(t) :: x

    !$omp target defaultmap(none: aggregate)
!ERROR: The DEFAULTMAP(NONE) clause requires that 'x' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
        x = t()
    !$omp end target
end subroutine defaultmap_structure_constructor_none
end module

module threadprivate_defaultmap
    implicit none
    integer :: tp
    !$omp threadprivate(tp)
end module threadprivate_defaultmap

! Preserve the existing DEFAULTMAP(NONE) diagnostics when skipping
! threadprivate symbol rebinding and implicit data-sharing attribute resolution.
subroutine defaultmap_threadprivate_scalar_none
    use threadprivate_defaultmap, only: tp
    implicit none

    !$omp target defaultmap(none: scalar)
!ERROR: The DEFAULTMAP(NONE) clause requires that 'tp' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
        tp = 1
    !$omp end target
end subroutine defaultmap_threadprivate_scalar_none

subroutine defaultmap_renamed_threadprivate_scalar_none
    use threadprivate_defaultmap, only: local_tp => tp
    implicit none

    !$omp target defaultmap(none: scalar)
!ERROR: The DEFAULTMAP(NONE) clause requires that 'local_tp' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
        local_tp = 1
    !$omp end target
end subroutine defaultmap_renamed_threadprivate_scalar_none

! The DEFAULTMAP(NONE) category of a name must be checked for the entity
! that the name resolves to, not for whichever entity happens to be bound
! to that name in the construct's scope. A BLOCK may re-associate a name to
! a different entity, e.g. a use-associated module variable.
module defaultmap_block_association
    implicit none
    integer :: i = 1
    integer, allocatable :: j
end module defaultmap_block_association

! The host entity 'i' is allocatable, but inside the BLOCK the name 'i'
! refers to a module scalar. The module scalar is not allocatable, so
! DEFAULTMAP(NONE: ALLOCATABLE) must not diagnose it.
subroutine defaultmap_block_module_scalar
    implicit none
    integer, allocatable :: i

    !$omp target defaultmap(none: allocatable)
    block
        use defaultmap_block_association, only: i
        i = 2
    end block
    !$omp end target
end subroutine defaultmap_block_module_scalar

! The host entity 'j' is a scalar, but inside the BLOCK the name 'j' refers
! to a module allocatable. The referenced allocatable entity must be
! diagnosed even though the construct's scope binds 'j' to the host scalar.
subroutine defaultmap_block_module_allocatable
    implicit none
    integer :: j

    !$omp target defaultmap(none: allocatable)
    block
!ERROR: The DEFAULTMAP(NONE) clause requires that 'j' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
        use defaultmap_block_association, only: j
!ERROR: The DEFAULTMAP(NONE) clause requires that 'j' must be listed in a data-sharing attribute, data-mapping attribute, or is_device_ptr clause
        j = 2
    end block
    !$omp end target
end subroutine defaultmap_block_module_allocatable

! A BLOCK declared inside the construct may shadow an outer variable with
! the same name. The inner declaration is local to the construct: it is not
! subject to DEFAULTMAP(NONE) at all, so neither the declaration nor the
! assignment inside the BLOCK may be diagnosed.
subroutine defaultmap_block_local_shadows_host
    implicit none
    integer :: i

    !$omp target defaultmap(none: scalar)
    block
        integer :: i
        i = 1
    end block
    !$omp end target
end subroutine defaultmap_block_local_shadows_host

! A variable declared in a BLOCK inside the construct is local to the
! construct even when no outer variable of that name exists. It is not
! implicitly mapped and is therefore not subject to DEFAULTMAP(NONE).
subroutine defaultmap_block_local
    implicit none

    !$omp target defaultmap(none: scalar)
    block
        integer :: k
        k = 1
    end block
    !$omp end target
end subroutine defaultmap_block_local

! An explicit data-sharing clause must satisfy DEFAULTMAP(NONE) for a variable
! referenced in the construct body. The clause records the DSA on the
! host-associated symbol in the construct's scope, while the body reference may
! still be bound to the original host symbol. Both must be considered;
! otherwise the reference would be diagnosed as missing a DSA despite the
! explicit clause.
subroutine defaultmap_explicit_dsa_clause
    implicit none
    integer :: x, y

    !$omp target defaultmap(none: scalar) private(x) firstprivate(y)
        x = 1
        y = 1
    !$omp end target
end subroutine defaultmap_explicit_dsa_clause
