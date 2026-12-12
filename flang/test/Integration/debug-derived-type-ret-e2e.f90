! RUN: %flang_fc1 -emit-llvm -debug-info-kind=standalone %s -o - | FileCheck %s

module mod
    type cart
        integer :: x1
    end type
contains
    type(cart) function build(x)
        integer :: x
        build%x1 = x
    end function

    function arr3(n)
        integer :: n
        integer :: arr3(3)
        arr3 = n
    end function
end module

program test
    use mod
    implicit none
    type(cart) :: b
    b = build(4)
    print *, b
    print *, arr3(5)
end program

! CHECK-DAG: ![[CART:[0-9]+]] = {{.*}}!DICompositeType(tag: DW_TAG_structure_type, name: "cart"{{.*}})
! CHECK-DAG: ![[INT:[0-9]+]] = !DIBasicType(name: "integer(kind=4)"{{.*}})
! CHECK-DAG: ![[TYPES:[0-9]+]] = !{![[CART]], ![[INT]]}
! CHECK-DAG: ![[SUBR_TYPE:[0-9]+]] = !DISubroutineType({{.*}}types: ![[TYPES]])
! CHECK-DAG: distinct !DISubprogram(name: "build"{{.*}}type: ![[SUBR_TYPE]]{{.*}})

! An array result is returned the same way.
! CHECK-DAG: ![[ARR:[0-9]+]] = !DICompositeType(tag: DW_TAG_array_type, baseType: ![[INT]]{{.*}}elements: ![[ELEMS:[0-9]+]])
! CHECK-DAG: ![[ELEMS]] = !{![[RANGE:[0-9]+]]}
! CHECK-DAG: ![[RANGE]] = !DISubrange(count: 3)
! CHECK-DAG: ![[ARR3_TYPES:[0-9]+]] = !{![[ARR]], ![[INT]]}
! CHECK-DAG: ![[ARR3_SUBR:[0-9]+]] = !DISubroutineType({{.*}}types: ![[ARR3_TYPES]])
! CHECK-DAG: distinct !DISubprogram(name: "arr3"{{.*}}type: ![[ARR3_SUBR]]{{.*}})
