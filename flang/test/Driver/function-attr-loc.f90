! Verify that the default pipeline does not mark a dummy argument
! llvm.nocapture when its address is observed with the LOC extension, for the
! address forms LOC can take, and that it still marks dummies whose address is
! not observed.
!
! RUN: %flang_fc1 -emit-llvm -O1 \
! RUN:   -mmlir --mlir-disable-threading \
! RUN:   -mmlir --mlir-print-ir-after=function-attr %s -o /dev/null 2>&1 \
! RUN:   | FileCheck %s

module loc_forms
  type t
    integer :: i
    real :: r(4)
  end type
contains
  ! CHECK-LABEL: func.func @_QMloc_formsPloc_element(
  ! CHECK-SAME:    %{{.*}}: !fir.ref<!fir.array<10xi32>> {fir.bindc_name = "a", llvm.noalias},
  ! CHECK-SAME:    %{{.*}}: !fir.ref<i32> {fir.bindc_name = "i", llvm.noalias, llvm.nocapture})
  integer(8) function loc_element(a, i)
    integer :: a(10), i
    loc_element = loc(a(i))
  end function

  ! CHECK-LABEL: func.func @_QMloc_formsPloc_section(
  ! CHECK-SAME:    %{{.*}}: !fir.ref<!fir.array<10xi32>> {fir.bindc_name = "a", llvm.noalias}) -> i64
  integer(8) function loc_section(a)
    integer :: a(10)
    loc_section = loc(a(2:4))
  end function

  ! CHECK-LABEL: func.func @_QMloc_formsPloc_component(
  ! CHECK-SAME:    {fir.bindc_name = "obj", llvm.noalias}) -> i64
  integer(8) function loc_component(obj)
    type(t) :: obj
    loc_component = loc(obj%r)
  end function

  ! CHECK-LABEL: func.func @_QMloc_formsPloc_assumed_size(
  ! CHECK-SAME:    %{{.*}}: !fir.ref<!fir.array<?xi32>> {fir.bindc_name = "a", llvm.noalias}) -> i64
  integer(8) function loc_assumed_size(a)
    integer :: a(*)
    loc_assumed_size = loc(a)
  end function

  ! CHECK-LABEL: func.func @_QMloc_formsPloc_char_substring(
  ! CHECK-SAME:    %{{.*}}: !fir.ref<!fir.char<1,?>> {fir.bindc_name = "s", llvm.noalias}, %{{.*}}: i64) -> i64
  integer(8) function loc_char_substring(s)
    character(*) :: s
    loc_char_substring = loc(s(2:))
  end function

  ! CHECK-LABEL: func.func @_QMloc_formsPloc_optional(
  ! CHECK-SAME:    %{{.*}}: !fir.ref<!fir.array<10xi32>> {fir.bindc_name = "x", fir.optional, llvm.noalias}) -> i64
  integer(8) function loc_optional(x)
    integer, optional :: x(10)
    loc_optional = 0
    if (present(x)) loc_optional = loc(x)
  end function

  ! LOC of an absent optional dummy returns zero.
  ! CHECK-LABEL: func.func @_QMloc_formsPloc_optional_absent(
  ! CHECK-SAME:    %{{.*}}: !fir.ref<!fir.array<10xi32>> {fir.bindc_name = "x", fir.optional, llvm.noalias}) -> i64
  integer(8) function loc_optional_absent(x)
    integer, optional :: x(10)
    loc_optional_absent = loc(x)
  end function

  ! Reading values or bounds does not observe the address.
  ! CHECK-LABEL: func.func @_QMloc_formsPvalue_only(
  ! CHECK-SAME:    %{{.*}}: !fir.ref<!fir.array<10xi32>> {fir.bindc_name = "a", llvm.noalias, llvm.nocapture}) -> i32
  integer function value_only(a)
    integer :: a(10)
    value_only = a(3) + 1
  end function

  ! CHECK-LABEL: func.func @_QMloc_formsPbounds_only(
  ! CHECK-SAME:    %{{.*}}: !fir.box<!fir.array<?x?xi32>> {fir.bindc_name = "a", llvm.noalias, llvm.nocapture}) -> i32
  integer function bounds_only(a)
    integer :: a(:,:)
    bounds_only = size(a, 2) + lbound(a, 1)
  end function
end module
