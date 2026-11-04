! RUN: %flang_fc1 -emit-fir -fcoarray %s -o - 2>&1 | FileCheck %s
! Using emit-fir here to get the output after the hlfir.designate conversion performed by MIFAccessOpConversion.

program p
  character(len=5) :: s[*]
  character(len=1) :: s1[*]
  integer :: n = 2 
  s = "hello"; s1 = "a"
  
  ! CHECK: %[[VAL_32:.*]] = mif.this_image : () -> i32
  ! CHECK: %[[VAL_33:.*]] = arith.cmpi eq, %[[VAL_32]], %{{.*}} : i32
  ! CHECK: fir.if %[[VAL_33]] {
  if (this_image() == 1) then
    s[n]  = "world"
    ! CHECK: %[[VAL_34:.*]] = fir.address_of(@_QQ{{.*}}) : !fir.ref<!fir.char<1,5>>
    ! CHECK: %[[VAL_35:.*]] = fir.declare %[[VAL_34]] typeparams %{{.*}} uniq_name("_QQ{{.*}}") fortran_attrs<parameter> : (!fir.ref<!fir.char<1,5>>, index) -> !fir.ref<!fir.char<1,5>>
    ! CHECK: %[[VAL_36:.*]] = fir.load %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_37:.*]] = fir.convert %[[VAL_36]] : (i32) -> i64
    ! CHECK: mif.put_coarray from %[[VAL_35]] to %{{.*}}[%[[VAL_37]]] : (!fir.ref<!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>>, i64, !fir.ref<!fir.char<1,5>>) -> ()

    s1[n] = "b"
    ! CHECK: %[[VAL_38:.*]] = fir.address_of(@_QQ{{.*}}) : !fir.ref<!fir.char<1>>
    ! CHECK: %[[VAL_39:.*]] = fir.declare %[[VAL_38]] typeparams %{{.*}} uniq_name("_QQ{{.*}}") fortran_attrs<parameter> : (!fir.ref<!fir.char<1>>, index) -> !fir.ref<!fir.char<1>>
    ! CHECK: %[[VAL_40:.*]] = fir.load %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_41:.*]] = fir.convert %[[VAL_40]] : (i32) -> i64
    ! CHECK: mif.put_coarray from %[[VAL_39]] to %{{.*}}[%[[VAL_41]]] : (!fir.ref<!fir.box<!fir.heap<!fir.char<1>>, corank:1>>, i64, !fir.ref<!fir.char<1>>) -> ()
  end if
  ! CHECK: }
end program
