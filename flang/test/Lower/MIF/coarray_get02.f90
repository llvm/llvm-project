! RUN: %flang_fc1 -emit-fir -fcoarray %s -o - 2>&1 | FileCheck %s
! Using emit-fir here to get the output after the hlfir.designate conversion performed by MIFAccessOpConversion.

program p
  character(len=5) :: cs[*]
  character(len=5) :: s
  s = "hello"; cs = "hello"
  
  if (this_image() == 1) then
    cs  = "world"
  end if
  s = cs[1]
end program

! CHECK-LABEL: func.func @_QQmain()
! CHECK-SAME: attributes {fir.bindc_name = "P"} {
! CHECK:         %[[VAL_0:.*]] = arith.constant 5 : index
! CHECK:         %[[VAL_1:.*]] = arith.constant 1 : i64
! CHECK:         %[[VAL_2:.*]] = arith.constant 0 : index
! CHECK:         %[[VAL_3:.*]] = arith.constant 1 : i32
! CHECK:         %[[VAL_4:.*]] = fir.alloca !fir.char<1,5> <{bindc_name = ".tmp"}>
! CHECK:         %[[VAL_5:.*]] = fir.alloca !fir.array<0xi64>
! CHECK:         %[[VAL_6:.*]] = fir.alloca !fir.array<1xi64>
! CHECK:         %[[VAL_7:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:         %[[VAL_8:.*]] = fir.address_of(@_QFEcs) : !fir.ref<!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>>
! CHECK:         %[[VAL_9:.*]] = fir.coordinate_of %[[VAL_6]], %[[VAL_2]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
! CHECK:         fir.store %[[VAL_1]] to %[[VAL_9]] : !fir.ref<i64>
! CHECK:         %[[VAL_10:.*]] = fir.embox %[[VAL_6]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
! CHECK:         %[[VAL_11:.*]] = fir.embox %[[VAL_5]] : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
! CHECK:         mif.alloc_coarray %[[VAL_8]] lcobounds %[[VAL_10]] ucobounds %[[VAL_11]] uniq_name("_QFEcs") : (!fir.ref<!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>>, !fir.box<!fir.array<1xi64>>, !fir.box<!fir.array<0xi64>>) -> ()
! CHECK:         %[[VAL_12:.*]] = fir.declare %[[VAL_8]] typeparams %[[VAL_0]] uniq_name("_QFEcs") : (!fir.ref<!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>>, index) -> !fir.ref<!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>>
! CHECK:         %[[VAL_13:.*]] = fir.alloca !fir.char<1,5> <{bindc_name = "s", uniq_name = "_QFEs"}>
! CHECK:         %[[VAL_14:.*]] = fir.declare %[[VAL_13]] typeparams %[[VAL_0]] uniq_name("_QFEs") : (!fir.ref<!fir.char<1,5>>, index) -> !fir.ref<!fir.char<1,5>>
! CHECK:         %[[VAL_15:.*]] = fir.address_of(@_QQclX68656C6C6F) : !fir.ref<!fir.char<1,5>>
! CHECK:         %[[VAL_16:.*]] = fir.declare %[[VAL_15]] typeparams %[[VAL_0]] uniq_name("_QQclX68656C6C6F") fortran_attrs<parameter> : (!fir.ref<!fir.char<1,5>>, index) -> !fir.ref<!fir.char<1,5>>
! CHECK:         %[[VAL_17:.*]] = arith.constant 1 : i64
! CHECK:         %[[VAL_18:.*]] = fir.convert %[[VAL_0]] : (index) -> i64
! CHECK:         %[[VAL_19:.*]] = arith.muli %[[VAL_17]], %[[VAL_18]] : i64
! CHECK:         %[[VAL_20:.*]] = fir.convert %[[VAL_14]] : (!fir.ref<!fir.char<1,5>>) -> !llvm.ptr
! CHECK:         %[[VAL_21:.*]] = fir.convert %[[VAL_16]] : (!fir.ref<!fir.char<1,5>>) -> !llvm.ptr
! CHECK:         "llvm.intr.memmove"(%[[VAL_20]], %[[VAL_21]], %[[VAL_19]]) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
! CHECK:         %[[VAL_22:.*]] = fir.address_of(@_QQclX68656C6C6F) : !fir.ref<!fir.char<1,5>>
! CHECK:         %[[VAL_23:.*]] = fir.declare %[[VAL_22]] typeparams %[[VAL_0]] uniq_name("_QQclX68656C6C6F") fortran_attrs<parameter> : (!fir.ref<!fir.char<1,5>>, index) -> !fir.ref<!fir.char<1,5>>
! CHECK:         %[[VAL_24:.*]] = fir.load %[[VAL_12]] : !fir.ref<!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>>
! CHECK:         %[[VAL_25:.*]] = fir.box_addr %[[VAL_24]] : (!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>) -> !fir.heap<!fir.char<1,5>>
! CHECK:         %[[VAL_26:.*]] = arith.constant 5 : index
! CHECK:         %[[VAL_27:.*]] = arith.constant 1 : i64
! CHECK:         %[[VAL_28:.*]] = fir.convert %[[VAL_26]] : (index) -> i64
! CHECK:         %[[VAL_29:.*]] = arith.muli %[[VAL_27]], %[[VAL_28]] : i64
! CHECK:         %[[VAL_30:.*]] = fir.convert %[[VAL_25]] : (!fir.heap<!fir.char<1,5>>) -> !llvm.ptr
! CHECK:         %[[VAL_31:.*]] = fir.convert %[[VAL_23]] : (!fir.ref<!fir.char<1,5>>) -> !llvm.ptr
! CHECK:         "llvm.intr.memmove"(%[[VAL_30]], %[[VAL_31]], %[[VAL_29]]) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
! CHECK:         %[[VAL_32:.*]] = mif.this_image : () -> i32
! CHECK:         %[[VAL_33:.*]] = arith.cmpi eq, %[[VAL_32]], %[[VAL_3]] : i32
! CHECK:         fir.if %[[VAL_33]] {
! CHECK:           %[[VAL_38:.*]] = fir.address_of(@_QQclX776F726C64) : !fir.ref<!fir.char<1,5>>
! CHECK:           %[[VAL_39:.*]] = fir.declare %[[VAL_38]] typeparams %[[VAL_0]] uniq_name("_QQclX776F726C64") fortran_attrs<parameter> : (!fir.ref<!fir.char<1,5>>, index) -> !fir.ref<!fir.char<1,5>>
! CHECK:           %[[VAL_40:.*]] = fir.load %[[VAL_12]] : !fir.ref<!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>>
! CHECK:           %[[VAL_41:.*]] = fir.box_addr %[[VAL_40]] : (!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>) -> !fir.heap<!fir.char<1,5>>
! CHECK:           %[[VAL_42:.*]] = arith.constant 5 : index
! CHECK:           %[[VAL_43:.*]] = arith.constant 1 : i64
! CHECK:           %[[VAL_44:.*]] = fir.convert %[[VAL_42]] : (index) -> i64
! CHECK:           %[[VAL_45:.*]] = arith.muli %[[VAL_43]], %[[VAL_44]] : i64
! CHECK:           %[[VAL_46:.*]] = fir.convert %[[VAL_41]] : (!fir.heap<!fir.char<1,5>>) -> !llvm.ptr
! CHECK:           %[[VAL_47:.*]] = fir.convert %[[VAL_39]] : (!fir.ref<!fir.char<1,5>>) -> !llvm.ptr
! CHECK:           "llvm.intr.memmove"(%[[VAL_46]], %[[VAL_47]], %[[VAL_45]]) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
! CHECK:         }
! CHECK:         %[[VAL_34:.*]] = fir.load %[[VAL_12]] : !fir.ref<!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>>
! CHECK:         %[[VAL_35:.*]] = fir.box_addr %[[VAL_34]] : (!fir.box<!fir.heap<!fir.char<1,5>>, corank:1>) -> !fir.heap<!fir.char<1,5>>
! CHECK:         %[[VAL_36:.*]] = fir.declare %[[VAL_4]] typeparams %[[VAL_0]] uniq_name(".tmp") : (!fir.ref<!fir.char<1,5>>, index) -> !fir.ref<!fir.char<1,5>>
! CHECK:         mif.get_coarray from %[[VAL_35]][%[[VAL_1]]] to %[[VAL_36]] : (!fir.heap<!fir.char<1,5>>, i64, !fir.ref<!fir.char<1,5>>) -> ()
! CHECK:         %[[VAL_37:.*]] = arith.constant 1 : i64
! CHECK:         %[[VAL_48:.*]] = fir.convert %[[VAL_0]] : (index) -> i64
! CHECK:         %[[VAL_49:.*]] = arith.muli %[[VAL_37]], %[[VAL_48]] : i64
! CHECK:         %[[VAL_50:.*]] = fir.convert %[[VAL_14]] : (!fir.ref<!fir.char<1,5>>) -> !llvm.ptr
! CHECK:         %[[VAL_51:.*]] = fir.convert %[[VAL_36]] : (!fir.ref<!fir.char<1,5>>) -> !llvm.ptr
! CHECK:         "llvm.intr.memmove"(%[[VAL_50]], %[[VAL_51]], %[[VAL_49]]) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
! CHECK:         return
! CHECK:       }
