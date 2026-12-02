! RUN: %flang_fc1 -emit-fir -fcoarray %s -o - 2>&1 | FileCheck %s
! Using emit-fir here to get the output after the hlfir.designate conversion performed by MIFAccessOpConversion.

program p
  implicit none

  type :: t
    integer :: i
    real    :: r
  end type

  type :: t_arr
    integer :: arr(4)
  end type

  type(t) :: d[*]
  type(t) :: da(3)[*]
  type(t_arr) :: ta(3)[*]
  integer :: n = 2

  ! CHECK: %[[VAL_53:.*]] = mif.this_image : () -> i32
  ! CHECK: %[[VAL_54:.*]] = arith.cmpi eq, %[[VAL_53]], %{{.*}} : i32
  ! CHECK: fir.if %[[VAL_54]] {
  if (this_image() == 1) then
    d[n]        = t(3, 4.)
    ! CHECK: %[[VAL_55:.*]] = fir.address_of(@_QQro._QFTt.0) : !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
    ! CHECK: %[[VAL_56:.*]] = fir.declare %[[VAL_55]] uniq_name("_QQro._QFTt.0") fortran_attrs<parameter> : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
    ! CHECK: %[[VAL_57:.*]] = fir.load %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_58:.*]] = fir.convert %[[VAL_57]] : (i32) -> i64
    ! CHECK: mif.put_coarray from %[[VAL_56]] to %{{.*}}[%[[VAL_58]]] : (!fir.ref<!fir.box<!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, corank:1>>, i64, !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> ()

    d[n]%i      = 5
    ! CHECK: fir.store %{{.*}} to %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_59:.*]] = fir.load %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_60:.*]] = fir.convert %[[VAL_59]] : (i32) -> i64
    ! CHECK: mif.put_coarray from %{{.*}} to %{{.*}}[%[[VAL_60]]] : (!fir.ref<!fir.box<!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, corank:1>>, i64, !fir.ref<i32>) -> ()

    da(2)[n]%i  = 6
    ! CHECK: %[[VAL_61:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>>
    ! CHECK: %{{.*}} = arith.constant 0 : index
    ! CHECK: %[[VAL_62:.*]]:3 = fir.box_dims %[[VAL_61]], %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>, index) -> (index, index, index)
    ! CHECK: %[[VAL_63:.*]] = fir.shift %[[VAL_62]]#0 : (index) -> !fir.shift<1>
    ! CHECK: %[[VAL_64:.*]] = fir.array_coor %[[VAL_61]](%[[VAL_63]]) %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>, !fir.shift<1>, index) -> !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
    ! CHECK: fir.store %{{.*}} to %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_65:.*]] = fir.load %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_66:.*]] = fir.convert %[[VAL_65]] : (i32) -> i64
    ! CHECK: mif.put_coarray from %{{.*}} to %[[VAL_64]][%[[VAL_66]]] : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>, i64, !fir.ref<i32>) -> ()

    da(3)[n]    = da(1)
    ! CHECK: %[[VAL_67:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>>
    ! CHECK: %{{.*}} = arith.constant 0 : index
    ! CHECK: %[[VAL_68:.*]]:3 = fir.box_dims %[[VAL_67]], %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>, index) -> (index, index, index)
    ! CHECK: %[[VAL_69:.*]] = fir.shift %[[VAL_68]]#0 : (index) -> !fir.shift<1>
    ! CHECK: %[[VAL_70:.*]] = fir.array_coor %[[VAL_67]](%[[VAL_69]]) %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>, !fir.shift<1>, index) -> !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
    ! CHECK: %[[VAL_71:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>>
    ! CHECK: %{{.*}} = arith.constant 0 : index
    ! CHECK: %[[VAL_72:.*]]:3 = fir.box_dims %[[VAL_71]], %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>, index) -> (index, index, index)
    ! CHECK: %[[VAL_73:.*]] = fir.shift %[[VAL_72]]#0 : (index) -> !fir.shift<1>
    ! CHECK: %[[VAL_74:.*]] = fir.array_coor %[[VAL_71]](%[[VAL_73]]) %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>, !fir.shift<1>, index) -> !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
    ! CHECK: %[[VAL_75:.*]] = fir.load %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_76:.*]] = fir.convert %[[VAL_75]] : (i32) -> i64
    ! CHECK: mif.put_coarray from %[[VAL_74]] to %[[VAL_70]][%[[VAL_76]]] : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>, i64, !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> ()

    ta(2)[n]%arr(3)   = 9
    ! CHECK: %[[VAL_77:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>>
    ! CHECK: %{{.*}} = arith.constant 0 : index
    ! CHECK: %[[VAL_78:.*]]:3 = fir.box_dims %[[VAL_77]], %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>, index) -> (index, index, index)
    ! CHECK: %[[VAL_79:.*]] = fir.shift %[[VAL_78]]#0 : (index) -> !fir.shift<1>
    ! CHECK: %[[VAL_80:.*]] = fir.array_coor %[[VAL_77]](%[[VAL_79]]) %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>, !fir.shift<1>, index) -> !fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>
    ! CHECK: fir.store %{{.*}} to %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_81:.*]] = fir.load %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_82:.*]] = fir.convert %[[VAL_81]] : (i32) -> i64
    ! CHECK: mif.put_coarray from %{{.*}} to %[[VAL_80]][%[[VAL_82]]] : (!fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>, i64, !fir.ref<i32>) -> ()

    ta(2)[n]%arr(1:4) = ta(1)%arr
    ! CHECK: %[[VAL_83:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>>
    ! CHECK: %{{.*}} = arith.constant 0 : index
    ! CHECK: %[[VAL_84:.*]]:3 = fir.box_dims %[[VAL_83]], %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>, index) -> (index, index, index)
    ! CHECK: %[[VAL_85:.*]] = fir.shift %[[VAL_84]]#0 : (index) -> !fir.shift<1>
    ! CHECK: %[[VAL_86:.*]] = fir.array_coor %[[VAL_83]](%[[VAL_85]]) %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>, !fir.shift<1>, index) -> !fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>
    ! CHECK: %[[VAL_87:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>>
    ! CHECK: %{{.*}} = arith.constant 0 : index
    ! CHECK: %[[VAL_88:.*]]:3 = fir.box_dims %[[VAL_87]], %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>, index) -> (index, index, index)
    ! CHECK: %[[VAL_89:.*]] = fir.shift %[[VAL_88]]#0 : (index) -> !fir.shift<1>
    ! CHECK: %[[VAL_90:.*]] = fir.array_coor %[[VAL_87]](%[[VAL_89]]) %{{.*}} : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>, !fir.shift<1>, index) -> !fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>
    ! CHECK: %[[VAL_91:.*]] = fir.shape %{{.*}} : (index) -> !fir.shape<1>
    ! CHECK: %[[VAL_92:.*]] = fir.field_index arr, !fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>
    ! CHECK: %[[VAL_93:.*]] = fir.coordinate_of %[[VAL_90]], arr : (!fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>) -> !fir.ref<!fir.array<4xi32>>
    ! CHECK: %[[VAL_94:.*]] = fir.load %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[VAL_95:.*]] = fir.convert %[[VAL_94]] : (i32) -> i64
    ! CHECK: mif.put_coarray from %[[VAL_93]] to %[[VAL_86]][%[[VAL_95]]] : (!fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>, i64, !fir.ref<!fir.array<4xi32>>) -> ()
  end if
  ! CHECK: }
end program
