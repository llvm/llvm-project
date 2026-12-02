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
  type(t) :: dv
  integer :: tmp(4)
  integer :: v, n = 2
  real :: r 

  dv  = d[n]
! CHECK: %[[VAL_67:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, corank:1>>
! CHECK: %[[VAL_68:.*]] = fir.box_addr %[[VAL_67]] : (!fir.box<!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, corank:1>) -> !fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>
! CHECK: %[[VAL_69:.*]] = fir.load %{{.*}} : !fir.ref<i32>
! CHECK: %[[VAL_70:.*]] = fir.convert %[[VAL_69]] : (i32) -> i64
! CHECK: %[[VAL_71:.*]] = fir.declare %{{.*}} uniq_name(".tmp") : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
! CHECK: mif.get_coarray from %[[VAL_68]][%[[VAL_70]]] to %[[VAL_71]] : (!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, i64, !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> ()
! CHECK: fir.copy %[[VAL_71]] to %{{.*}} no_overlap : !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>, !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>

  v   = d[1]%i
! CHECK: %[[VAL_72:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, corank:1>>
! CHECK: %[[VAL_73:.*]] = fir.box_addr %[[VAL_72]] : (!fir.box<!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, corank:1>) -> !fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>
! CHECK: %[[VAL_74:.*]] = fir.declare %{{.*}} uniq_name(".tmp") : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
! CHECK: mif.get_coarray from %[[VAL_73]][%{{.*}}] to %[[VAL_74]] : (!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, i64, !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> ()
! CHECK: %[[VAL_75:.*]] = fir.field_index i, !fir.type<_QFTt{i:i32,r:f32}>
! CHECK: %[[VAL_76:.*]] = fir.coordinate_of %[[VAL_74]], i : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> !fir.ref<i32>
! CHECK: %[[VAL_77:.*]] = fir.load %[[VAL_76]] : !fir.ref<i32>
! CHECK: fir.store %[[VAL_77]] to %{{.*}} : !fir.ref<i32>

  r   = d[1]%r
! CHECK: %[[VAL_78:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, corank:1>>
! CHECK: %[[VAL_79:.*]] = fir.box_addr %[[VAL_78]] : (!fir.box<!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, corank:1>) -> !fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>
! CHECK: %[[VAL_80:.*]] = fir.declare %{{.*}} uniq_name(".tmp") : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
! CHECK: mif.get_coarray from %[[VAL_79]][%{{.*}}] to %[[VAL_80]] : (!fir.heap<!fir.type<_QFTt{i:i32,r:f32}>>, i64, !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> ()
! CHECK: %[[VAL_81:.*]] = fir.field_index r, !fir.type<_QFTt{i:i32,r:f32}>
! CHECK: %[[VAL_82:.*]] = fir.coordinate_of %[[VAL_80]], r : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> !fir.ref<f32>
! CHECK: %[[VAL_83:.*]] = fir.load %[[VAL_82]] : !fir.ref<f32>
! CHECK: fir.store %[[VAL_83]] to %{{.*}} : !fir.ref<f32>
  
  v   = da(2)[1]%i
! CHECK: %[[VAL_84:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>>
! CHECK: %[[VAL_85:.*]] = fir.declare %{{.*}} uniq_name(".tmp") : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
! CHECK: mif.get_coarray from %[[VAL_84]][%{{.*}}] to %[[VAL_85]] : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>, i64, !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> ()
! CHECK: %[[VAL_86:.*]] = fir.field_index i, !fir.type<_QFTt{i:i32,r:f32}>
! CHECK: %[[VAL_87:.*]] = fir.coordinate_of %[[VAL_85]], i : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> !fir.ref<i32>
! CHECK: %[[VAL_88:.*]] = fir.load %[[VAL_87]] : !fir.ref<i32>
! CHECK: fir.store %[[VAL_88]] to %{{.*}} : !fir.ref<i32>
  
  dv  = da(3)[1]
! CHECK: %[[VAL_89:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>>
! CHECK: %[[VAL_90:.*]] = fir.declare %{{.*}} uniq_name(".tmp") : (!fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
! CHECK: mif.get_coarray from %[[VAL_89]][%{{.*}}] to %[[VAL_90]] : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt{i:i32,r:f32}>>>, corank:1>, i64, !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>) -> ()
! CHECK: fir.copy %[[VAL_90]] to %{{.*}} no_overlap : !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>, !fir.ref<!fir.type<_QFTt{i:i32,r:f32}>>
  
  tmp = ta(2)[n]%arr(1:4)
! CHECK: %[[VAL_91:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>>
! CHECK: %[[VAL_92:.*]] = fir.load %{{.*}} : !fir.ref<i32>
! CHECK: %[[VAL_93:.*]] = fir.convert %[[VAL_92]] : (i32) -> i64
! CHECK: %[[VAL_94:.*]] = fir.declare %{{.*}} uniq_name(".tmp") : (!fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>) -> !fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>
! CHECK: mif.get_coarray from %[[VAL_91]][%[[VAL_93]]] to %[[VAL_94]] : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>, i64, !fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>) -> ()
! CHECK: %[[VAL_95:.*]] = fir.shape %{{.*}} : (index) -> !fir.shape<1>
! CHECK: %[[VAL_96:.*]] = fir.shape %{{.*}} : (index) -> !fir.shape<1>
! CHECK: %[[VAL_97:.*]] = fir.field_index arr, !fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>
! CHECK: %[[VAL_98:.*]] = fir.coordinate_of %[[VAL_94]], arr : (!fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>) -> !fir.ref<!fir.array<4xi32>>
! CHECK: %[[VAL_99:.*]] = fir.array_coor %[[VAL_98]](%[[VAL_95]]) %{{.*}} : (!fir.ref<!fir.array<4xi32>>, !fir.shape<1>, index) -> !fir.ref<i32>
! CHECK: %[[VAL_100:.*]] = fir.convert %[[VAL_99]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi32>>
! CHECK: %[[VAL_101:.*]] = fir.shape %{{.*}} : (index) -> !fir.shape<1>
! CHECK: %[[VAL_102:.*]] = fir.embox %[[VAL_100]](%[[VAL_101]]) : (!fir.ref<!fir.array<4xi32>>, !fir.shape<1>) -> !fir.box<!fir.array<4xi32>>
! CHECK: %[[VAL_103:.*]] = fir.shape %{{.*}} : (index) -> !fir.shape<1>
! CHECK: %[[VAL_104:.*]] = fir.embox %{{.*}}(%[[VAL_103]]) : (!fir.ref<!fir.array<4xi32>>, !fir.shape<1>) -> !fir.box<!fir.array<4xi32>>
! CHECK: fir.store %[[VAL_104]] to %{{.*}} : !fir.ref<!fir.box<!fir.array<4xi32>>>
! CHECK: %[[VAL_105:.*]] = fir.address_of(@_QQclX{{.*}}) : !fir.ref<!fir.char<1,{{[0-9]+}}>>
! CHECK: %[[VAL_106:.*]] = fir.convert %{{.*}} : (!fir.ref<!fir.box<!fir.array<4xi32>>>) -> !fir.ref<!fir.box<none>>
! CHECK: %[[VAL_107:.*]] = fir.convert %[[VAL_102]] : (!fir.box<!fir.array<4xi32>>) -> !fir.box<none>
! CHECK: %[[VAL_108:.*]] = fir.convert %[[VAL_105]] : (!fir.ref<!fir.char<1,{{[0-9]+}}>>) -> !fir.ref<i8>
! CHECK: fir.call @_FortranAAssignSimple(%[[VAL_106]], %[[VAL_107]], %[[VAL_108]], %{{.*}}) : (!fir.ref<!fir.box<none>>, !fir.box<none>, !fir.ref<i8>, i32) -> ()
  
  v   = ta(2)[1]%arr(3)
! CHECK: %[[VAL_109:.*]] = fir.load %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>>
! CHECK: %[[VAL_110:.*]] = fir.declare %{{.*}} uniq_name(".tmp") : (!fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>) -> !fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>
! CHECK: mif.get_coarray from %[[VAL_109]][%{{.*}}] to %[[VAL_110]] : (!fir.box<!fir.heap<!fir.array<3x!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>>, corank:1>, i64, !fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>) -> ()
! CHECK: %[[VAL_111:.*]] = fir.shape %{{.*}} : (index) -> !fir.shape<1>
! CHECK: %[[VAL_112:.*]] = fir.field_index arr, !fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>
! CHECK: %[[VAL_113:.*]] = fir.coordinate_of %[[VAL_110]], arr : (!fir.ref<!fir.type<_QFTt_arr{arr:!fir.array<4xi32>}>>) -> !fir.ref<!fir.array<4xi32>>
! CHECK: %[[VAL_114:.*]] = fir.array_coor %[[VAL_113]](%[[VAL_111]]) %{{.*}} : (!fir.ref<!fir.array<4xi32>>, !fir.shape<1>, index) -> !fir.ref<i32>
! CHECK: %[[VAL_115:.*]] = fir.load %[[VAL_114]] : !fir.ref<i32>
! CHECK: fir.store %[[VAL_115]] to %{{.*}} : !fir.ref<i32>
end program
