// RUN: %clang_cc1 -fsycl-is-host -emit-llvm -triple x86_64-unknown-linux-gnu -std=c++17 %s -o - | FileCheck --check-prefixes=CHECK-HOST %s
// RUN: %clang_cc1 -fsycl-is-device -emit-llvm -triple spirv64-unknown-unknown -std=c++17 %s -o - | FileCheck --check-prefixes=CHECK-DEVICE %s

// This test validates code generation for AST portions synthesized to call
// sycl_kernel_launch and sycl_reify_kernel_parameters in the presence of
// kernel parameters that include objects of a type declared with the
// sycl_reified_kernel_parameter attribute.

// A unique kernel name type is required for each declared kernel entry point.
template<int> struct KN;

template<typename KI, typename... Ts>
auto sycl_kernel_launch(Ts&... kps) {
  return [&](auto&... subobjects) {
    ((void)kps, ...);
    ((subobjects.dm = sizeof...(kps)), ...);
  };
}

template<typename KI, typename... Ts>
auto sycl_reify_kernel_parameters(Ts&... kps) {
  return [&](auto&... subobjects) {
    ((void)kps, ...);
    ((subobjects.dm = sizeof...(kps)), ...);
  };
}

template<typename KN, typename KT>
[[clang::sycl_kernel_entry_point(KN)]]
void skep(const KT &k) {
  k();
}

struct [[clang::sycl_reified_kernel_parameter]] SRKP {
  mutable int dm;
};

struct KP : SRKP {
  SRKP srkp;
  void operator()() const;
};

void test1(KP kp) {
  skep<KN<0>>([=] { (void)kp; });
}

// Check skep(const KT&) and the synthesized calls to sycl_kernel_launch()
// and the callable it returns.
// CHECK-HOST-LABEL:   define internal void @_Z4skepI2KNILi0EEZ5test12KPEUlvE_EvRKT0_(
// CHECK-HOST-SAME:        ptr noundef nonnull align 4 dereferenceable(8) %k) #{{[0-9]+}} {
// CHECK-HOST-NEXT:    entry:
// CHECK-HOST-NEXT:      [[K_ADDR:%.*]] = alloca ptr, align 8
// CHECK-HOST-NEXT:      [[CB:%.*]] = alloca [[CB_TY:%[^,]+]], align 8
// CHECK-HOST-NEXT:      store ptr %k, ptr [[K_ADDR]], align 8
// CHECK-HOST-NEXT:      [[K0:%.*]] = load ptr, ptr [[K_ADDR]], align 8, !nonnull [[NONNULL:![0-9]+]], !align [[ALIGN:![0-9]+]]
// CHECK-HOST-NEXT:      [[CALL:%.*]] = call ptr @_Z18sycl_kernel_launchI18__sycl_kernel_infoI2KNILi0EEEJKZ5test12KPEUlvE_EEDaDpRT0_(
// CHECK-HOST-SAME:        ptr noundef nonnull align 4 dereferenceable(8) [[K0]])
// CHECK-HOST-NEXT:      [[COERCE:%.*]] = getelementptr inbounds nuw [[CB_TY]], ptr [[CB]], i32 0, i32 0
// CHECK-HOST-NEXT:      store ptr [[CALL]], ptr [[COERCE]], align 8
// CHECK-HOST-NEXT:      [[K1:%.*]] = load ptr, ptr [[K_ADDR]], align 8, !nonnull [[NONNULL]], !align [[ALIGN]]
// CHECK-HOST-NEXT:      [[BASE:%.*]] = getelementptr inbounds nuw [[KT_TY:%[^,]+]], ptr [[K1]], i32 0, i32 0
// CHECK-HOST-NEXT:      [[K2:%.*]] = load ptr, ptr [[K_ADDR]], align 8, !nonnull [[NONNULL]], !align [[ALIGN]]
// CHECK-HOST-NEXT:      [[KP:%.*]] = getelementptr inbounds nuw [[KT_TY]], ptr [[K2]], i32 0, i32 0
// CHECK-HOST-NEXT:      %srkp = getelementptr inbounds nuw %struct.KP, ptr [[KP]], i32 0, i32 1
// CHECK-HOST-NEXT:      call void @_ZZ18sycl_kernel_launchI18__sycl_kernel_infoI2KNILi0EEEJKZ5test12KPEUlvE_EEDaDpRT0_ENKUlDpRT_E_clIJK4SRKPSG_EEEDaSC_(
// CHECK-HOST-SAME:        ptr noundef nonnull align 8 dereferenceable(8) [[CB]],
// CHECK-HOST-SAME:        ptr noundef nonnull align 4 dereferenceable(4) [[BASE]],
// CHECK-HOST-SAME:        ptr noundef nonnull align 4 dereferenceable(4) %srkp)
// CHECK-HOST-NEXT:      ret void
// CHECK-HOST-NEXT:    }

// Check the generated offload kernel entry point and the synthesized calls to
// sycl_reify_kernel_parameters() and the callable it returns.
// CHECK-DEVICE-LABEL: define spir_kernel void @_ZTS2KNILi0EE(
// CHECK-DEVICE-SAME:      ptr noundef byval([[KT_TY:%[^)]+]]) align 4 %k) #{{[0-9]+}} {
// CHECK-DEVICE-NEXT:  entry:
// CHECK-DEVICE-NEXT:    [[CB:%.*]] = alloca [[CB_TY:%[^,]+]], align 8
// CHECK-DEVICE-NEXT:    [[CB_AS:%.*]] = addrspacecast ptr [[CB]] to ptr addrspace(4)
// CHECK-DEVICE-NEXT:    [[K_AS:%.*]] = addrspacecast ptr %k to ptr addrspace(4)
// CHECK-DEVICE-NEXT:    [[CB_AS_AS:%.*]] = addrspacecast ptr addrspace(4) [[CB_AS]] to ptr
// CHECK-DEVICE-NEXT:    call spir_func void @_Z28sycl_reify_kernel_parametersI18__sycl_kernel_infoI2KNILi0EEEJKZ5test12KPEUlvE_EEDaDpRT0_(
// CHECK-DEVICE-SAME:      ptr dead_on_unwind writable sret([[CB_TY]]) align 8 [[CB_AS_AS]],
// CHECK-DEVICE-SAME:      ptr addrspace(4) noundef align 4 dereferenceable(8) [[K_AS]]) #{{[0-9]+}}
// CHECK-DEVICE-NEXT:    [[BASE:%.*]] = getelementptr inbounds nuw [[KT_TY]], ptr addrspace(4) [[K_AS]], i32 0, i32 0
// CHECK-DEVICE-NEXT:    [[KP:%.*]] = getelementptr inbounds nuw [[KT_TY]], ptr addrspace(4) [[K_AS]], i32 0, i32 0
// CHECK-DEVICE-NEXT:    %srkp = getelementptr inbounds nuw %struct.KP, ptr addrspace(4) [[KP]], i32 0, i32 1
// CHECK-DEVICE-NEXT:    call spir_func void @_ZZ28sycl_reify_kernel_parametersI18__sycl_kernel_infoI2KNILi0EEEJKZ5test12KPEUlvE_EEDaDpRT0_ENKUlDpRT_E_clIJK4SRKPSG_EEEDaSC_(
// CHECK-DEVICE-SAME:      ptr addrspace(4) noundef align 8 dereferenceable_or_null(8) [[CB_AS]],
// CHECK-DEVICE-SAME:      ptr addrspace(4) noundef align 4 dereferenceable(4) [[BASE]],
// CHECK-DEVICE-SAME:      ptr addrspace(4) noundef align 4 dereferenceable(4) %srkp) #{{[0-9]+}}
// CHECK-DEVICE-NEXT:    call spir_func void @_ZZ5test12KPENKUlvE_clEv(
// CHECK-DEVICE-SAME:      ptr addrspace(4) noundef align 4 dereferenceable_or_null(8) [[K_AS]]) #{{[0-9]+}}
// CHECK-DEVICE-NEXT:    ret void
// CHECK-DEVICE-NEXT:  }
