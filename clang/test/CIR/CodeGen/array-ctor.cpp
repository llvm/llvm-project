// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -fclangir -fcxx-exceptions -fexceptions -emit-cir %s -o %t.eh.cir
// RUN: FileCheck --input-file=%t.eh.cir %s --check-prefixes=TEMP,TEMP-EH
// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -emit-cir -mmlir --mlir-print-ir-before=cir-lowering-prepare %s -o -  2>&1 | FileCheck --check-prefixes=CIR-BEFORE-LPP %s
// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefixes=CIR,TEMP,TEMP-NOEH
// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefixes=LLVM,TEMP-IR,TEMP-LLVM
// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -Wno-unused-value -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=OGCG,TEMP-IR

struct S {
    S();
};

void foo() {
    S s[42];
}

// CIR-BEFORE-LPP: cir.func {{.*}} @_Z3foov()
// CIR-BEFORE-LPP:   %[[ARRAY:.*]] = cir.alloca "s" {{.*}} init : !cir.ptr<!cir.array<!rec_S x 42>>
// CIR-BEFORE-LPP:   cir.array.ctor %[[ARRAY]] : !cir.ptr<!cir.array<!rec_S x 42>> {
// CIR-BEFORE-LPP:    ^bb0(%[[ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:      cir.call @_ZN1SC1Ev(%[[ARG]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:    }
// CIR-BEFORE-LPP:   cir.return
// CIR-BEFORE-LPP: }

// CIR: cir.func {{.*}} @_Z3foov()
// CIR:   %[[ARRAY:.*]] = cir.alloca "s" {{.*}} init : !cir.ptr<!cir.array<!rec_S x 42>>
// CIR:   %[[CONST42:.*]] = cir.const #cir.int<42> : !u64i
// CIR:   %[[DECAY:.*]] = cir.cast array_to_ptrdecay %[[ARRAY]] : !cir.ptr<!cir.array<!rec_S x 42>> -> !cir.ptr<!rec_S>
// CIR:   %[[END_PTR:.*]] = cir.ptr_stride inbounds %[[DECAY]], %[[CONST42]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:   %[[ITER:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR:   cir.store %[[DECAY]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:   cir.do {
// CIR:     %[[CURRENT:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:     cir.call @_ZN1SC1Ev(%[[CURRENT]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR:     %[[CONST1:.*]] = cir.const #cir.int<1> : !u64i
// CIR:     %[[NEXT:.*]] = cir.ptr_stride inbounds %[[CURRENT]], %[[CONST1]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:     cir.store %[[NEXT]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:     cir.yield
// CIR:   } while {
// CIR:     %[[CURRENT2:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:     %[[CMP:.*]] = cir.cmp ne %[[CURRENT2]], %[[END_PTR]] : !cir.ptr<!rec_S>
// CIR:     cir.condition(%[[CMP]])
// CIR:   }
// CIR:   cir.return
// CIR: }

// LLVM: define dso_local void @_Z3foov()
// LLVM: %[[ARRAY:.*]] = alloca [42 x %struct.S]
// LLVM: %[[START:.*]] = getelementptr %struct.S, ptr %[[ARRAY]], i32 0
// LLVM: %[[END:.*]] = getelementptr inbounds %struct.S, ptr %[[START]], i64 42
// LLVM: %[[ITER:.*]] = alloca ptr
// LLVM: store ptr %[[START]], ptr %[[ITER]]
// LLVM: br label %[[LOOP:.*]]
// LLVM: [[COND:.*]]:
// LLVM: %[[CURRENT_CHECK:.*]] = load ptr, ptr %[[ITER]]
// LLVM: %[[DONE:.*]] = icmp ne ptr %[[CURRENT_CHECK]], %[[END]]
// LLVM: br i1 %[[DONE]], label %[[LOOP]], label %[[EXIT:.*]]
// LLVM: [[LOOP]]:
// LLVM: %[[CURRENT:.*]] = load ptr, ptr %[[ITER]]
// LLVM: call void @_ZN1SC1Ev(ptr{{.*}} %[[CURRENT]])
// LLVM: %[[NEXT:.*]] = getelementptr inbounds %struct.S, ptr %[[CURRENT]], i64 1
// LLVM: store ptr %[[NEXT]], ptr %[[ITER]]
// LLVM: br label %[[COND]]
// LLVM: [[EXIT]]:
// LLVM: ret void

// OGCG: define dso_local void @_Z3foov()
// OGCG: %[[ARRAY:.*]] = alloca [42 x %struct.S]
// OGCG: %[[START:.*]] = getelementptr{{.*}} %struct.S{{.*}}
// OGCG: %[[END:.*]] = getelementptr{{.*}} %struct.S{{.*}} i64 42
// OGCG: br label %[[LOOP:.*]]
// OGCG: [[LOOP]]:
// OGCG: %[[CURRENT:.*]] = phi ptr [ %[[START]], %{{.*}} ], [ %[[NEXT:.*]], %[[LOOP]] ]
// OGCG: call void @_ZN1SC1Ev(ptr{{.*}})
// OGCG: %[[NEXT]] = getelementptr{{.*}} %struct.S{{.*}} i64 1
// OGCG: %[[DONE:.*]] = icmp eq ptr %[[NEXT]], %[[END]]
// OGCG: br i1 %[[DONE]], label %[[EXIT:.*]], label %[[LOOP]]
// OGCG: [[EXIT]]:
// OGCG: ret void

void zero_sized() {
    S s[0];
}

// CIR-BEFORE-LPP:     cir.func {{.*}} @_Z10zero_sizedv()
// CIR-BEFORE-LPP:       cir.alloca "s" {{.*}} : !cir.ptr<!cir.array<!rec_S x 0>>
// CIR-BEFORE-LPP-NOT:   cir.array.ctor
// CIR-BEFORE-LPP:       cir.return

// CIR:     cir.func {{.*}} @_Z10zero_sizedv()
// CIR:       cir.alloca "s" {{.*}} : !cir.ptr<!cir.array<!rec_S x 0>>
// CIR-NOT:   cir.do
// CIR-NOT:   cir.call @_ZN1SC1Ev
// CIR:       cir.return

// LLVM:     define dso_local void @_Z10zero_sizedv()
// LLVM:       alloca [0 x %struct.S]
// LLVM-NOT:   call void @_ZN1SC1Ev
// LLVM:       ret void

// OGCG:     define dso_local void @_Z10zero_sizedv()
// OGCG:       alloca [0 x %struct.S]
// OGCG-NOT:   call void @_ZN1SC1Ev
// OGCG:       ret void

void multi_dimensional() {
    S s[3][5];
}

// CIR-BEFORE-LPP:     cir.func{{.*}} @_Z17multi_dimensionalv()
// CIR-BEFORE-LPP:       %[[S:.*]] = cir.alloca "s" {{.*}} init : !cir.ptr<!cir.array<!cir.array<!rec_S x 5> x 3>>
// CIR-BEFORE-LPP:       %[[FLAT:.*]] = cir.cast bitcast %[[S]] : !cir.ptr<!cir.array<!cir.array<!rec_S x 5> x 3>> -> !cir.ptr<!cir.array<!rec_S x 15>>
// CIR-BEFORE-LPP:       cir.array.ctor %[[FLAT]] : !cir.ptr<!cir.array<!rec_S x 15>> {
// CIR-BEFORE-LPP:        ^bb0(%[[ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:          cir.call @_ZN1SC1Ev(%[[ARG]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:       }
// CIR-BEFORE-LPP:       cir.return

// CIR:     cir.func{{.*}} @_Z17multi_dimensionalv()
// CIR:       %[[S:.*]] = cir.alloca "s" {{.*}} init : !cir.ptr<!cir.array<!cir.array<!rec_S x 5> x 3>>
// CIR:       %[[CONST15:.*]] = cir.const #cir.int<15> : !u64i
// CIR:       %[[DECAY:.*]] = cir.cast array_to_ptrdecay {{.*}} : !cir.ptr<!cir.array<!rec_S x 15>> -> !cir.ptr<!rec_S>
// CIR:       %[[END_PTR:.*]] = cir.ptr_stride inbounds %[[DECAY]], %[[CONST15]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:       %[[ITER:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR:       cir.store %[[DECAY]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:       cir.do {
// CIR:         %[[CURRENT:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:         cir.call @_ZN1SC1Ev(%[[CURRENT]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR:         %[[CONST1:.*]] = cir.const #cir.int<1> : !u64i
// CIR:         %[[NEXT:.*]] = cir.ptr_stride inbounds %[[CURRENT]], %[[CONST1]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:         cir.store %[[NEXT]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:         cir.yield
// CIR:       } while {
// CIR:         %[[CURRENT2:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:         %[[CMP:.*]] = cir.cmp ne %[[CURRENT2]], %[[END_PTR]] : !cir.ptr<!rec_S>
// CIR:         cir.condition(%[[CMP]])
// CIR:       }
// CIR:       cir.return

// LLVM:     define{{.*}} @_Z17multi_dimensionalv()
// LLVM:       %[[S:.*]] = alloca [3 x [5 x %struct.S]]
// LLVM:       %[[START:.*]] = getelementptr %struct.S, ptr %[[S]], i32 0
// LLVM:       %[[END:.*]] = getelementptr inbounds %struct.S, ptr %[[START]], i64 15
// LLVM:       %[[ITER:.*]] = alloca ptr
// LLVM:       store ptr %[[START]], ptr %[[ITER]]
// LLVM:       br label %[[LOOP:.*]]
// LLVM:     [[COND:.*]]:
// LLVM:       %[[CURRENT_CHECK:.*]] = load ptr, ptr %[[ITER]]
// LLVM:       %[[DONE:.*]] = icmp ne ptr %[[CURRENT_CHECK]], %[[END]]
// LLVM:       br i1 %[[DONE]], label %[[LOOP]], label %[[EXIT:.*]]
// LLVM:     [[LOOP]]:
// LLVM:       %[[CURRENT:.*]] = load ptr, ptr %[[ITER]]
// LLVM:       call void @_ZN1SC1Ev(ptr{{.*}} %[[CURRENT]])
// LLVM:       %[[NEXT:.*]] = getelementptr inbounds %struct.S, ptr %[[CURRENT]], i64 1
// LLVM:       store ptr %[[NEXT]], ptr %[[ITER]]
// LLVM:       br label %[[COND]]
// LLVM:     [[EXIT]]:
// LLVM:       ret void

// OGCG:     define{{.*}} @_Z17multi_dimensionalv()
// OGCG:       %[[S:.*]] = alloca [3 x [5 x %struct.S]]
// OGCG:       %[[START:.*]] = getelementptr{{.*}} %struct.S{{.*}}
// OGCG:       %[[END:.*]] = getelementptr{{.*}} %struct.S{{.*}} i64 15
// OGCG:       br label %[[LOOP:.*]]
// OGCG:     [[LOOP]]:
// OGCG:       %[[CURRENT:.*]] = phi ptr [ %[[START]], %{{.*}} ], [ %[[NEXT:.*]], %[[LOOP]] ]
// OGCG:       call void @_ZN1SC1Ev(ptr{{.*}})
// OGCG:       %[[NEXT]] = getelementptr{{.*}} %struct.S{{.*}} i64 1
// OGCG:       %[[DONE:.*]] = icmp eq ptr %[[NEXT]], %[[END]]
// OGCG:       br i1 %[[DONE]], label %[[EXIT:.*]], label %[[LOOP]]
// OGCG:     [[EXIT]]:
// OGCG:       ret void

struct Temp {
  ~Temp();
};

struct CausesTemp {
  CausesTemp(Temp = Temp());
};

void TempInArray() {
  CausesTemp ct[42];
}

// CIR-BEFORE-LPP: cir.func {{.*}} @_Z11TempInArrayv()
// CIR-BEFORE-LPP:   %[[ARRAY:.*]] = cir.alloca "ct" {{.*}} init : !cir.ptr<!cir.array<!rec_CausesTemp x 42>>
// CIR-BEFORE-LPP:   %[[TMP:.*]] = cir.alloca "agg.tmp0" {{.*}} : !cir.ptr<!rec_Temp>
// CIR-BEFORE-LPP:   cir.array.ctor %[[ARRAY]] : !cir.ptr<!cir.array<!rec_CausesTemp x 42>> {
// CIR-BEFORE-LPP:    ^bb0(%[[ARG:.*]]: !cir.ptr<!rec_CausesTemp>):
// CIR-BEFORE-LPP:      cir.cleanup.scope {
// CIR-BEFORE-LPP:        %[[LOAD:.*]] = cir.load {{.*}} %[[TMP]] : !cir.ptr<!rec_Temp>, !rec_Temp
// CIR-BEFORE-LPP:        cir.call @_ZN10CausesTempC1E4Temp(%[[ARG]], %[[LOAD]])
// CIR-BEFORE-LPP:        cir.yield
// CIR-BEFORE-LPP:      } cleanup normal {
// CIR-BEFORE-LPP:        cir.call @_ZN4TempD1Ev(%[[TMP]]) nothrow
// CIR-BEFORE-LPP:        cir.yield
// CIR-BEFORE-LPP:      }
// CIR-BEFORE-LPP:    }
// CIR-BEFORE-LPP:   cir.return
// CIR-BEFORE-LPP: }

// CIR-LABEL: cir.func {{.*}} @_Z11TempInArrayv()
// CIR:        %[[TMP:.*]] = cir.alloca "agg.tmp0" {{.*}} : !cir.ptr<!rec_Temp>
// CIR:        cir.do {
// CIR-NEXT:     %[[CURRENT:.*]] = cir.load %[[ITER:.*]] : !cir.ptr<!cir.ptr<!rec_CausesTemp>>, !cir.ptr<!rec_CausesTemp>
// CIR-NEXT:     cir.cleanup.scope {
// CIR-NEXT:       cir.call @_ZN10CausesTempC1E4Temp(%[[CURRENT]], %[[TMP]]) : ({{.*}}, !cir.ptr<!rec_Temp> {llvm.align = 1 : i64, llvm.dereferenceable = 1 : i64, llvm.nofreeobj, llvm.noundef}) -> ()
// CIR-NEXT:       cir.yield
// CIR-NEXT:     } cleanup normal {
// CIR-NEXT:       cir.call @_ZN4TempD1Ev(%[[TMP]]) nothrow
// CIR-NEXT:       cir.yield
// CIR-NEXT:     }
// CIR-NEXT:     %[[CONST1:.*]] = cir.const #cir.int<1> : !u64i
// CIR-NEXT:     %[[NEXT:.*]] = cir.ptr_stride inbounds %[[CURRENT]], %[[CONST1]] : (!cir.ptr<!rec_CausesTemp>, !u64i) -> !cir.ptr<!rec_CausesTemp>
// CIR-NEXT:     cir.store %[[NEXT]], %[[ITER]] : !cir.ptr<!rec_CausesTemp>, !cir.ptr<!cir.ptr<!rec_CausesTemp>>
// CIR-NEXT:     cir.yield
// CIR-NEXT:   } while {
// CIR:        }

// LLVM-LABEL: define {{.*}}void @_Z11TempInArrayv()
// LLVM:       %[[TMP:.*]] = alloca %struct.Temp
// LLVM:       %[[ITER:.*]] = alloca ptr
// LLVM:       br label %[[DO_BR:.*]]
// LLVM:       [[DO_BR]]:
// LLVM:       %[[CURRENT:.*]] = load ptr, ptr %[[ITER]]
// LLVM:       br label %[[CONSTRUCT_BR:.*]]
// LLVM:       [[CONSTRUCT_BR]]:
// LLVM:       call void @_ZN10CausesTempC1E4Temp(ptr {{.*}}%[[CURRENT]], ptr nofreeobj noundef align 1 dereferenceable(1) %[[TMP]])
// LLVM:       br label %[[CLEANUP_BR:.*]]
// LLVM:       [[CLEANUP_BR]]:
// LLVM:       call void @_ZN4TempD1Ev({{.*}}[[TMP]])

// OGCG-LABEL: define {{.*}}void @_Z11TempInArrayv()
// OGCG:       %[[TMP:.*]] = alloca %struct.Temp
// OGCG:       br label %[[LOOP:.*]]
// OGCG:       [[LOOP]]:
// OGCG:       %[[CURRENT:.*]] = phi ptr
// OGCG:       call void @_ZN10CausesTempC1E4Temp(ptr {{.*}}%[[CURRENT]], ptr nofreeobj noundef align 1 dereferenceable(1) %[[TMP]])
// OGCG:       call void @_ZN4TempD1Ev({{.*}}[[TMP]])

struct Temp2 {
  Temp2();
  ~Temp2();
};

struct CausesTemp2 {
  CausesTemp2(Temp2 = Temp2());
  ~CausesTemp2();
};

void Temp2InArray() {
  CausesTemp2 ct2[42];
}

// CIR-BEFORE-LPP-LABEL: cir.func {{.*}} @_Z12Temp2InArrayv()
// CIR-BEFORE-LPP-NEXT:   %[[ARRAY:.*]] = cir.alloca "ct2" {{.*}} init : !cir.ptr<!cir.array<!rec_CausesTemp2 x 42>>
// CIR-BEFORE-LPP-NEXT:   %[[TMP:.*]] = cir.alloca "agg.tmp0" {{.*}} : !cir.ptr<!rec_Temp2>
// CIR-BEFORE-LPP-NEXT:   cir.array.ctor %[[ARRAY]] : !cir.ptr<!cir.array<!rec_CausesTemp2 x 42>> {
// CIR-BEFORE-LPP-NEXT:    ^bb0(%[[ARG:.*]]: !cir.ptr<!rec_CausesTemp2>):
// CIR-BEFORE-LPP-NEXT:      cir.call @_ZN5Temp2C1Ev(%[[TMP]])
// CIR-BEFORE-LPP-NEXT:      cir.cleanup.scope {
// CIR-BEFORE-LPP-NEXT:        %[[LOAD:.*]] = cir.load {{.*}} %[[TMP]] : !cir.ptr<!rec_Temp2>, !rec_Temp2
// CIR-BEFORE-LPP-NEXT:        cir.call @_ZN11CausesTemp2C1E5Temp2(%[[ARG]], %[[LOAD]])
// CIR-BEFORE-LPP-NEXT:        cir.yield
// CIR-BEFORE-LPP-NEXT:      } cleanup normal {
// CIR-BEFORE-LPP-NEXT:        cir.call @_ZN5Temp2D1Ev(%[[TMP]]) nothrow
// CIR-BEFORE-LPP-NEXT:        cir.yield
// CIR-BEFORE-LPP-NEXT:      }
// CIR-BEFORE-LPP-NEXT:    }
// CIR-BEFORE-LPP-NEXT:    cir.cleanup.scope {
// CIR-BEFORE-LPP-NEXT:      cir.yield
// CIR-BEFORE-LPP-NEXT:    } cleanup normal {
// CIR-BEFORE-LPP-NEXT:      cir.array.dtor %[[ARRAY]] : !cir.ptr<!cir.array<!rec_CausesTemp2 x 42>> {
// CIR-BEFORE-LPP-NEXT:      ^bb0(%[[ARG:.*]]: !cir.ptr<!rec_CausesTemp2>):
// CIR-BEFORE-LPP-NEXT:        cir.call @_ZN11CausesTemp2D1Ev(%[[ARG]]) nothrow : ({{.*}})
// CIR-BEFORE-LPP-NEXT:      }
// CIR-BEFORE-LPP-NEXT:      cir.yield
// CIR-BEFORE-LPP-NEXT:    }
// CIR-BEFORE-LPP-NEXT:   cir.return
// CIR-BEFORE-LPP-NEXT: }

// CIR-BEFORE-LPP: module @



// CIR-LABEL: cir.func {{.*}} @_Z12Temp2InArrayv()
// CIR:        %[[TMP:.*]] = cir.alloca "agg.tmp0" {{.*}} : !cir.ptr<!rec_Temp2>
// CIR:        cir.do {
// CIR-NEXT:     %[[CURRENT:.*]] = cir.load %[[ITER:.*]] : !cir.ptr<!cir.ptr<!rec_CausesTemp2>>, !cir.ptr<!rec_CausesTemp2>
// CIR-NEXT:     cir.call @_ZN5Temp2C1Ev(%[[TMP]])
// CIR-NEXT:     cir.cleanup.scope {
// CIR-NEXT:         cir.call @_ZN11CausesTemp2C1E5Temp2(%[[CURRENT]], %[[TMP]]) : ({{.*}}, !cir.ptr<!rec_Temp2> {llvm.align = 1 : i64, llvm.dereferenceable = 1 : i64, llvm.nofreeobj, llvm.noundef}) -> ()
// CIR-NEXT:         cir.yield
// CIR-NEXT:       } cleanup normal {
// CIR-NEXT:         cir.call @_ZN5Temp2D1Ev(%[[TMP]]) nothrow
// CIR-NEXT:         cir.yield
// CIR-NEXT:     }
// CIR-NEXT:     %[[CONST1:.*]] = cir.const #cir.int<1> : !u64i
// CIR-NEXT:     %[[NEXT:.*]] = cir.ptr_stride inbounds %[[CURRENT]], %[[CONST1]] : (!cir.ptr<!rec_CausesTemp2>, !u64i) -> !cir.ptr<!rec_CausesTemp2>
// CIR-NEXT:     cir.store %[[NEXT]], %[[ITER]] : !cir.ptr<!rec_CausesTemp2>, !cir.ptr<!cir.ptr<!rec_CausesTemp2>>
// CIR-NEXT:     cir.yield
// CIR-NEXT:   } while {
// CIR:        }
// Array dtor:
// CIR-NEXT:   cir.cleanup.scope {
// CIR-NEXT:     cir.yield
// CIR-NEXT:   } cleanup normal {
// CIR:         %[[IDX:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_CausesTemp2>>
// CIR:         cir.do {
// CIR-NEXT:       %[[LOAD_IDX:.*]] = cir.load %[[IDX]] : !cir.ptr<!cir.ptr<!rec_CausesTemp2>>, !cir.ptr<!rec_CausesTemp2>
// CIR-NEXT:       %[[NEG_1:.*]] = cir.const #cir.int<-1> : !s64i
// CIR-NEXT:       %[[STRIDE:.*]] = cir.ptr_stride inbounds %[[LOAD_IDX]], %[[NEG_1]]
// CIR:            cir.call @_ZN11CausesTemp2D1Ev(%[[STRIDE]]) nothrow 
// CIR-NEXT:       cir.yield
// CIR-NEXT:     } while {
// CIR:          }


// LLVM-LABEL: define {{.*}}void @_Z12Temp2InArrayv()
// LLVM:       %[[TMP:.*]] = alloca %struct.Temp2
// LLVM:       %[[DTOR_ITR:.*]] = alloca ptr
// LLVM:       %[[ITER:.*]] = alloca ptr
// LLVM:       br label %[[DO_BR:.*]]
// LLVM:       [[DO_BR]]:
// LLVM:       %[[CURRENT:.*]] = load ptr, ptr %[[ITER]]
// LLVM:       call void @_ZN5Temp2C1Ev({{.*}}%[[TMP]])
// LLVM:       br label %[[CONSTRUCT_BR:.*]]
// LLVM:       [[CONSTRUCT_BR]]:
// LLVM:       call void @_ZN11CausesTemp2C1E5Temp2(ptr {{.*}}%[[CURRENT]], ptr nofreeobj noundef align 1 dereferenceable(1) %[[TMP]])
// LLVM:       br label %[[CLEANUP_BR:.*]]
// LLVM:       [[CLEANUP_BR]]:
// LLVM:       call void @_ZN5Temp2D1Ev({{.*}}[[TMP]])
// LLVM:       %[[DTOR_ELT:.*]] = getelementptr inbounds %struct.CausesTemp2, ptr %{{.*}}, i64 -1
// LLVM:       call void @_ZN11CausesTemp2D1Ev(ptr {{.*}}%[[DTOR_ELT]])

// OGCG-LABEL: define {{.*}}void @_Z12Temp2InArrayv()
// OGCG:       %[[TMP:.*]] = alloca %struct.Temp
// OGCG:       br label %[[LOOP:.*]]
// OGCG:       [[LOOP]]:
// OGCG:       %[[CURRENT:.*]] = phi ptr
// OGCG:       call void @_ZN5Temp2C1Ev(ptr {{.*}}%[[TMP]])
// OGCG-NEXT:  call void @_ZN11CausesTemp2C1E5Temp2(ptr {{.*}}%[[CURRENT]], ptr nofreeobj noundef align 1 dereferenceable(1) %[[TMP]])
// OGCG-NEXT:  call void @_ZN5Temp2D1Ev({{.*}}[[TMP]])
// OGCG:       %[[DTOR_ELT:.*]] = getelementptr inbounds %struct.CausesTemp2, ptr %{{.*}}, i64 -1
// OGCG-NEXT:  call void @_ZN11CausesTemp2D1Ev(ptr {{.*}}%[[DTOR_ELT]])

// Constructor default arguments are destroyed before the next array element.
// Filler and capture-copy loops have the same boundary. Lifetime-extended
// temporaries retain their enclosing cleanup ownership.

struct ArgTemp {
  ArgTemp(int);
  ~ArgTemp();
};

extern "C" bool flag();
extern "C" int g(const ArgTemp &);
extern "C" void use(int);

struct E {
  E(const ArgTemp & = ArgTemp(1));
  ~E();
};

struct F {
  F(int = flag() ? g(ArgTemp(2)) : 0);
  ~F();
};

extern "C" int take(F *);

// TEMP-LABEL: cir.func {{.*}} @new_in_conditional(
// TEMP: %[[TMP:.*]] = cir.alloca "ref.tmp0"
// TEMP: %[[FLAG:.*]] = cir.alloca "cleanup.cond"
// TEMP: cir.ternary(
// TEMP: cir.do {
// TEMP: cir.call @flag()
// TEMP: %[[FALSE:.*]] = cir.const #false
// TEMP-NEXT: cir.store %[[FALSE]], %[[FLAG]]
// TEMP: cir.ternary(
// TEMP: cir.call @_ZN7ArgTempC1Ei(%[[TMP]],
// TEMP-NEXT: %[[TRUE:.*]] = cir.const #true
// TEMP-NEXT: cir.store %[[TRUE]], %[[FLAG]]
// TEMP: cir.call @_ZN1FC1Ei(
// TEMP-NOEH: } cleanup normal {
// TEMP-EH: } cleanup all {
// TEMP: %[[LIVE:.*]] = cir.load {{.*}} %[[FLAG]]
// TEMP-NEXT: cir.if %[[LIVE]] {
// TEMP-NEXT: cir.call @_ZN7ArgTempD1Ev(%[[TMP]])
// TEMP: } while {
// TEMP: cir.call @take(
// TEMP: cir.call @use(

// TEMP-IR-LABEL: define {{.*}} void @new_in_conditional(
// TEMP-IR: call void @_ZN7ArgTempC1Ei(ptr {{.*}} %[[TMP:[^,]+]], i32 {{.*}} 2)
// TEMP-IR: call void @_ZN1FC1Ei(
// TEMP-IR: call void @_ZN7ArgTempD1Ev(ptr {{.*}} %[[TMP]])
// TEMP-IR: call i32 @take(
// TEMP-IR: call void @use(

extern "C" void new_in_conditional(bool b) { use(b ? take(new F[2]) : 0); }

struct E3 {
  E e[3];
};

extern "C" int take3(const E3 &);

// TEMP-LABEL: cir.func {{.*}} @filler_in_conditional(
// TEMP: %[[EXPLICIT:.*]] = cir.alloca "ref.tmp1"
// TEMP: cir.ternary(
// TEMP: cir.call @_ZN7ArgTempC1Ei(%[[EXPLICIT]],
// TEMP: cir.do {
// TEMP: cir.call @_ZN7ArgTempC1Ei(%[[TMP:[^,]+]],
// TEMP: cir.cleanup.scope {
// TEMP: cir.call @_ZN1EC1ERK7ArgTemp(
// TEMP-NOEH: } cleanup normal {
// TEMP-EH: } cleanup all {
// TEMP-NEXT: cir.call @_ZN7ArgTempD1Ev(%[[TMP]])
// TEMP: } while {
// TEMP: cir.call @take3(
// TEMP: cir.call @use(
// TEMP: cir.call @_ZN2E3D1Ev(
// TEMP: cir.call @_ZN7ArgTempD1Ev(%[[EXPLICIT]])

// TEMP-IR-LABEL: define {{.*}} void @filler_in_conditional(
// TEMP-IR: call void @_ZN7ArgTempC1Ei(ptr {{.*}} %[[EXPLICIT:[^,]+]], i32 {{.*}} 5)
// TEMP-IR: call void @_ZN7ArgTempC1Ei(ptr {{.*}} %[[TMP:[^,]+]], i32 {{.*}} 1)
// TEMP-IR: call void @_ZN1EC1ERK7ArgTemp(
// TEMP-IR: call void @_ZN7ArgTempD1Ev(ptr {{.*}} %[[TMP]])
// TEMP-IR: call i32 @take3(
// TEMP-IR: call void @use(
// TEMP-IR: call void @_ZN2E3D1Ev(
// TEMP-IR: call void @_ZN7ArgTempD1Ev(ptr {{.*}} %[[EXPLICIT]])

extern "C" void filler_in_conditional(bool b) { use(b ? take3(E3{{E(ArgTemp(5))}}) : 0); }

struct C {
  C();
  C(const C &, const ArgTemp & = ArgTemp(3));
  ~C();
};

// TEMP-LABEL: cir.func {{.*}} @capture(
// TEMP: %[[TMP:.*]] = cir.alloca "ref.tmp0"
// TEMP: cir.do {
// TEMP: cir.call @_ZN7ArgTempC1Ei(%[[TMP]],
// TEMP: cir.cleanup.scope {
// TEMP: cir.call @_ZN1CC1ERKS_RK7ArgTemp(
// TEMP-NOEH: } cleanup normal {
// TEMP-EH: } cleanup all {
// TEMP-NEXT: cir.call @_ZN7ArgTempD1Ev(%[[TMP]])
// TEMP: } while {

// TEMP-IR-LABEL: define {{.*}} void @capture(
// TEMP-IR: call void @_ZN7ArgTempC1Ei(ptr {{.*}} %[[TMP:.*]], i32 {{.*}} 3)
// TEMP-IR: call void @_ZN1CC1ERKS_RK7ArgTemp(
// TEMP-IR: call void @_ZN7ArgTempD1Ev(ptr {{.*}} %[[TMP]])

extern "C" void capture() {
  C arr[2];
  (void)[arr] {};
}

struct R {
  const ArgTemp &s = ArgTemp(4);
  int x;
};

extern "C" void use_r(R *);

// TEMP-LABEL: cir.func {{.*}} @extended_member_filler(
// TEMP: %[[TMP:.*]] = cir.alloca "ref.tmp0"
// TEMP: cir.do {
// TEMP: cir.call @_ZN7ArgTempC1Ei(%[[TMP]],
// TEMP: } while {
// TEMP: cir.call @use_r(
// TEMP-NOEH: } cleanup normal {
// TEMP-EH: } cleanup all {
// TEMP-NEXT: cir.call @_ZN7ArgTempD1Ev(%[[TMP]])

// TEMP-LLVM-LABEL: define {{.*}} void @extended_member_filler(
// TEMP-LLVM: call void @_ZN7ArgTempC1Ei(ptr {{.*}} %[[TMP:.*]], i32 {{.*}} 4)
// TEMP-LLVM-NOT: call void @_ZN7ArgTempD1Ev
// TEMP-LLVM: call void @use_r(
// TEMP-LLVM: call void @_ZN7ArgTempD1Ev(ptr {{.*}} %[[TMP]])

extern "C" void extended_member_filler() {
  R a[2] = {};
  use_r(a);
}

struct Range {
  int *begin();
  int *end();
};

extern "C" Range take_range(E *);

// TEMP-LABEL: cir.func {{.*}} @extended_default_arg(
// TEMP: %[[TMP:.*]] = cir.alloca "ref.tmp1"
// TEMP: cir.do {
// TEMP: cir.call @_ZN7ArgTempC1Ei(%[[TMP]],
// TEMP: cir.call @_ZN1EC1ERK7ArgTemp(
// TEMP: } while {
// TEMP: cir.call @take_range(
// TEMP: cir.for : cond {
// TEMP: cir.call @use(
// TEMP: } step {
// TEMP-NOEH: } cleanup normal {
// TEMP-EH: } cleanup all {
// TEMP-NEXT: cir.call @_ZN7ArgTempD1Ev(%[[TMP]])

// TEMP-LLVM-LABEL: define {{.*}} void @extended_default_arg(
// TEMP-LLVM: call void @_ZN7ArgTempC1Ei(ptr {{.*}} %[[TMP:.*]], i32 {{.*}} 1)
// TEMP-LLVM: call void @take_range(
// TEMP-LLVM-NOT: call void @_ZN7ArgTempD1Ev
// TEMP-LLVM: call void @use(
// TEMP-LLVM: call void @_ZN7ArgTempD1Ev(ptr {{.*}} %[[TMP]])

extern "C" void extended_default_arg() {
  for (int i : take_range(new E[2]))
    use(i);
}
