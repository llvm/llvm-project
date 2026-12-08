// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -fexceptions -fcxx-exceptions -emit-cir -mmlir --mlir-print-ir-before=cir-lowering-prepare %s -o %t.cir  2> %t-before-lp.cir
// RUN: FileCheck --input-file=%t-before-lp.cir %s -check-prefix=CIR-BEFORE-LPP
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fexceptions -fcxx-exceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fexceptions -fcxx-exceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

struct S {
    S();
    ~S();
};

void test_partial_array_cleanup() {
    S s[4];
}

// CIR-BEFORE-LPP:     cir.func {{.*}} @_Z26test_partial_array_cleanupv()
// CIR-BEFORE-LPP:       %[[ARRAY:.*]] = cir.alloca "s" {{.*}} init : !cir.ptr<!cir.array<!rec_S x 4>>
// CIR-BEFORE-LPP:       cir.array.ctor %[[ARRAY]] : !cir.ptr<!cir.array<!rec_S x 4>> {
// CIR-BEFORE-LPP:       ^bb0(%[[CTOR_ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:         cir.call @_ZN1SC1Ev(%[[CTOR_ARG]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:       } partial_dtor {
// CIR-BEFORE-LPP:       ^bb0(%[[DTOR_ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:         cir.call @_ZN1SD1Ev(%[[DTOR_ARG]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:       }

// CIR:     cir.func {{.*}} @_Z26test_partial_array_cleanupv()
// CIR:       %[[ARRAY:.*]] = cir.alloca "s" {{.*}} init : !cir.ptr<!cir.array<!rec_S x 4>>
// CIR:       %[[CONST4:.*]] = cir.const #cir.int<4> : !u64i
// CIR:       %[[BEGIN:.*]] = cir.cast array_to_ptrdecay %[[ARRAY]] : !cir.ptr<!cir.array<!rec_S x 4>> -> !cir.ptr<!rec_S>
// CIR:       %[[END:.*]] = cir.ptr_stride inbounds %[[BEGIN]], %[[CONST4]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:       %[[ITER:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR:       cir.store %[[BEGIN]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:       cir.cleanup.scope {
// CIR:         cir.do {
// CIR:           %[[CUR:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:           cir.call @_ZN1SC1Ev(%[[CUR]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR:           %[[CONST1:.*]] = cir.const #cir.int<1> : !u64i
// CIR:           %[[NEXT:.*]] = cir.ptr_stride inbounds %[[CUR]], %[[CONST1]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:           cir.store %[[NEXT]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:           cir.yield
// CIR:         } while {
// CIR:           %[[CUR2:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:           %[[CMP:.*]] = cir.cmp ne %[[CUR2]], %[[END]] : !cir.ptr<!rec_S>
// CIR:           cir.condition(%[[CMP]])
// CIR:         }
// CIR:         cir.yield
// CIR:       } cleanup eh {
// CIR:         %[[CUR3:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:         %[[NE:.*]] = cir.cmp ne %[[CUR3]], %[[BEGIN]] : !cir.ptr<!rec_S>
// CIR:         cir.if %[[NE]] {
// CIR:           cir.do {
// CIR:             %[[EL:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:             %[[NEG1:.*]] = cir.const #cir.int<-1> : !s64i
// CIR:             %[[PREV:.*]] = cir.ptr_stride inbounds %[[EL]], %[[NEG1]] : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR:             cir.store %[[PREV]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:             cir.call @_ZN1SD1Ev(%[[PREV]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR:             cir.yield
// CIR:           } while {
// CIR:             %[[EL2:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:             %[[NE2:.*]] = cir.cmp ne %[[EL2]], %[[BEGIN]] : !cir.ptr<!rec_S>
// CIR:             cir.condition(%[[NE2]])
// CIR:           }
// CIR:         }
// CIR:         cir.yield
// CIR:       }

// LLVM:     define dso_local void @_Z26test_partial_array_cleanupv()
// LLVM:       %[[ARRAY:.*]] = alloca [4 x %struct.S]
// LLVM:       %[[BEGIN:.*]] = getelementptr %struct.S, ptr %[[ARRAY]], i32 0
// LLVM:       %[[END:.*]] = getelementptr inbounds %struct.S, ptr %[[BEGIN]], i64 4
// LLVM:       %[[ITER:.*]] = alloca ptr
// LLVM:       store ptr %[[BEGIN]], ptr %[[ITER]]
//
//            --- ctor loop condition ---
// LLVM:     [[CLEANUP_SCOPE:.*]]:
// LLVM:       br label %[[CTOR_LOOP_COND:.*]]
//
// LLVM:     [[CTOR_LOOP_COND:]]:
// LLVM:       %[[COND_CUR:.*]] = load ptr, ptr %[[ITER]]
// LLVM:       %[[CTOR_DONE:.*]] = icmp ne ptr %[[COND_CUR]], %[[END]]
// LLVM:       br i1 %[[CTOR_DONE]], label %[[CTOR_BODY:.*]], label %[[CTOR_EXIT:.*]]
//
//            --- ctor loop body ---
// LLVM:     [[CTOR_BODY]]:
// LLVM:       %[[CUR:.*]] = load ptr, ptr %[[ITER]]
// LLVM:       invoke void @_ZN1SC1Ev(ptr{{.*}} %[[CUR]])
// LLVM:         to label %[[CTOR_CONT:.*]] unwind label %[[LPAD:.*]]
//
// LLVM:     [[CTOR_CONT]]:
// LLVM:       %[[NEXT:.*]] = getelementptr inbounds %struct.S, ptr %[[CUR]], i64 1
// LLVM:       store ptr %[[NEXT]], ptr %[[ITER]]
// LLVM:       br label %[[CTOR_LOOP_COND]]
//
//            --- landing pad + cleanup guard ---
// LLVM:     [[LPAD]]:
// LLVM:       landingpad { ptr, i32 }
// LLVM:         cleanup
// LLVM:       %[[PAD_CUR:.*]] = load ptr, ptr %[[ITER]]
// LLVM:       %[[GUARD:.*]] = icmp ne ptr %[[PAD_CUR]], %[[BEGIN]]
// LLVM:       br i1 %[[GUARD]], label %[[DTOR_ENTRY:.*]], label %[[EH_RESUME:.*]]
//
//            --- partial dtor do-while entry ---
// LLVM:     [[DTOR_ENTRY]]:
// LLVM:       br label %[[DTOR_BODY:.*]]
//
//            --- partial dtor loop condition (back-edge) ---
// LLVM:     [[DTOR_LOOP_COND:.*]]:
// LLVM:       %[[DTOR_CUR:.*]] = load ptr, ptr %[[ITER]]
// LLVM:       %[[DTOR_CONT:.*]] = icmp ne ptr %[[DTOR_CUR]], %[[BEGIN]]
// LLVM:       br i1 %[[DTOR_CONT]], label %[[DTOR_BODY]], label %[[DTOR_DONE:.*]]
//
//            --- partial dtor loop body ---
// LLVM:     [[DTOR_BODY]]:
// LLVM:       %[[DCUR:.*]] = load ptr, ptr %[[ITER]]
// LLVM:       %[[PREV:.*]] = getelementptr inbounds %struct.S, ptr %[[DCUR]], i64 -1
// LLVM:       store ptr %[[PREV]], ptr %[[ITER]]
// LLVM:       call void @_ZN1SD1Ev(ptr{{.*}} %[[PREV]])
// LLVM:       br label %[[DTOR_LOOP_COND]]
//
// LLVM:     [[DTOR_DONE]]:
// LLVM:       br label %[[EH_RESUME]]
//
// LLVM:     [[EH_RESUME]]:
// LLVM:       resume { ptr, i32 }

// OGCG:     define dso_local void @_Z26test_partial_array_cleanupv()
// OGCG:     [[ENTRY:.*]]:
// OGCG:       %[[ARRAY:.*]] = alloca [4 x %struct.S]
// OGCG:       %[[BEGIN:.*]] = getelementptr inbounds [4 x %struct.S], ptr %[[ARRAY]], i32 0, i32 0
// OGCG:       %[[END:.*]] = getelementptr inbounds %struct.S, ptr %[[BEGIN]], i64 4
//
//            --- ctor loop ---
// OGCG:     [[CTOR_BODY:.*]]:
// OGCG:       %[[CUR:.*]] = phi ptr [ %[[BEGIN]], %[[ENTRY]] ], [ %[[NEXT:.*]], %[[CONT:.*]] ]
// OGCG:       invoke void @_ZN1SC1Ev(ptr{{.*}})
// OGCG:         to label %[[CONT]] unwind label %[[LPAD:.*]]
//
// OGCG:     [[CONT]]:
// OGCG:       %[[NEXT]] = getelementptr inbounds %struct.S, ptr %[[CUR]], i64 1
// OGCG:       %[[DONE:.*]] = icmp eq ptr %[[NEXT]], %[[END]]
// OGCG:       br i1 %[[DONE]], label %[[CTOR_EXIT:.*]], label %[[CTOR_BODY:.*]]
//
//            --- landing pad + cleanup guard ---
// OGCG:     [[LPAD]]:
// OGCG:       landingpad { ptr, i32 }
// OGCG:         cleanup
// OGCG:       %[[ISEMPTY:.*]] = icmp eq ptr %[[BEGIN]], %[[CUR]]
// OGCG:       br i1 %[[ISEMPTY]], label %[[EH_RESUME:.*]], label %[[DTOR_LOOP:.*]]
//
//            --- partial dtor loop ---
// OGCG:     [[DTOR_LOOP]]:
// OGCG:       %[[PAST:.*]] = phi ptr [ %[[CUR]], %[[LPAD]] ], [ %[[PREV:.*]], %[[DTOR_LOOP]] ]
// OGCG:       %[[PREV]] = getelementptr inbounds %struct.S, ptr %[[PAST]], i64 -1
// OGCG:       call void @_ZN1SD1Ev(ptr{{.*}} %[[PREV]])
// OGCG:       %[[DDONE:.*]] = icmp eq ptr %[[PREV]], %[[BEGIN]]
// OGCG:       br i1 %[[DDONE]], label %[[EH_RESUME]], label %[[DTOR_LOOP]]
//
// OGCG:     [[EH_RESUME]]:
// OGCG:       resume { ptr, i32 }

void test_variable_size_partial_array_cleanup(int n) {
    S s[n];
}

// CIR-BEFORE-LPP:     cir.func {{.*}} @_Z40test_variable_size_partial_array_cleanupi
// CIR-BEFORE-LPP:       %[[N_ADDR:.*]] = cir.alloca "n" {{.*}} init : !cir.ptr<!s32i>
// CIR-BEFORE-LPP:       %[[N_VAL:.*]] = cir.load {{.*}} %[[N_ADDR]] : !cir.ptr<!s32i>, !s32i
// CIR-BEFORE-LPP:       %[[N:.*]] = cir.cast integral %[[N_VAL]] : !s32i -> !u64i
// CIR-BEFORE-LPP:       cir.stacksave
// CIR-BEFORE-LPP:       cir.cleanup.scope {
// CIR-BEFORE-LPP:         %[[VLA:.*]] = cir.alloca "s" {{.*}} init size(%[[N]]) : !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:         cir.array.ctor %[[VLA]], %[[N]] : !cir.ptr<!rec_S>, !u64i {
// CIR-BEFORE-LPP:         ^bb0(%[[CTOR_ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:           cir.call @_ZN1SC1Ev(%[[CTOR_ARG]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:         } partial_dtor {
// CIR-BEFORE-LPP:         ^bb0(%[[DTOR_ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:           cir.call @_ZN1SD1Ev(%[[DTOR_ARG]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:         }
// CIR-BEFORE-LPP:         cir.cleanup.scope {
// CIR-BEFORE-LPP:           cir.yield
// CIR-BEFORE-LPP:         } cleanup all {
// CIR-BEFORE-LPP:           cir.array.dtor %[[VLA]], %[[N]] : !cir.ptr<!rec_S>, !u64i {
// CIR-BEFORE-LPP:           ^bb0(%[[DTOR_ARG2:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:             cir.call @_ZN1SD1Ev(%[[DTOR_ARG2]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:           }
// CIR-BEFORE-LPP:       } cleanup normal {
// CIR-BEFORE-LPP:         cir.stackrestore
// CIR-BEFORE-LPP:       }

// CIR:     cir.func {{.*}} @_Z40test_variable_size_partial_array_cleanupi
// CIR:       %[[N_ADDR:.*]] = cir.alloca "n" {{.*}} init : !cir.ptr<!s32i>
// CIR:       %[[SAVED_STACK:.*]] = cir.alloca "saved_stack" {{.*}} : !cir.ptr<!cir.ptr<!u8i>>
// CIR:       %[[N_VAL:.*]] = cir.load {{.*}} %[[N_ADDR]] : !cir.ptr<!s32i>, !s32i
// CIR:       %[[N:.*]] = cir.cast integral %[[N_VAL]] : !s32i -> !u64i
// CIR:       %[[STACK:.*]] = cir.stacksave : !cir.ptr<!u8i>
// CIR:       cir.store {{.*}} %[[STACK]], %[[SAVED_STACK]] : !cir.ptr<!u8i>, !cir.ptr<!cir.ptr<!u8i>>
// CIR:       cir.cleanup.scope {
// CIR:         %[[BEGIN:.*]] = cir.alloca "s" {{.*}} init size(%[[N]]) : !cir.ptr<!rec_S>
// CIR:         %[[END:.*]] = cir.ptr_stride inbounds %[[BEGIN]], %[[N]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:         %[[ZERO:.*]] = cir.const #cir.int<0> : !u64i
// CIR:         %[[IS_NONZERO:.*]] = cir.cmp ne %[[N]], %[[ZERO]] : !u64i
// CIR:         cir.if %[[IS_NONZERO]] {
// CIR:           %[[ITER:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR:           cir.store %[[BEGIN]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:           cir.cleanup.scope {
// CIR:             cir.do {
// CIR:               %[[CUR:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:               cir.call @_ZN1SC1Ev(%[[CUR]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR:               %[[CONST1:.*]] = cir.const #cir.int<1> : !u64i
// CIR:               %[[NEXT:.*]] = cir.ptr_stride inbounds %[[CUR]], %[[CONST1]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:               cir.store %[[NEXT]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:               cir.yield
// CIR:             } while {
// CIR:               %[[CUR2:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:               %[[CMP:.*]] = cir.cmp ne %[[CUR2]], %[[END]] : !cir.ptr<!rec_S>
// CIR:               cir.condition(%[[CMP]])
// CIR:             }
// CIR:             cir.yield
// CIR:           } cleanup eh {
// CIR:             %[[CUR3:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:             %[[NE:.*]] = cir.cmp ne %[[CUR3]], %[[BEGIN]] : !cir.ptr<!rec_S>
// CIR:             cir.if %[[NE]] {
// CIR:               cir.do {
// CIR:                 %[[EL:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:                 %[[NEG1:.*]] = cir.const #cir.int<-1> : !s64i
// CIR:                 %[[PREV:.*]] = cir.ptr_stride inbounds %[[EL]], %[[NEG1]] : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR:                 cir.store %[[PREV]], %[[ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:                 cir.call @_ZN1SD1Ev(%[[PREV]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR:                 cir.yield
// CIR:               } while {
// CIR:                 %[[EL2:.*]] = cir.load %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:                 %[[NE2:.*]] = cir.cmp ne %[[EL2]], %[[BEGIN]] : !cir.ptr<!rec_S>
// CIR:                 cir.condition(%[[NE2]])
// CIR:               }
// CIR:             }
// CIR:             cir.yield
// CIR:           }
// CIR:         }
//
//              --- normal dtor ---
// CIR:         } cleanup all {
// CIR:           %[[LAST:.*]] = cir.ptr_stride inbounds %[[BEGIN]], %[[N]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:           %[[DTOR_NE:.*]] = cir.cmp ne %[[LAST]], %[[BEGIN]] : !cir.ptr<!rec_S>
// CIR:           cir.if %[[DTOR_NE]] {
// CIR:             %[[DTOR_ITER:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR:             cir.store %[[LAST]], %[[DTOR_ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:             cir.do {
// CIR:               %[[DTOR_CUR:.*]] = cir.load %[[DTOR_ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:               %[[DTOR_NEG1:.*]] = cir.const #cir.int<-1> : !s64i
// CIR:               %[[DTOR_PREV:.*]] = cir.ptr_stride inbounds %[[DTOR_CUR]], %[[DTOR_NEG1]] : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR:               cir.store %[[DTOR_PREV]], %[[DTOR_ITER]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:               cir.call @_ZN1SD1Ev(%[[DTOR_PREV]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR:               cir.yield
// CIR:             } while {
// CIR:               %[[DTOR_CUR2:.*]] = cir.load %[[DTOR_ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:               %[[DTOR_NE2:.*]] = cir.cmp ne %[[DTOR_CUR2]], %[[BEGIN]] : !cir.ptr<!rec_S>
// CIR:               cir.condition(%[[DTOR_NE2]])
// CIR:             }
// CIR:           }
// CIR:           cir.yield
// CIR:         }
// CIR:         cir.yield
// CIR:       } cleanup normal {
// CIR:         cir.stackrestore {{.*}} : !cir.ptr<!u8i>
// CIR:         cir.yield
// CIR:       }

// LLVM:     define dso_local void @_Z40test_variable_size_partial_array_cleanupi
// LLVM:       %[[N_I32:.*]] = load i32, ptr %{{.*}}
// LLVM:       %[[N:.*]] = sext i32 %[[N_I32]] to i64
// LLVM:       call ptr @llvm.stacksave.p0()
//
//            --- VLA alloca + zero check ---
// LLVM:       %[[BEGIN:.*]] = alloca %struct.S, i64 %[[N]]
// LLVM:       %[[END:.*]] = getelementptr inbounds %struct.S, ptr %[[BEGIN]], i64 %[[N]]
// LLVM:       %[[IS_NONZERO:.*]] = icmp ne i64 %[[N]], 0
// LLVM:       br i1 %[[IS_NONZERO]], label %[[CTOR_SETUP:.*]], label %[[AFTER_CTOR:.*]]
//
//            --- ctor init ---
// LLVM:     [[CTOR_SETUP]]:
// LLVM:       store ptr %[[BEGIN]], ptr %[[CTOR_ITER:.*]]
// LLVM:       br label %[[CTOR_ENTRY:.*]]
//
// LLVM:     [[CTOR_ENTRY]]:
// LLVM:       br label %[[CTOR_BODY:.*]]
//
//            --- ctor loop condition (back-edge) ---
// LLVM:     [[CTOR_LOOP_COND:.*]]:
// LLVM:       %[[COND_CUR:.*]] = load ptr, ptr %[[CTOR_ITER]]
// LLVM:       %[[CTOR_DONE:.*]] = icmp ne ptr %[[COND_CUR]], %[[END]]
// LLVM:       br i1 %[[CTOR_DONE]], label %[[CTOR_BODY]], label %[[CTOR_JOIN:.*]]
//
//            --- ctor loop body ---
// LLVM:     [[CTOR_BODY]]:
// LLVM:       %[[CUR:.*]] = load ptr, ptr %[[CTOR_ITER]]
// LLVM:       invoke void @_ZN1SC1Ev(ptr{{.*}} %[[CUR]])
// LLVM:         to label %[[CTOR_CONT:.*]] unwind label %[[LPAD:.*]]
//
// LLVM:     [[CTOR_CONT]]:
// LLVM:       %[[NEXT:.*]] = getelementptr inbounds %struct.S, ptr %[[CUR]], i64 1
// LLVM:       store ptr %[[NEXT]], ptr %[[CTOR_ITER]]
// LLVM:       br label %[[CTOR_LOOP_COND]]
//
//            --- landing pad + cleanup guard ---
// LLVM:     [[LPAD]]:
// LLVM:       landingpad { ptr, i32 }
// LLVM:         cleanup
// LLVM:       %[[PAD_CUR:.*]] = load ptr, ptr %[[CTOR_ITER]]
// LLVM:       %[[GUARD:.*]] = icmp ne ptr %[[PAD_CUR]], %[[BEGIN]]
// LLVM:       br i1 %[[GUARD]], label %[[PDTOR_ENTRY:.*]], label %[[EH_RESUME:.*]]
//
//            --- partial dtor do-while entry ---
// LLVM:     [[PDTOR_ENTRY]]:
// LLVM:       br label %[[PDTOR_BODY:.*]]
//
//            --- partial dtor loop condition (back-edge) ---
// LLVM:     [[PDTOR_LOOP_COND:.*]]:
// LLVM:       %[[PDTOR_CUR:.*]] = load ptr, ptr %[[CTOR_ITER]]
// LLVM:       %[[PDTOR_CONT:.*]] = icmp ne ptr %[[PDTOR_CUR]], %[[BEGIN]]
// LLVM:       br i1 %[[PDTOR_CONT]], label %[[PDTOR_BODY]], label %[[PDTOR_DONE:.*]]
//
//            --- partial dtor loop body ---
// LLVM:     [[PDTOR_BODY]]:
// LLVM:       %[[PDCUR:.*]] = load ptr, ptr %[[CTOR_ITER]]
// LLVM:       %[[PPREV:.*]] = getelementptr inbounds %struct.S, ptr %[[PDCUR]], i64 -1
// LLVM:       store ptr %[[PPREV]], ptr %[[CTOR_ITER]]
// LLVM:       call void @_ZN1SD1Ev(ptr{{.*}} %[[PPREV]])
// LLVM:       br label %[[PDTOR_LOOP_COND]]
//
// LLVM:     [[PDTOR_DONE]]:
// LLVM:       br label %[[EH_RESUME]]
//
// LLVM:     [[EH_RESUME]]:
// LLVM:       resume { ptr, i32 }
//
//            --- ctor done join ---
// LLVM:     [[CTOR_JOIN]]:
// LLVM:       br label %[[AFTER_CTOR]]
//
//            --- normal dtor setup ---
// LLVM:     [[AFTER_CTOR]]:
// LLVM:       %[[LAST:.*]] = getelementptr inbounds %struct.S, ptr %[[BEGIN]], i64 %[[N]]
// LLVM:       %[[DTOR_NE:.*]] = icmp ne ptr %[[LAST]], %[[BEGIN]]
// LLVM:       br i1 %[[DTOR_NE]], label %[[NDTOR_ENTRY:.*]], label %[[NDTOR_DONE:.*]]
//
// LLVM:     [[NDTOR_ENTRY]]:
// LLVM:       store ptr %[[LAST]], ptr %[[DTOR_ITER:.*]]
// LLVM:       br label %[[NDTOR_BODY:.*]]
//
//            --- normal dtor loop condition (back-edge) ---
// LLVM:     [[NDTOR_LOOP_COND:.*]]:
// LLVM:       %[[NDCUR_CHECK:.*]] = load ptr, ptr %[[DTOR_ITER]]
// LLVM:       %[[NDTOR_CONT:.*]] = icmp ne ptr %[[NDCUR_CHECK]], %[[BEGIN]]
// LLVM:       br i1 %[[NDTOR_CONT]], label %[[NDTOR_BODY]], label %[[NDTOR_EXIT:.*]]
//
//            --- normal dtor loop body ---
// LLVM:     [[NDTOR_BODY]]:
// LLVM:       %[[NDCUR:.*]] = load ptr, ptr %[[DTOR_ITER]]
// LLVM:       %[[NDPREV:.*]] = getelementptr inbounds %struct.S, ptr %[[NDCUR]], i64 -1
// LLVM:       store ptr %[[NDPREV]], ptr %[[DTOR_ITER]]
// LLVM:       call void @_ZN1SD1Ev(ptr{{.*}} %[[NDPREV]])
// LLVM:       br label %[[NDTOR_LOOP_COND]]
//
// LLVM:     [[NDTOR_EXIT]]:
// LLVM:       br label %[[NDTOR_DONE]]
//
// LLVM:     [[NDTOR_DONE]]:
// LLVM:       call void @llvm.stackrestore.p0
// LLVM:       ret void

// OGCG:     define dso_local void @_Z40test_variable_size_partial_array_cleanupi
// OGCG:     [[ENTRY:.*]]:
// OGCG:       %[[N:.*]] = zext i32 %{{.*}} to i64
// OGCG:       %[[VLA:.*]] = alloca %struct.S, i64 %[[N]]
// OGCG:       %[[ISEMPTY:.*]] = icmp eq i64 %[[N]], 0
// OGCG:       br i1 %[[ISEMPTY]], label %[[CTOR_CONT:.*]], label %[[CTOR_LOOP_ENTRY:.*]]
//
//            --- ctor loop ---
// OGCG:     [[CTOR_LOOP_ENTRY]]:
// OGCG:       %[[CTOR_END:.*]] = getelementptr inbounds %struct.S, ptr %[[VLA]], i64 %[[N]]
// OGCG:       br label %[[CTOR_LOOP:.*]]
//
// OGCG:     [[CTOR_LOOP]]:
// OGCG:       %[[CUR:.*]] = phi ptr [ %[[VLA]], %[[CTOR_LOOP_ENTRY]] ], [ %[[NEXT:.*]], %[[INVOKE_CONT:.*]] ]
// OGCG:       invoke void @_ZN1SC1Ev(ptr{{.*}})
// OGCG:         to label %[[INVOKE_CONT]] unwind label %[[LPAD:.*]]
//
// OGCG:     [[INVOKE_CONT]]:
// OGCG:       %[[NEXT]] = getelementptr inbounds %struct.S, ptr %[[CUR]], i64 1
// OGCG:       %[[DONE:.*]] = icmp eq ptr %[[NEXT]], %[[CTOR_END]]
// OGCG:       br i1 %[[DONE]], label %[[CTOR_CONT]], label %[[CTOR_LOOP]]
//
//            --- normal dtor ---
// OGCG:     [[CTOR_CONT]]:
// OGCG:       %[[DTOR_END:.*]] = getelementptr inbounds %struct.S, ptr %[[VLA]], i64 %[[N]]
// OGCG:       %[[DTOR_ISEMPTY:.*]] = icmp eq ptr %[[VLA]], %[[DTOR_END]]
// OGCG:       br i1 %[[DTOR_ISEMPTY]], label %[[DTOR_DONE:.*]], label %[[DTOR_LOOP:.*]]
//
// OGCG:     [[DTOR_LOOP]]:
// OGCG:       %[[PAST:.*]] = phi ptr [ %[[DTOR_END]], %[[CTOR_CONT]] ], [ %[[PREV:.*]], %[[DTOR_LOOP]] ]
// OGCG:       %[[PREV]] = getelementptr inbounds %struct.S, ptr %[[PAST]], i64 -1
// OGCG:       call void @_ZN1SD1Ev(ptr{{.*}} %[[PREV]])
// OGCG:       %[[DDONE:.*]] = icmp eq ptr %[[PREV]], %[[VLA]]
// OGCG:       br i1 %[[DDONE]], label %[[DTOR_DONE]], label %[[DTOR_LOOP]]
//
// OGCG:     [[DTOR_DONE]]:
// OGCG:       call void @llvm.stackrestore.p0(ptr %{{.*}})
// OGCG:       ret void
//
//            --- landing pad + cleanup guard ---
// OGCG:     [[LPAD]]:
// OGCG:       landingpad { ptr, i32 }
// OGCG:         cleanup
// OGCG:       %[[PISEMPTY:.*]] = icmp eq ptr %[[VLA]], %[[CUR]]
// OGCG:       br i1 %[[PISEMPTY]], label %[[PDTOR_DONE:.*]], label %[[PDTOR_LOOP:.*]]
//
//            --- partial dtor loop ---
// OGCG:     [[PDTOR_LOOP]]:
// OGCG:       %[[PPAST:.*]] = phi ptr [ %[[CUR]], %[[LPAD]] ], [ %[[PPREV:.*]], %[[PDTOR_LOOP]] ]
// OGCG:       %[[PPREV]] = getelementptr inbounds %struct.S, ptr %[[PPAST]], i64 -1
// OGCG:       call void @_ZN1SD1Ev(ptr{{.*}} %[[PPREV]])
// OGCG:       %[[PDDONE:.*]] = icmp eq ptr %[[PPREV]], %[[VLA]]
// OGCG:       br i1 %[[PDDONE]], label %[[PDTOR_DONE]], label %[[PDTOR_LOOP]]
//
// OGCG:     [[PDTOR_DONE]]:
// OGCG:       br label %[[EH_RESUME:.*]]
//
// OGCG:     [[EH_RESUME]]:
// OGCG:       resume { ptr, i32 }

void test_multi_dim_vla(int n, int m) {
    S s[n][m];
}

// CIR-BEFORE-LPP:     cir.func {{.*}} @_Z18test_multi_dim_vlaii
// CIR-BEFORE-LPP:       %[[N_ADDR:.*]] = cir.alloca "n" {{.*}} init : !cir.ptr<!s32i>
// CIR-BEFORE-LPP:       %[[M_ADDR:.*]] = cir.alloca "m" {{.*}} init : !cir.ptr<!s32i>
// CIR-BEFORE-LPP:       %[[N_VAL:.*]] = cir.load {{.*}} %[[N_ADDR]] : !cir.ptr<!s32i>, !s32i
// CIR-BEFORE-LPP:       %[[N:.*]] = cir.cast integral %[[N_VAL]] : !s32i -> !u64i
// CIR-BEFORE-LPP:       %[[M_VAL:.*]] = cir.load {{.*}} %[[M_ADDR]] : !cir.ptr<!s32i>, !s32i
// CIR-BEFORE-LPP:       %[[M:.*]] = cir.cast integral %[[M_VAL]] : !s32i -> !u64i
// CIR-BEFORE-LPP:       cir.stacksave
// CIR-BEFORE-LPP:       cir.cleanup.scope {
// CIR-BEFORE-LPP:         %[[NM:.*]] = cir.mul nuw %[[N]], %[[M]] : !u64i
// CIR-BEFORE-LPP:         %[[VLA:.*]] = cir.alloca "s" {{.*}} init size(%[[NM]]) : !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:         cir.array.ctor %[[VLA]], {{.*}} : !cir.ptr<!rec_S>, !u64i {
// CIR-BEFORE-LPP:         ^bb0(%[[CTOR_ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:           cir.call @_ZN1SC1Ev(%[[CTOR_ARG]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:         } partial_dtor {
// CIR-BEFORE-LPP:         ^bb0(%[[DTOR_ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:           cir.call @_ZN1SD1Ev(%[[DTOR_ARG]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:         }
// CIR-BEFORE-LPP:         cir.cleanup.scope {
// CIR-BEFORE-LPP:           cir.yield
// CIR-BEFORE-LPP:         } cleanup all {
// CIR-BEFORE-LPP:           cir.array.dtor %[[VLA]], {{.*}} : !cir.ptr<!rec_S>, !u64i {
// CIR-BEFORE-LPP:           ^bb0(%[[DTOR_ARG2:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:             cir.call @_ZN1SD1Ev(%[[DTOR_ARG2]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:           }
// CIR-BEFORE-LPP:       } cleanup normal {
// CIR-BEFORE-LPP:         cir.stackrestore
// CIR-BEFORE-LPP:       }

// CIR:     cir.func {{.*}} @_Z18test_multi_dim_vlaii
// CIR:       %[[N_ADDR:.*]] = cir.alloca "n" {{.*}} init : !cir.ptr<!s32i>
// CIR:       %[[M_ADDR:.*]] = cir.alloca "m" {{.*}} init : !cir.ptr<!s32i>
// CIR:       %[[SAVED_STACK:.*]] = cir.alloca "saved_stack" {{.*}} : !cir.ptr<!cir.ptr<!u8i>>
// CIR:       %[[N_VAL:.*]] = cir.load {{.*}} %[[N_ADDR]] : !cir.ptr<!s32i>, !s32i
// CIR:       %[[N:.*]] = cir.cast integral %[[N_VAL]] : !s32i -> !u64i
// CIR:       %[[M_VAL:.*]] = cir.load {{.*}} %[[M_ADDR]] : !cir.ptr<!s32i>, !s32i
// CIR:       %[[M:.*]] = cir.cast integral %[[M_VAL]] : !s32i -> !u64i
// CIR:       cir.cleanup.scope {
// CIR:         %[[NM:.*]] = cir.mul nuw %[[N]], %[[M]] : !u64i
// CIR:         %[[BEGIN:.*]] = cir.alloca "s" {{.*}} init size(%[[NM]]) : !cir.ptr<!rec_S>
// CIR:         cir.call @_ZN1SC1Ev
// CIR:         } cleanup eh {
// CIR:           cir.call @_ZN1SD1Ev
// CIR:         } cleanup all {
// CIR:           %[[NM3:.*]] = cir.mul nuw %[[N]], %[[M]] : !u64i
// CIR:           cir.call @_ZN1SD1Ev
// CIR:       } cleanup normal {
// CIR:         cir.stackrestore {{.*}} : !cir.ptr<!u8i>
// CIR:       }

// LLVM:     define dso_local void @_Z18test_multi_dim_vlaii
// LLVM:       %[[N_I32:.*]] = load i32, ptr %{{.*}}
// LLVM:       %[[N:.*]] = sext i32 %[[N_I32]] to i64
// LLVM:       %[[M_I32:.*]] = load i32, ptr %{{.*}}
// LLVM:       %[[M:.*]] = sext i32 %[[M_I32]] to i64
// LLVM:       call ptr @llvm.stacksave.p0()
//
//            --- VLA alloca with n*m ---
// LLVM:       %[[NM:.*]] = mul nuw i64 %[[N]], %[[M]]
// LLVM:       %[[BEGIN:.*]] = alloca %struct.S, i64 %[[NM]]
//
//            --- ctor loop ---
// LLVM:       invoke void @_ZN1SC1Ev(ptr{{.*}})
// LLVM:         to label %{{.*}} unwind label %[[LPAD:.*]]
//
//            --- landing pad + partial dtor ---
// LLVM:     [[LPAD]]:
// LLVM:       landingpad { ptr, i32 }
// LLVM:         cleanup
// LLVM:       call void @_ZN1SD1Ev
// LLVM:       resume { ptr, i32 }
//
//            --- normal dtor ---
// LLVM:       %[[NM2:.*]] = mul nuw i64 %[[N]], %[[M]]
// LLVM:       %[[LAST:.*]] = getelementptr inbounds %struct.S, ptr %[[BEGIN]], i64 %[[NM2]]
// LLVM:       %[[DTOR_NE:.*]] = icmp ne ptr %[[LAST]], %[[BEGIN]]
// LLVM:       call void @_ZN1SD1Ev
// LLVM:       call void @llvm.stackrestore.p0
// LLVM:       ret void

// OGCG:     define dso_local void @_Z18test_multi_dim_vlaii
// OGCG:     [[ENTRY:.*]]:
// OGCG:       %[[N:.*]] = zext i32 %{{.*}} to i64
// OGCG:       %[[M:.*]] = zext i32 %{{.*}} to i64
// OGCG:       %[[NM:.*]] = mul nuw i64 %[[N]], %[[M]]
// OGCG:       %[[VLA:.*]] = alloca %struct.S, i64 %[[NM]]
// OGCG:       %[[ISEMPTY:.*]] = icmp eq i64 %{{.*}}, 0
// OGCG:       br i1 %[[ISEMPTY]], label %[[CTOR_CONT:.*]], label %[[CTOR_LOOP_ENTRY:.*]]
//
//            --- ctor loop ---
// OGCG:     [[CTOR_LOOP_ENTRY]]:
// OGCG:       invoke void @_ZN1SC1Ev(ptr{{.*}})
// OGCG:         to label %{{.*}} unwind label %[[LPAD:.*]]
//
//            --- normal dtor ---
// OGCG:     [[CTOR_CONT]]:
// OGCG:       %[[NM2:.*]] = mul nuw i64 %[[N]], %[[M]]
// OGCG:       call void @_ZN1SD1Ev
//
// OGCG:       call void @llvm.stackrestore.p0(ptr %{{.*}})
// OGCG:       ret void
//
//            --- landing pad + partial dtor ---
// OGCG:     [[LPAD]]:
// OGCG:       landingpad { ptr, i32 }
// OGCG:         cleanup
// OGCG:       call void @_ZN1SD1Ev
//
// OGCG:       resume { ptr, i32 }

void test_vla_of_constant_array(int n) {
    S s[n][4];
}

// CIR-BEFORE-LPP:     cir.func {{.*}} @_Z26test_vla_of_constant_arrayi
// CIR-BEFORE-LPP:       %[[N_ADDR:.*]] = cir.alloca "n" {{.*}} init : !cir.ptr<!s32i>
// CIR-BEFORE-LPP:       %[[N_VAL:.*]] = cir.load {{.*}} %[[N_ADDR]] : !cir.ptr<!s32i>, !s32i
// CIR-BEFORE-LPP:       %[[N:.*]] = cir.cast integral %[[N_VAL]] : !s32i -> !u64i
// CIR-BEFORE-LPP:       cir.stacksave
// CIR-BEFORE-LPP:       cir.cleanup.scope {
// CIR-BEFORE-LPP:         %[[VLA:.*]] = cir.alloca "s" {{.*}} init size(%[[N]]) : !cir.ptr<!cir.array<!rec_S x 4>>
// CIR-BEFORE-LPP:         %[[FOUR:.*]] = cir.const #cir.int<4> : !u64i
// CIR-BEFORE-LPP:         %[[TOTAL:.*]] = cir.mul nuw %[[N]], %[[FOUR]] : !u64i
// CIR-BEFORE-LPP:         %[[ELEM_PTR:.*]] = cir.cast bitcast %[[VLA]] : !cir.ptr<!cir.array<!rec_S x 4>> -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:         cir.array.ctor %[[ELEM_PTR]], %[[TOTAL]] : !cir.ptr<!rec_S>, !u64i {
// CIR-BEFORE-LPP:         ^bb0(%[[CTOR_ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:           cir.call @_ZN1SC1Ev(%[[CTOR_ARG]]) : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:         } partial_dtor {
// CIR-BEFORE-LPP:         ^bb0(%[[DTOR_ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:           cir.call @_ZN1SD1Ev(%[[DTOR_ARG]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:         }
// CIR-BEFORE-LPP:         cir.cleanup.scope {
// CIR-BEFORE-LPP:           cir.yield
// CIR-BEFORE-LPP:         } cleanup all {
// CIR-BEFORE-LPP:           %{{.*}} = cir.const #cir.int<4> : !u64i
// CIR-BEFORE-LPP:           %{{.*}} = cir.mul nuw %[[N]], %{{.*}} : !u64i
// CIR-BEFORE-LPP:           %{{.*}} = cir.cast bitcast %[[VLA]] : !cir.ptr<!cir.array<!rec_S x 4>> -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:           cir.array.dtor {{.*}} : !cir.ptr<!rec_S>, !u64i {
// CIR-BEFORE-LPP:           ^bb0(%[[DTOR_ARG2:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:             cir.call @_ZN1SD1Ev(%[[DTOR_ARG2]]){{.*}} : (!cir.ptr<!rec_S>{{.*}}) -> ()
// CIR-BEFORE-LPP:           }
// CIR-BEFORE-LPP:       } cleanup normal {
// CIR-BEFORE-LPP:         cir.stackrestore
// CIR-BEFORE-LPP:       }

// CIR:     cir.func {{.*}} @_Z26test_vla_of_constant_arrayi
// CIR:       %[[N_ADDR:.*]] = cir.alloca "n" {{.*}} init : !cir.ptr<!s32i>
// CIR:       %[[N_VAL:.*]] = cir.load {{.*}} %[[N_ADDR]] : !cir.ptr<!s32i>, !s32i
// CIR:       %[[N:.*]] = cir.cast integral %[[N_VAL]] : !s32i -> !u64i
// CIR:       cir.cleanup.scope {
// CIR:         %[[VLA:.*]] = cir.alloca "s" {{.*}} init size(%[[N]]) : !cir.ptr<!cir.array<!rec_S x 4>>
// CIR:         %[[FOUR:.*]] = cir.const #cir.int<4> : !u64i
// CIR:         %[[TOTAL:.*]] = cir.mul nuw %[[N]], %[[FOUR]] : !u64i
// CIR:         %[[ELEM_PTR:.*]] = cir.cast bitcast %[[VLA]] : !cir.ptr<!cir.array<!rec_S x 4>> -> !cir.ptr<!rec_S>
// CIR:         cir.call @_ZN1SC1Ev
// CIR:         } cleanup eh {
// CIR:           cir.call @_ZN1SD1Ev
// CIR:         } cleanup all {
// CIR:           %{{.*}} = cir.const #cir.int<4> : !u64i
// CIR:           %{{.*}} = cir.mul nuw %[[N]], %{{.*}} : !u64i
// CIR:           %{{.*}} = cir.cast bitcast %[[VLA]] : !cir.ptr<!cir.array<!rec_S x 4>> -> !cir.ptr<!rec_S>
// CIR:           cir.call @_ZN1SD1Ev
// CIR:       } cleanup normal {
// CIR:         cir.stackrestore {{.*}} : !cir.ptr<!u8i>
// CIR:       }

// LLVM:     define dso_local void @_Z26test_vla_of_constant_arrayi
// LLVM:       %[[N_I32:.*]] = load i32, ptr %{{.*}}
// LLVM:       %[[N:.*]] = sext i32 %[[N_I32]] to i64
// LLVM:       call ptr @llvm.stacksave.p0()
//
//            --- VLA alloca with [4 x %struct.S] ---
// LLVM:       %[[BEGIN:.*]] = alloca [4 x %struct.S], i64 %[[N]]
// LLVM:       %[[TOTAL:.*]] = mul nuw i64 %[[N]], 4
//
//            --- ctor loop ---
// LLVM:       invoke void @_ZN1SC1Ev(ptr{{.*}})
// LLVM:         to label %{{.*}} unwind label %[[LPAD:.*]]
//
//            --- landing pad + partial dtor ---
// LLVM:     [[LPAD]]:
// LLVM:       landingpad { ptr, i32 }
// LLVM:         cleanup
// LLVM:       call void @_ZN1SD1Ev
// LLVM:       resume { ptr, i32 }
//
//            --- normal dtor ---
// LLVM:       %[[TOTAL2:.*]] = mul nuw i64 %[[N]], 4
// LLVM:       call void @_ZN1SD1Ev
// LLVM:       call void @llvm.stackrestore.p0
// LLVM:       ret void

// OGCG:     define dso_local void @_Z26test_vla_of_constant_arrayi
// OGCG:     [[ENTRY:.*]]:
// OGCG:       %[[N:.*]] = zext i32 %{{.*}} to i64
// OGCG:       %[[VLA:.*]] = alloca [4 x %struct.S], i64 %[[N]]
// OGCG:       %[[ARRAY_BEGIN:.*]] = getelementptr inbounds [4 x %struct.S], ptr %[[VLA]], i32 0, i32 0
// OGCG:       %[[TOTAL:.*]] = mul nuw i64 %[[N]], 4
// OGCG:       %[[ISEMPTY:.*]] = icmp eq i64 %[[TOTAL]], 0
// OGCG:       br i1 %[[ISEMPTY]], label %[[CTOR_CONT:.*]], label %[[CTOR_LOOP_ENTRY:.*]]
//
//            --- ctor loop ---
// OGCG:     [[CTOR_LOOP_ENTRY]]:
// OGCG:       invoke void @_ZN1SC1Ev(ptr{{.*}})
// OGCG:         to label %{{.*}} unwind label %[[LPAD:.*]]
//
//            --- normal dtor ---
// OGCG:     [[CTOR_CONT]]:
// OGCG:       %[[TOTAL2:.*]] = mul nuw i64 %[[N]], 4
// OGCG:       call void @_ZN1SD1Ev
//
// OGCG:       call void @llvm.stackrestore.p0(ptr %{{.*}})
// OGCG:       ret void
//
//            --- landing pad + partial dtor ---
// OGCG:     [[LPAD]]:
// OGCG:       landingpad { ptr, i32 }
// OGCG:         cleanup
// OGCG:       call void @_ZN1SD1Ev
//
// OGCG:       resume { ptr, i32 }

void test_init_list_partial_array_cleanup() {
    S arr[4] = { S(), S() };
}

// CIR-LABEL:     cir.func {{.*}} @_Z36test_init_list_partial_array_cleanupv()
// CIR:       %[[ARRAY:.*]] = cir.alloca "arr" {{.*}} init : !cir.ptr<!cir.array<!rec_S x 4>>
// CIR:       %[[END_OF_INIT:.*]] = cir.alloca "arrayinit.endOfInit" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR:       %[[BEGIN:.*]] = cir.cast array_to_ptrdecay %[[ARRAY]] : !cir.ptr<!cir.array<!rec_S x 4>> -> !cir.ptr<!rec_S>
// CIR:       cir.store {{.*}} %[[BEGIN]], %[[END_OF_INIT]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:       cir.cleanup.scope {
//              --- first explicit init ---
// CIR:         cir.call @_ZN1SC1Ev(%[[BEGIN]])
//              --- advance + update endOfInit for second element ---
// CIR:         %[[SECOND:.*]] = cir.ptr_stride inbounds %[[BEGIN]], %{{.*}}
// CIR:         cir.store {{.*}} %[[SECOND]], %[[END_OF_INIT]]
//              --- second explicit init ---
// CIR:         cir.call @_ZN1SC1Ev(%[[SECOND]])
//              --- advance + update endOfInit for filler start ---
// CIR:         %[[FILLER_START:.*]] = cir.ptr_stride inbounds %[[SECOND]], %{{.*}}
// CIR:         cir.store {{.*}} %[[FILLER_START]], %[[END_OF_INIT]]
//              --- do-while filler loop ---
// CIR:         cir.do {
// CIR:           %[[CUR:.*]] = cir.load {{.*}} %{{.*}} : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:           cir.call @_ZN1SC1Ev(%[[CUR]])
// CIR:           %[[NEXT:.*]] = cir.ptr_stride inbounds %[[CUR]], %{{.*}}
// CIR:           cir.store {{.*}} %[[NEXT]], %[[END_OF_INIT]]
// CIR:           cir.yield
// CIR:         } while {
// CIR:           cir.condition(%{{.*}})
// CIR:         }
// CIR:         cir.yield
//              --- EH cleanup: partial destruction ---
// CIR:       } cleanup eh {
// CIR:         %[[END_VAL:.*]] = cir.load {{.*}} %[[END_OF_INIT]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:         %[[NE:.*]] = cir.cmp ne %[[END_VAL]], %[[BEGIN]] : !cir.ptr<!rec_S>
// CIR:         cir.if %[[NE]] {
// CIR:           cir.do {
// CIR:             %[[EL:.*]] = cir.load {{.*}} %{{.*}} : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:             %[[NEG1:.*]] = cir.const #cir.int<-1> : !s64i
// CIR:             %[[PREV:.*]] = cir.ptr_stride inbounds %[[EL]], %[[NEG1]] : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR:             cir.call @_ZN1SD1Ev(%[[PREV]])
// CIR:             cir.yield
// CIR:           } while {
// CIR:             %[[EL2:.*]] = cir.load {{.*}} %{{.*}} : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:             %[[NE2:.*]] = cir.cmp ne %[[EL2]], %[[BEGIN]] : !cir.ptr<!rec_S>
// CIR:             cir.condition(%[[NE2]])
// CIR:           }
// CIR:         }
// CIR:         cir.yield
// CIR:       }

// LLVM-LABEL:  define dso_local void @_Z36test_init_list_partial_array_cleanupv()
// LLVM:       %[[ARRAY:.*]] = alloca [4 x %struct.S]
// LLVM:       %[[BEGIN:.*]] = getelementptr %struct.S, ptr %[[ARRAY]], i32 0
// LLVM:       store ptr %[[BEGIN]], ptr %[[END_OF_INIT:.*]]
//
//            --- first ctor ---
// LLVM:       invoke void @_ZN1SC1Ev(ptr {{.*}} %[[BEGIN]])
// LLVM:         to label %[[CONT1:.*]] unwind label %[[LPAD:.*]]
//
//            --- second ctor ---
// LLVM:     [[CONT1]]:
// LLVM:       %[[SECOND:.*]] = getelementptr inbounds %struct.S, ptr %[[BEGIN]], i64 1
// LLVM:       store ptr %[[SECOND]], ptr %[[END_OF_INIT]]
// LLVM:       invoke void @_ZN1SC1Ev(ptr {{.*}} %[[SECOND]])
// LLVM:         to label %{{.*}} unwind label %[[LPAD]]
//
//            --- filler loop with invoke ---
// LLVM:       invoke void @_ZN1SC1Ev(ptr {{.*}})
// LLVM:         to label %[[FILLER_CONT:.*]] unwind label %[[LPAD]]
//
// LLVM:     [[FILLER_CONT]]:
// LLVM:       %[[FNEXT:.*]] = getelementptr inbounds %struct.S, ptr %{{.*}}, i64 1
// LLVM:       store ptr %[[FNEXT]], ptr %[[END_OF_INIT]]
//
//            --- landing pad + cleanup guard ---
// LLVM:     [[LPAD]]:
// LLVM:       landingpad { ptr, i32 }
// LLVM:         cleanup
// LLVM:       %[[PAD_CUR:.*]] = load ptr, ptr %[[END_OF_INIT]]
// LLVM:       %[[GUARD:.*]] = icmp ne ptr %[[PAD_CUR]], %[[BEGIN]]
// LLVM:       br i1 %[[GUARD]], label %[[DTOR_ENTRY:.*]], label %[[EH_RESUME:.*]]
//
//            --- partial dtor do-while loop ---
// LLVM:     [[DTOR_ENTRY]]:
// LLVM:       store ptr %[[PAD_CUR]], ptr %[[DTOR_ITER:.*]]
// LLVM:       br label %[[DTOR_BODY:.*]]
//
// LLVM:     [[DTOR_LOOP_COND:.*]]:
// LLVM:       %[[DTOR_CUR:.*]] = load ptr, ptr %[[DTOR_ITER]]
// LLVM:       %[[DTOR_CONT:.*]] = icmp ne ptr %[[DTOR_CUR]], %[[BEGIN]]
// LLVM:       br i1 %[[DTOR_CONT]], label %[[DTOR_BODY]], label %[[DTOR_DONE:.*]]
//
// LLVM:     [[DTOR_BODY]]:
// LLVM:       %[[DCUR:.*]] = load ptr, ptr %[[DTOR_ITER]]
// LLVM:       %[[PREV:.*]] = getelementptr inbounds %struct.S, ptr %[[DCUR]], i64 -1
// LLVM:       store ptr %[[PREV]], ptr %[[DTOR_ITER]]
// LLVM:       call void @_ZN1SD1Ev(ptr {{.*}} %[[PREV]])
// LLVM:       br label %[[DTOR_LOOP_COND]]
//
// LLVM:     [[DTOR_DONE]]:
// LLVM:       br label %[[EH_RESUME]]
//
// LLVM:     [[EH_RESUME]]:
// LLVM:       resume { ptr, i32 }

// OGCG-LABEL: define dso_local void @_Z36test_init_list_partial_array_cleanupv()
// OGCG:       %[[ARR:.*]] = alloca [4 x %struct.S]
// OGCG:       %[[END_OF_INIT:.*]] = alloca ptr
// OGCG:       store ptr %[[ARR]], ptr %[[END_OF_INIT]]
//
//            --- first explicit ctor ---
// OGCG:       invoke void @_ZN1SC1Ev(ptr {{.*}} %[[ARR]])
// OGCG:         to label %[[CONT1:.*]] unwind label %[[LPAD:.*]]
//
//            --- second explicit ctor ---
// OGCG:     [[CONT1]]:
// OGCG:       %[[EL1:.*]] = getelementptr inbounds %struct.S, ptr %[[ARR]], i64 1
// OGCG:       store ptr %[[EL1]], ptr %[[END_OF_INIT]]
// OGCG:       invoke void @_ZN1SC1Ev(ptr {{.*}} %[[EL1]])
// OGCG:         to label %[[CONT2:.*]] unwind label %[[LPAD]]
//
//            --- filler loop setup ---
// OGCG:     [[CONT2]]:
// OGCG:       %[[FILLER_START:.*]] = getelementptr inbounds %struct.S, ptr %[[ARR]], i64 2
// OGCG:       store ptr %[[FILLER_START]], ptr %[[END_OF_INIT]]
// OGCG:       %[[FILLER_END:.*]] = getelementptr inbounds %struct.S, ptr %[[ARR]], i64 4
// OGCG:       br label %[[FILLER_BODY:.*]]
//
//            --- filler loop body ---
// OGCG:     [[FILLER_BODY]]:
// OGCG:       %[[FILLER_CUR:.*]] = phi ptr [ %[[FILLER_START]], %[[CONT2]] ], [ %[[FILLER_NEXT:.*]], %[[FILLER_CONT:.*]] ]
// OGCG:       invoke void @_ZN1SC1Ev(ptr {{.*}} %[[FILLER_CUR]])
// OGCG:         to label %[[FILLER_CONT]] unwind label %[[LPAD]]
//
// OGCG:     [[FILLER_CONT]]:
// OGCG:       %[[FILLER_NEXT]] = getelementptr inbounds %struct.S, ptr %[[FILLER_CUR]], i64 1
// OGCG:       store ptr %[[FILLER_NEXT]], ptr %[[END_OF_INIT]]
// OGCG:       %[[FILLER_DONE:.*]] = icmp eq ptr %[[FILLER_NEXT]], %[[FILLER_END]]
// OGCG:       br i1 %[[FILLER_DONE]], label %{{.*}}, label %[[FILLER_BODY]]
//
//            --- landing pad + partial destruction ---
// OGCG:     [[LPAD]]:
// OGCG:       landingpad { ptr, i32 }
// OGCG:         cleanup
// OGCG:       %[[PAD_END:.*]] = load ptr, ptr %[[END_OF_INIT]]
// OGCG:       %[[ISEMPTY:.*]] = icmp eq ptr %[[ARR]], %[[PAD_END]]
// OGCG:       br i1 %[[ISEMPTY]], label %[[DTOR_DONE:.*]], label %[[DTOR_LOOP:.*]]
//
// OGCG:     [[DTOR_LOOP]]:
// OGCG:       %[[DTOR_PAST:.*]] = phi ptr [ %[[PAD_END]], %[[LPAD]] ], [ %[[DTOR_PREV:.*]], %[[DTOR_LOOP]] ]
// OGCG:       %[[DTOR_PREV]] = getelementptr inbounds %struct.S, ptr %[[DTOR_PAST]], i64 -1
// OGCG:       call void @_ZN1SD1Ev(ptr {{.*}} %[[DTOR_PREV]])
// OGCG:       %[[DTOR_CONT:.*]] = icmp eq ptr %[[DTOR_PREV]], %[[ARR]]
// OGCG:       br i1 %[[DTOR_CONT]], label %[[DTOR_DONE]], label %[[DTOR_LOOP]]
//
// OGCG:     [[DTOR_DONE]]:
// OGCG:       br label %[[EH_RESUME:.*]]
//
// OGCG:     [[EH_RESUME]]:
// OGCG:       resume { ptr, i32 }

void test_multi_dim_init_list_partial_array_cleanup() {
    S arr[2][2] = { {S(), S()}, {S(), S()} };
}

// Each row's partial-array EH cleanup ends when that row is initialized.
// Row 1's cleanup is a sibling of row 0's, inside the outer S[2][2]
// cleanup. The outer element type is still S[2], so that cleanup
// bitcasts down to S. The array destructor follows initialization.
// CIR-BEFORE-LPP-LABEL: cir.func {{.*}} @_Z46test_multi_dim_init_list_partial_array_cleanupv()
// CIR-BEFORE-LPP:       %[[ARR:.*]] = cir.alloca "arr" {{.*}} init : !cir.ptr<!cir.array<!cir.array<!rec_S x 2> x 2>>
// CIR-BEFORE-LPP:       %[[OUTER_END:.*]] = cir.alloca "arrayinit.endOfInit" {{.*}} : !cir.ptr<!cir.ptr<!cir.array<!rec_S x 2>>>
// CIR-BEFORE-LPP:       %[[ROW0_END:.*]] = cir.alloca "arrayinit.endOfInit" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR-BEFORE-LPP:       %[[ROW0_ITER:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR-BEFORE-LPP:       %[[ROW1_END:.*]] = cir.alloca "arrayinit.endOfInit" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR-BEFORE-LPP:       %[[ROW1_ITER:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR-BEFORE-LPP:       %[[OUTER_ITER:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>
// CIR-BEFORE-LPP:       %[[ROW0_BEGIN:.*]] = cir.cast array_to_ptrdecay %[[ARR]] : !cir.ptr<!cir.array<!cir.array<!rec_S x 2> x 2>> -> !cir.ptr<!cir.array<!rec_S x 2>>
// CIR-BEFORE-LPP:       cir.store {{.*}} %[[ROW0_BEGIN]], %[[OUTER_END]] : !cir.ptr<!cir.array<!rec_S x 2>>, !cir.ptr<!cir.ptr<!cir.array<!rec_S x 2>>>
// CIR-BEFORE-LPP:       cir.cleanup.scope {
// CIR-BEFORE-LPP:         %[[ROW0_ELT0:.*]] = cir.cast array_to_ptrdecay %[[ROW0_BEGIN]] : !cir.ptr<!cir.array<!rec_S x 2>> -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:         cir.store {{.*}} %[[ROW0_ELT0]], %[[ROW0_END]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR-BEFORE-LPP:         cir.cleanup.scope {
//                           --- row 0: S(), S() ---
// CIR-BEFORE-LPP:           cir.call @_ZN1SC1Ev(%[[ROW0_ELT0]])
// CIR-BEFORE-LPP:           %[[ROW0_ELT1:.*]] = cir.ptr_stride inbounds %[[ROW0_ELT0]], %{{.*}} : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:           cir.store {{.*}} %[[ROW0_ELT1]], %[[ROW0_END]]
// CIR-BEFORE-LPP:           cir.call @_ZN1SC1Ev(%[[ROW0_ELT1]])
// CIR-BEFORE-LPP:           cir.yield
//                           --- row 0 EH cleanup ends before row 1 starts ---
// CIR-BEFORE-LPP:         } cleanup eh {
// CIR-BEFORE-LPP:           %[[ROW0_EH_END:.*]] = cir.load {{.*}} %[[ROW0_END]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:           %[[ROW0_EH_NE:.*]] = cir.cmp ne %[[ROW0_EH_END]], %[[ROW0_ELT0]] : !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:           cir.if %[[ROW0_EH_NE]] {
// CIR-BEFORE-LPP:             cir.store {{.*}} %[[ROW0_EH_END]], %[[ROW0_ITER]]
// CIR-BEFORE-LPP:             cir.do {
// CIR-BEFORE-LPP:               %[[ROW0_EH_CUR:.*]] = cir.load {{.*}} %[[ROW0_ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:               %[[ROW0_EH_PREV:.*]] = cir.ptr_stride inbounds %[[ROW0_EH_CUR]], %{{.*}} : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:               cir.store {{.*}} %[[ROW0_EH_PREV]], %[[ROW0_ITER]]
// CIR-BEFORE-LPP:               cir.call @_ZN1SD1Ev(%[[ROW0_EH_PREV]]) nothrow
// CIR-BEFORE-LPP:               cir.yield
// CIR-BEFORE-LPP:             } while {
// CIR-BEFORE-LPP:               %[[ROW0_EH_CUR2:.*]] = cir.load {{.*}} %[[ROW0_ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:               %[[ROW0_EH_CONT:.*]] = cir.cmp ne %[[ROW0_EH_CUR2]], %[[ROW0_ELT0]] : !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:               cir.condition(%[[ROW0_EH_CONT]])
// CIR-BEFORE-LPP:             }
// CIR-BEFORE-LPP:           }
// CIR-BEFORE-LPP:           cir.yield
// CIR-BEFORE-LPP:         }
// CIR-BEFORE-LPP:         %[[ROW1_BEGIN:.*]] = cir.ptr_stride inbounds %[[ROW0_BEGIN]], %{{.*}} : (!cir.ptr<!cir.array<!rec_S x 2>>, !s64i) -> !cir.ptr<!cir.array<!rec_S x 2>>
// CIR-BEFORE-LPP:         cir.store {{.*}} %[[ROW1_BEGIN]], %[[OUTER_END]]
// CIR-BEFORE-LPP:         %[[ROW1_ELT0:.*]] = cir.cast array_to_ptrdecay %[[ROW1_BEGIN]] : !cir.ptr<!cir.array<!rec_S x 2>> -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:         cir.store {{.*}} %[[ROW1_ELT0]], %[[ROW1_END]]
// CIR-BEFORE-LPP:         cir.cleanup.scope {
//                           --- row 1: S(), S() ---
// CIR-BEFORE-LPP:           cir.call @_ZN1SC1Ev(%[[ROW1_ELT0]])
// CIR-BEFORE-LPP:           %[[ROW1_ELT1:.*]] = cir.ptr_stride inbounds %[[ROW1_ELT0]], %{{.*}} : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:           cir.store {{.*}} %[[ROW1_ELT1]], %[[ROW1_END]]
// CIR-BEFORE-LPP:           cir.call @_ZN1SC1Ev(%[[ROW1_ELT1]])
// CIR-BEFORE-LPP:           cir.yield
//                           --- row 1 EH cleanup: elementType is already S ---
// CIR-BEFORE-LPP:         } cleanup eh {
// CIR-BEFORE-LPP:           %[[ROW1_EH_END:.*]] = cir.load {{.*}} %[[ROW1_END]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:           %[[ROW1_EH_NE:.*]] = cir.cmp ne %[[ROW1_EH_END]], %[[ROW1_ELT0]] : !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:           cir.if %[[ROW1_EH_NE]] {
// CIR-BEFORE-LPP:             cir.store {{.*}} %[[ROW1_EH_END]], %[[ROW1_ITER]]
// CIR-BEFORE-LPP:             cir.do {
// CIR-BEFORE-LPP:               %[[ROW1_EH_CUR:.*]] = cir.load {{.*}} %[[ROW1_ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:               %[[ROW1_EH_PREV:.*]] = cir.ptr_stride inbounds %[[ROW1_EH_CUR]], %{{.*}} : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:               cir.store {{.*}} %[[ROW1_EH_PREV]], %[[ROW1_ITER]]
// CIR-BEFORE-LPP:               cir.call @_ZN1SD1Ev(%[[ROW1_EH_PREV]]) nothrow
// CIR-BEFORE-LPP:               cir.yield
// CIR-BEFORE-LPP:             } while {
// CIR-BEFORE-LPP:               %[[ROW1_EH_CUR2:.*]] = cir.load {{.*}} %[[ROW1_ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:               %[[ROW1_EH_CONT:.*]] = cir.cmp ne %[[ROW1_EH_CUR2]], %[[ROW1_ELT0]] : !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:               cir.condition(%[[ROW1_EH_CONT]])
// CIR-BEFORE-LPP:             }
// CIR-BEFORE-LPP:           }
// CIR-BEFORE-LPP:           cir.yield
// CIR-BEFORE-LPP:         }
// CIR-BEFORE-LPP:         cir.yield
//                         --- outer EH cleanup (S[2][2]): elementType is still S[2], so the
//                             cleanup bitcasts down to the base element type S ---
// CIR-BEFORE-LPP:       } cleanup eh {
// CIR-BEFORE-LPP:         %[[OUTER_EH_END:.*]] = cir.load {{.*}} %[[OUTER_END]] : !cir.ptr<!cir.ptr<!cir.array<!rec_S x 2>>>, !cir.ptr<!cir.array<!rec_S x 2>>
// CIR-BEFORE-LPP:         %[[OUTER_EH_BEGIN_BASE:.*]] = cir.cast bitcast %[[ROW0_BEGIN]] : !cir.ptr<!cir.array<!rec_S x 2>> -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:         %[[OUTER_EH_END_BASE:.*]] = cir.cast bitcast %[[OUTER_EH_END]] : !cir.ptr<!cir.array<!rec_S x 2>> -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:         %[[OUTER_EH_NE:.*]] = cir.cmp ne %[[OUTER_EH_END_BASE]], %[[OUTER_EH_BEGIN_BASE]] : !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:         cir.if %[[OUTER_EH_NE]] {
// CIR-BEFORE-LPP:           cir.store {{.*}} %[[OUTER_EH_END_BASE]], %[[OUTER_ITER]]
// CIR-BEFORE-LPP:           cir.do {
// CIR-BEFORE-LPP:             %[[OUTER_EH_CUR:.*]] = cir.load {{.*}} %[[OUTER_ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:             %[[OUTER_EH_PREV:.*]] = cir.ptr_stride inbounds %[[OUTER_EH_CUR]], %{{.*}} : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:             cir.store {{.*}} %[[OUTER_EH_PREV]], %[[OUTER_ITER]]
// CIR-BEFORE-LPP:             cir.call @_ZN1SD1Ev(%[[OUTER_EH_PREV]]) nothrow
// CIR-BEFORE-LPP:             cir.yield
// CIR-BEFORE-LPP:           } while {
// CIR-BEFORE-LPP:             %[[OUTER_EH_CUR2:.*]] = cir.load {{.*}} %[[OUTER_ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:             %[[OUTER_EH_CONT:.*]] = cir.cmp ne %[[OUTER_EH_CUR2]], %[[OUTER_EH_BEGIN_BASE]] : !cir.ptr<!rec_S>
// CIR-BEFORE-LPP:             cir.condition(%[[OUTER_EH_CONT]])
// CIR-BEFORE-LPP:           }
// CIR-BEFORE-LPP:         }
// CIR-BEFORE-LPP:         cir.yield
// CIR-BEFORE-LPP:       }
//                       --- normal cleanup: array.dtor over the flattened S[4] view ---
// CIR-BEFORE-LPP:       cir.cleanup.scope {
// CIR-BEFORE-LPP:         cir.yield
// CIR-BEFORE-LPP:       } cleanup all {
// CIR-BEFORE-LPP:         %[[FLAT:.*]] = cir.cast bitcast %[[ARR]] : !cir.ptr<!cir.array<!cir.array<!rec_S x 2> x 2>> -> !cir.ptr<!cir.array<!rec_S x 4>>
// CIR-BEFORE-LPP:         cir.array.dtor %[[FLAT]] : !cir.ptr<!cir.array<!rec_S x 4>> {
// CIR-BEFORE-LPP:         ^bb0(%[[DTOR_ARG:.*]]: !cir.ptr<!rec_S>):
// CIR-BEFORE-LPP:           cir.call @_ZN1SD1Ev(%[[DTOR_ARG]]) nothrow
// CIR-BEFORE-LPP:         }
// CIR-BEFORE-LPP:         cir.yield
// CIR-BEFORE-LPP:       }
// CIR-BEFORE-LPP:       cir.return

// CIR-LABEL: cir.func {{.*}} @_Z46test_multi_dim_init_list_partial_array_cleanupv()
// CIR:       %[[ARRAY:.*]] = cir.alloca "arr" {{.*}} init : !cir.ptr<!cir.array<!cir.array<!rec_S x 2> x 2>>
// CIR:       %[[END_OF_INIT:.*]] = cir.alloca "arrayinit.endOfInit" {{.*}} : !cir.ptr<!cir.ptr<!cir.array<!rec_S x 2>>>
// CIR:       %[[BEGIN:.*]] = cir.cast array_to_ptrdecay %[[ARRAY]] : !cir.ptr<!cir.array<!cir.array<!rec_S x 2> x 2>> -> !cir.ptr<!cir.array<!rec_S x 2>>
// CIR:       cir.store {{.*}} %[[BEGIN]], %[[END_OF_INIT]] : !cir.ptr<!cir.array<!rec_S x 2>>, !cir.ptr<!cir.ptr<!cir.array<!rec_S x 2>>>
// CIR:       cir.cleanup.scope {
//              --- row 0, then its EH cleanup, then row 1 ---
// CIR:         cir.call @_ZN1SC1Ev
// CIR:         cir.call @_ZN1SC1Ev
// CIR:       } cleanup eh {
// CIR:         cir.call @_ZN1SD1Ev
// CIR:         cir.call @_ZN1SC1Ev
// CIR:         cir.call @_ZN1SC1Ev
//              --- outer EH cleanup: element type is still S[2], bitcast to S ---
// CIR:       } cleanup eh {
// CIR:         %[[END_VAL:.*]] = cir.load {{.*}} %[[END_OF_INIT]] : !cir.ptr<!cir.ptr<!cir.array<!rec_S x 2>>>, !cir.ptr<!cir.array<!rec_S x 2>>
// CIR:         %[[BEGIN_BASE:.*]] = cir.cast bitcast %[[BEGIN]] : !cir.ptr<!cir.array<!rec_S x 2>> -> !cir.ptr<!rec_S>
// CIR:         %[[END_BASE:.*]] = cir.cast bitcast %[[END_VAL]] : !cir.ptr<!cir.array<!rec_S x 2>> -> !cir.ptr<!rec_S>
// CIR:         %[[NE:.*]] = cir.cmp ne %[[END_BASE]], %[[BEGIN_BASE]] : !cir.ptr<!rec_S>
// CIR:         cir.if %[[NE]] {
// CIR:           cir.store {{.*}} %[[END_BASE]], %[[ITER:.*]] : !cir.ptr<!rec_S>, !cir.ptr<!cir.ptr<!rec_S>>
// CIR:           cir.do {
// CIR:             %[[EL:.*]] = cir.load {{.*}} %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:             %[[NEG1:.*]] = cir.const #cir.int<-1> : !s64i
// CIR:             %[[PREV:.*]] = cir.ptr_stride inbounds %[[EL]], %[[NEG1]] : (!cir.ptr<!rec_S>, !s64i) -> !cir.ptr<!rec_S>
// CIR:             cir.store {{.*}} %[[PREV]], %[[ITER]]
// CIR:             cir.call @_ZN1SD1Ev(%[[PREV]]) nothrow
// CIR:             cir.yield
// CIR:           } while {
// CIR:             %[[EL2:.*]] = cir.load {{.*}} %[[ITER]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:             %[[CONT:.*]] = cir.cmp ne %[[EL2]], %[[BEGIN_BASE]] : !cir.ptr<!rec_S>
// CIR:             cir.condition(%[[CONT]])
// CIR:           }
// CIR:         }
// CIR:         cir.yield
// CIR:       }
//              --- normal (non-EH) cleanup: array.dtor has been expanded into an
//                  explicit do-while loop over the flattened S[4] view ---
// CIR:       cir.cleanup.scope {
// CIR:         cir.yield
// CIR:       } cleanup all {
// CIR:         %[[FLAT:.*]] = cir.cast bitcast %[[ARRAY]] : !cir.ptr<!cir.array<!cir.array<!rec_S x 2> x 2>> -> !cir.ptr<!cir.array<!rec_S x 4>>
// CIR:         %[[FOUR:.*]] = cir.const #cir.int<4> : !u64i
// CIR:         %[[FLAT_BEGIN:.*]] = cir.cast array_to_ptrdecay %[[FLAT]] : !cir.ptr<!cir.array<!rec_S x 4>> -> !cir.ptr<!rec_S>
// CIR:         %[[FLAT_END:.*]] = cir.ptr_stride inbounds %[[FLAT_BEGIN]], %[[FOUR]] : (!cir.ptr<!rec_S>, !u64i) -> !cir.ptr<!rec_S>
// CIR:         cir.do {
// CIR:           cir.call @_ZN1SD1Ev
// CIR:           cir.yield
// CIR:         } while {
// CIR:           cir.condition
// CIR:         }
// CIR:         cir.yield
// CIR:       }

// LLVM-LABEL: define {{.*}}@_Z46test_multi_dim_init_list_partial_array_cleanupv()
// LLVM:      %[[ARR:.*]] = alloca [2 x [2 x %struct.S]]
//
//            --- row 0: element 0, element 1 ---
// LLVM:      %[[ROW0_BEGIN:.*]] = getelementptr [2 x %struct.S], ptr %[[ARR]], i32 0
// LLVM:      store ptr %[[ROW0_BEGIN]], ptr %[[OUTER_END_A:.*]]
// LLVM:      %[[ROW0_ELT0:.*]] = getelementptr %struct.S, ptr %[[ROW0_BEGIN]], i32 0
// LLVM:      store ptr %[[ROW0_ELT0]], ptr %[[ROW0_END_A:.*]]
// LLVM:      invoke void @_ZN1SC1Ev(ptr {{.*}} %[[ROW0_ELT0]])
// LLVM:        to label %{{.*}} unwind label %[[ROW0_LPAD:.*]]
//
// LLVM:      %[[ROW0_ELT1:.*]] = getelementptr inbounds %struct.S, ptr %[[ROW0_ELT0]], i64 1
// LLVM:      store ptr %[[ROW0_ELT1]], ptr %[[ROW0_END_A]]
// LLVM:      invoke void @_ZN1SC1Ev(ptr {{.*}} %[[ROW0_ELT1]])
// LLVM:        to label %{{.*}} unwind label %[[ROW0_LPAD]]
//
//            --- row 0 EH cleanup runs before row 1 is initialized ---
// LLVM:      [[ROW0_LPAD]]:
// LLVM:        landingpad { ptr, i32 }
// LLVM:          cleanup
// LLVM:        %[[ROW0_EH_END:.*]] = load ptr, ptr %[[ROW0_END_A]]
// LLVM:        %[[ROW0_EH_NE:.*]] = icmp ne ptr %[[ROW0_EH_END]], %[[ROW0_ELT0]]
// LLVM:        br i1 %[[ROW0_EH_NE]], label %[[ROW0_DTOR:.*]], label %{{.*}}
//
// LLVM:      [[ROW0_DTOR]]:
// LLVM:        store ptr %[[ROW0_EH_END]], ptr %[[ROW0_ITER:.*]]
// LLVM:        br label %[[ROW0_DTOR_BODY:.*]]
//
// LLVM:      [[ROW0_DTOR_BODY]]:
// LLVM:        %[[ROW0_DCUR:.*]] = load ptr, ptr %[[ROW0_ITER]]
// LLVM:        %[[ROW0_DPREV:.*]] = getelementptr inbounds %struct.S, ptr %[[ROW0_DCUR]], i64 -1
// LLVM:        store ptr %[[ROW0_DPREV]], ptr %[[ROW0_ITER]]
// LLVM:        call void @_ZN1SD1Ev(ptr {{.*}} %[[ROW0_DPREV]])
//
//            --- row 1: element 0, element 1 ---
// LLVM:      %[[ROW1_BEGIN:.*]] = getelementptr inbounds [2 x %struct.S], ptr %[[ROW0_BEGIN]], i64 1
// LLVM:      store ptr %[[ROW1_BEGIN]], ptr %[[OUTER_END_A]]
// LLVM:      %[[ROW1_ELT0:.*]] = getelementptr %struct.S, ptr %[[ROW1_BEGIN]], i32 0
// LLVM:      store ptr %[[ROW1_ELT0]], ptr %[[ROW1_END_A:.*]]
// LLVM:      invoke void @_ZN1SC1Ev(ptr {{.*}} %[[ROW1_ELT0]])
// LLVM:        to label %{{.*}} unwind label %[[ROW1_LPAD:.*]]
//
// LLVM:      %[[ROW1_ELT1:.*]] = getelementptr inbounds %struct.S, ptr %[[ROW1_ELT0]], i64 1
// LLVM:      store ptr %[[ROW1_ELT1]], ptr %[[ROW1_END_A]]
// LLVM:      invoke void @_ZN1SC1Ev(ptr {{.*}} %[[ROW1_ELT1]])
// LLVM:        to label %{{.*}} unwind label %[[ROW1_LPAD]]
//
//            --- row 1 EH cleanup ---
// LLVM:      [[ROW1_LPAD]]:
// LLVM:        landingpad { ptr, i32 }
// LLVM:          cleanup
// LLVM:        %[[ROW1_EH_END:.*]] = load ptr, ptr %[[ROW1_END_A]]
// LLVM:        %[[ROW1_EH_NE:.*]] = icmp ne ptr %[[ROW1_EH_END]], %[[ROW1_ELT0]]
// LLVM:        br i1 %[[ROW1_EH_NE]], label %[[ROW1_DTOR:.*]], label %{{.*}}
//
// LLVM:      [[ROW1_DTOR]]:
// LLVM:        store ptr %[[ROW1_EH_END]], ptr %[[ROW1_ITER:.*]]
// LLVM:        br label %[[ROW1_DTOR_BODY:.*]]
//
// LLVM:      [[ROW1_DTOR_BODY]]:
// LLVM:        %[[ROW1_DCUR:.*]] = load ptr, ptr %[[ROW1_ITER]]
// LLVM:        %[[ROW1_DPREV:.*]] = getelementptr inbounds %struct.S, ptr %[[ROW1_DCUR]], i64 -1
// LLVM:        store ptr %[[ROW1_DPREV]], ptr %[[ROW1_ITER]]
// LLVM:        call void @_ZN1SD1Ev(ptr {{.*}} %[[ROW1_DPREV]])
//
//            --- outer EH cleanup, reached from either row ---
// LLVM:        %[[OUTER_EH_END:.*]] = load ptr, ptr %[[OUTER_END_A]]
// LLVM:        %[[OUTER_EH_NE:.*]] = icmp ne ptr %[[OUTER_EH_END]], %[[ROW0_BEGIN]]
// LLVM:        br i1 %[[OUTER_EH_NE]], label %[[OUTER_DTOR:.*]], label %{{.*}}
//
// LLVM:      [[OUTER_DTOR]]:
// LLVM:        store ptr %[[OUTER_EH_END]], ptr %[[OUTER_ITER:.*]]
// LLVM:        br label %[[OUTER_DTOR_BODY:.*]]
//
// LLVM:      [[OUTER_DTOR_BODY]]:
// LLVM:        %[[OUTER_DCUR:.*]] = load ptr, ptr %[[OUTER_ITER]]
// LLVM:        %[[OUTER_DPREV:.*]] = getelementptr inbounds %struct.S, ptr %[[OUTER_DCUR]], i64 -1
// LLVM:        store ptr %[[OUTER_DPREV]], ptr %[[OUTER_ITER]]
// LLVM:        call void @_ZN1SD1Ev(ptr {{.*}} %[[OUTER_DPREV]])
// LLVM:        resume { ptr, i32 }
//
//            --- normal (non-EH) cleanup: destroys all 4 elements ---
// LLVM:      %[[FLAT_BEGIN:.*]] = getelementptr %struct.S, ptr %[[ARR]], i32 0
// LLVM:      %[[FLAT_END:.*]] = getelementptr inbounds %struct.S, ptr %[[FLAT_BEGIN]], i64 4
// LLVM:      store ptr %[[FLAT_END]], ptr %[[NORM_ITER:.*]]
// LLVM:      br label %[[NORM_BODY:.*]]
//
// LLVM:      [[NORM_BODY]]:
// LLVM:        %[[NORM_CUR:.*]] = load ptr, ptr %[[NORM_ITER]]
// LLVM:        %[[NORM_PREV:.*]] = getelementptr inbounds %struct.S, ptr %[[NORM_CUR]], i64 -1
// LLVM:        store ptr %[[NORM_PREV]], ptr %[[NORM_ITER]]
// LLVM:        call void @_ZN1SD1Ev(ptr {{.*}} %[[NORM_PREV]])
// LLVM:      ret void

// OGCG-LABEL: define {{.*}}@_Z46test_multi_dim_init_list_partial_array_cleanupv()
// OGCG:      %[[ARR:.*]] = alloca [2 x [2 x %struct.S]]
// OGCG:      %[[OUTER_END_A:.*]] = alloca ptr
// OGCG:      %[[ROW0_END_A:.*]] = alloca ptr
// OGCG:      store ptr %[[ARR]], ptr %[[OUTER_END_A]]
// OGCG:      store ptr %[[ARR]], ptr %[[ROW0_END_A]]
//
//            --- row 0: element 0, element 1 ---
// OGCG:      invoke void @_ZN1SC1Ev(ptr {{.*}} %[[ARR]])
// OGCG:        to label %{{.*}} unwind label %[[ROW0_LPAD:.*]]
//
// OGCG:      %[[ROW0_ELT1:.*]] = getelementptr inbounds %struct.S, ptr %[[ARR]], i64 1
// OGCG:      store ptr %[[ROW0_ELT1]], ptr %[[ROW0_END_A]]
// OGCG:      invoke void @_ZN1SC1Ev(ptr {{.*}} %[[ROW0_ELT1]])
// OGCG:        to label %{{.*}} unwind label %[[ROW0_LPAD]]
//
//            --- row 1: element 0, element 1 ---
// OGCG:      %[[ROW1_BEGIN:.*]] = getelementptr inbounds [2 x %struct.S], ptr %[[ARR]], i64 1
// OGCG:      store ptr %[[ROW1_BEGIN]], ptr %[[OUTER_END_A]]
// OGCG:      store ptr %[[ROW1_BEGIN]], ptr %[[ROW1_END_A:.*]]
// OGCG:      invoke void @_ZN1SC1Ev(ptr {{.*}} %[[ROW1_BEGIN]])
// OGCG:        to label %{{.*}} unwind label %[[ROW1_LPAD:.*]]
//
// OGCG:      %[[ROW1_ELT1:.*]] = getelementptr inbounds %struct.S, ptr %[[ROW1_BEGIN]], i64 1
// OGCG:      store ptr %[[ROW1_ELT1]], ptr %[[ROW1_END_A]]
// OGCG:      invoke void @_ZN1SC1Ev(ptr {{.*}} %[[ROW1_ELT1]])
// OGCG:        to label %[[CTOR_DONE:.*]] unwind label %[[ROW1_LPAD]]
//
//            --- normal (non-EH) cleanup: destroys all 4 elements ---
// OGCG:      [[CTOR_DONE]]:
// OGCG:      %[[FLAT_BEGIN:.*]] = getelementptr inbounds [2 x [2 x %struct.S]], ptr %[[ARR]], i32 0, i32 0, i32 0
// OGCG:      %[[FLAT_END:.*]] = getelementptr inbounds %struct.S, ptr %[[FLAT_BEGIN]], i64 4
// OGCG:      br label %[[NORM_BODY:.*]]
//
// OGCG:      [[NORM_BODY]]:
// OGCG:      %[[NORM_PAST:.*]] = phi ptr [ %[[FLAT_END]], %[[CTOR_DONE]] ], [ %[[NORM_PREV:.*]], %[[NORM_BODY]] ]
// OGCG:      %[[NORM_PREV]] = getelementptr inbounds %struct.S, ptr %[[NORM_PAST]], i64 -1
// OGCG:      call void @_ZN1SD1Ev(ptr {{.*}} %[[NORM_PREV]])
// OGCG:      %[[NORM_DONE:.*]] = icmp eq ptr %[[NORM_PREV]], %[[FLAT_BEGIN]]
// OGCG:      br i1 %[[NORM_DONE]], label %{{.*}}, label %[[NORM_BODY]]
//
//            --- row 0 EH cleanup (elementType S, no bitcast needed) ---
// OGCG:      [[ROW0_LPAD]]:
// OGCG:        landingpad { ptr, i32 }
// OGCG:          cleanup
// OGCG:        %[[ROW0_EH_END:.*]] = load ptr, ptr %[[ROW0_END_A]]
// OGCG:        %[[ROW0_EH_EMPTY:.*]] = icmp eq ptr %[[ARR]], %[[ROW0_EH_END]]
// OGCG:        br i1 %[[ROW0_EH_EMPTY]], label %[[ROW0_EH_DONE:.*]], label %[[ROW0_DTOR:.*]]
//
// OGCG:      [[ROW0_DTOR]]:
// OGCG:      %[[ROW0_DPAST:.*]] = phi ptr [ %[[ROW0_EH_END]], %[[ROW0_LPAD]] ], [ %[[ROW0_DPREV:.*]], %[[ROW0_DTOR]] ]
// OGCG:      %[[ROW0_DPREV]] = getelementptr inbounds %struct.S, ptr %[[ROW0_DPAST]], i64 -1
// OGCG:      call void @_ZN1SD1Ev(ptr {{.*}} %[[ROW0_DPREV]])
// OGCG:      %[[ROW0_DDONE:.*]] = icmp eq ptr %[[ROW0_DPREV]], %[[ARR]]
// OGCG:      br i1 %[[ROW0_DDONE]], label %[[ROW0_EH_DONE]], label %[[ROW0_DTOR]]
//
// OGCG:      [[ROW0_EH_DONE]]:
// OGCG:      br label %[[EHCLEANUP:.*]]
//
//            --- row 1 EH cleanup (elementType S, no bitcast needed) ---
// OGCG:      [[ROW1_LPAD]]:
// OGCG:        landingpad { ptr, i32 }
// OGCG:          cleanup
// OGCG:        %[[ROW1_EH_END:.*]] = load ptr, ptr %[[ROW1_END_A]]
// OGCG:        %[[ROW1_EH_EMPTY:.*]] = icmp eq ptr %[[ROW1_BEGIN]], %[[ROW1_EH_END]]
// OGCG:        br i1 %[[ROW1_EH_EMPTY]], label %[[ROW1_EH_DONE:.*]], label %[[ROW1_DTOR:.*]]
//
// OGCG:      [[ROW1_DTOR]]:
// OGCG:      %[[ROW1_DPAST:.*]] = phi ptr [ %[[ROW1_EH_END]], %[[ROW1_LPAD]] ], [ %[[ROW1_DPREV:.*]], %[[ROW1_DTOR]] ]
// OGCG:      %[[ROW1_DPREV]] = getelementptr inbounds %struct.S, ptr %[[ROW1_DPAST]], i64 -1
// OGCG:      call void @_ZN1SD1Ev(ptr {{.*}} %[[ROW1_DPREV]])
// OGCG:      %[[ROW1_DDONE:.*]] = icmp eq ptr %[[ROW1_DPREV]], %[[ROW1_BEGIN]]
// OGCG:      br i1 %[[ROW1_DDONE]], label %[[ROW1_EH_DONE]], label %[[ROW1_DTOR]]
//
// OGCG:      [[ROW1_EH_DONE]]:
// OGCG:      br label %[[EHCLEANUP]]
//
//            --- Classic-codegen does this in 2 steps/2 loops vs CIR just doing it as 1 loop.
// OGCG:      [[EHCLEANUP]]:
// OGCG:      %[[OUTER_EH_END:.*]] = load ptr, ptr %[[OUTER_END_A]]
// OGCG:      %[[OUTER_EH_BEGIN_BASE:.*]] = getelementptr inbounds [2 x %struct.S], ptr %[[ARR]], i64 0, i64 0
// OGCG:      %[[OUTER_EH_END_BASE:.*]] = getelementptr inbounds [2 x %struct.S], ptr %[[OUTER_EH_END]], i64 0, i64 0
// OGCG:      %[[OUTER_EH_EMPTY:.*]] = icmp eq ptr %[[OUTER_EH_BEGIN_BASE]], %[[OUTER_EH_END_BASE]]
// OGCG:      br i1 %[[OUTER_EH_EMPTY]], label %[[OUTER_EH_DONE:.*]], label %[[OUTER_DTOR:.*]]
//
// OGCG:      [[OUTER_DTOR]]:
// OGCG:      %[[OUTER_DPAST:.*]] = phi ptr [ %[[OUTER_EH_END_BASE]], %[[EHCLEANUP]] ], [ %[[OUTER_DPREV:.*]], %[[OUTER_DTOR]] ]
// OGCG:      %[[OUTER_DPREV]] = getelementptr inbounds %struct.S, ptr %[[OUTER_DPAST]], i64 -1
// OGCG:      call void @_ZN1SD1Ev(ptr {{.*}} %[[OUTER_DPREV]])
// OGCG:      %[[OUTER_DDONE:.*]] = icmp eq ptr %[[OUTER_DPREV]], %[[OUTER_EH_BEGIN_BASE]]
// OGCG:      br i1 %[[OUTER_DDONE]], label %[[OUTER_EH_DONE]], label %[[OUTER_DTOR]]
//
// OGCG:      [[OUTER_EH_DONE]]:
// OGCG:      br label %[[EH_RESUME:.*]]
//
// OGCG:      [[EH_RESUME]]:
// OGCG:      resume { ptr, i32 }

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
// CIR-BEFORE-LPP-LABEL: cir.func {{.*}}@_Z12Temp2InArrayv()
// CIR-BEFORE-LPP-NEXT:   %[[ARR:.*]] = cir.alloca "ct2" {{.*}}init : !cir.ptr<!cir.array<!rec_CausesTemp2 x 42>>
// CIR-BEFORE-LPP-NEXT:   %[[TMP:.*]] = cir.alloca "agg.tmp0" {{.*}} : !cir.ptr<!rec_Temp2>
// CIR-BEFORE-LPP-NEXT:   cir.array.ctor %[[ARR]] : !cir.ptr<!cir.array<!rec_CausesTemp2 x 42>> {
// CIR-BEFORE-LPP-NEXT:   ^bb0(%[[ARG:.*]]: !cir.ptr<!rec_CausesTemp2>):
// CIR-BEFORE-LPP-NEXT:     cir.call @_ZN5Temp2C1Ev(%[[TMP]])
// CIR-BEFORE-LPP-NEXT:     cir.cleanup.scope {
// CIR-BEFORE-LPP-NEXT:       %[[CURRENT:.*]] = cir.load {{.*}}%[[TMP]] : !cir.ptr<!rec_Temp2>, !rec_Temp2
// CIR-BEFORE-LPP-NEXT:       cir.call @_ZN11CausesTemp2C1E5Temp2(%[[ARG]], %[[CURRENT]])
// CIR-BEFORE-LPP-NEXT:       cir.yield
// CIR-BEFORE-LPP-NEXT:     } cleanup all {
// CIR-BEFORE-LPP-NEXT:       cir.call @_ZN5Temp2D1Ev(%[[TMP]]) nothrow
// CIR-BEFORE-LPP-NEXT:       cir.yield
// CIR-BEFORE-LPP-NEXT:     }
// CIR-BEFORE-LPP-NEXT:   } partial_dtor {
// CIR-BEFORE-LPP-NEXT:   ^bb0(%[[ARG]]: !cir.ptr<!rec_CausesTemp2>):
// CIR-BEFORE-LPP-NEXT:     cir.call @_ZN11CausesTemp2D1Ev(%[[ARG]]) nothrow : ({{.*}})
// CIR-BEFORE-LPP-NEXT:   }
// CIR-BEFORE-LPP-NEXT:   cir.cleanup.scope {
// CIR-BEFORE-LPP-NEXT:     cir.yield
// CIR-BEFORE-LPP-NEXT:   } cleanup all {
// CIR-BEFORE-LPP-NEXT:     cir.array.dtor %[[ARR]] : !cir.ptr<!cir.array<!rec_CausesTemp2 x 42>> {
// CIR-BEFORE-LPP-NEXT:     ^bb0(%[[ARG:.*]]: !cir.ptr<!rec_CausesTemp2>):
// CIR-BEFORE-LPP-NEXT:       cir.call @_ZN11CausesTemp2D1Ev(%[[ARG]]) nothrow : ({{.*}})
// CIR-BEFORE-LPP-NEXT:     }
// CIR-BEFORE-LPP-NEXT:     cir.yield
// CIR-BEFORE-LPP-NEXT:   }
// CIR-BEFORE-LPP-NEXT:   cir.return
// CIR-BEFORE-LPP-NEXT: }

// CIR-LABEL: cir.func {{.*}}@_Z12Temp2InArrayv()
// CIR:       %[[TMP:.*]] = cir.alloca "agg.tmp0" {{.*}}: !cir.ptr<!rec_Temp2>
// CIR:       %[[ARR_IDX:.*]] = cir.alloca "__array_idx" {{.*}}: !cir.ptr<!cir.ptr<!rec_CausesTemp2>>
// CIR:       cir.cleanup.scope {
// CIR-NEXT:    cir.do {
// CIR-NEXT:      %[[CURRENT:.*]] = cir.load %[[ARR_IDX]] : !cir.ptr<!cir.ptr<!rec_CausesTemp2>>, !cir.ptr<!rec_CausesTemp2>
// CIR-NEXT:      cir.call @_ZN5Temp2C1Ev(%[[TMP]])
// CIR-NEXT:      cir.cleanup.scope {
// CIR-NEXT:        cir.call @_ZN11CausesTemp2C1E5Temp2(%[[CURRENT]], %[[TMP]]) : ({{.*}}, !cir.ptr<!rec_Temp2> {llvm.align = 1 : i64, llvm.dereferenceable = 1 : i64, llvm.nofreeobj, llvm.noundef}) -> ()
// CIR-NEXT:        cir.yield
// CIR-NEXT:      } cleanup all {
// CIR-NEXT:        cir.call @_ZN5Temp2D1Ev(%[[TMP]]) nothrow
// CIR-NEXT:        cir.yield
// CIR-NEXT:      }
// CIR:           cir.yield
// CIR-NEXT:    } while {
// CIR:         }
// CIR-NEXT:    cir.yield
// CIR-NEXT:  } cleanup eh {
// CIR:           cir.do {
// CIR-NEXT:        %[[CURRENT:.*]] = cir.load %[[ARR_IDX]] : !cir.ptr<!cir.ptr<!rec_CausesTemp2>>, !cir.ptr<!rec_CausesTemp2>
// CIR-NEXT:        %[[NEG_1:.*]] = cir.const #cir.int<-1> : !s64i
// CIR-NEXT:        %[[STRIDE:.*]] = cir.ptr_stride inbounds %[[CURRENT]], %[[NEG_1]] : (!cir.ptr<!rec_CausesTemp2>, !s64i) -> !cir.ptr<!rec_CausesTemp2>
// CIR:             cir.call @_ZN11CausesTemp2D1Ev(%[[STRIDE]]) nothrow 
// CIR-NEXT:        cir.yield
// CIR-NEXT:      } while {
// CIR:           }
// CIR-NEXT:    }
// CIR-NEXT:    cir.yield
// CIR-NEXT:  }
// CIR-NEXT:  cir.cleanup.scope {
// CIR-NEXT:    cir.yield
// CIR-NEXT:  } cleanup all {
// CIR:         %[[ARR_IDX:.*]] = cir.alloca "__array_idx" {{.*}} : !cir.ptr<!cir.ptr<!rec_CausesTemp2>>
// CIR:         cir.do {
// CIR-NEXT:      %[[ARR_LOAD:.*]] = cir.load %[[ARR_IDX]] : !cir.ptr<!cir.ptr<!rec_CausesTemp2>>, !cir.ptr<!rec_CausesTemp2>
// CIR-NEXT:      %[[NEG_1:.*]] = cir.const #cir.int<-1> : !s64i
// CIR-NEXT:      %[[STRIDE:.*]] = cir.ptr_stride inbounds %[[ARR_LOAD]], %[[NEG_1]] : (!cir.ptr<!rec_CausesTemp2>, !s64i) -> !cir.ptr<!rec_CausesTemp2>
// CIR:           cir.call @_ZN11CausesTemp2D1Ev(%[[STRIDE]]) nothrow
// CIR-NEXT:      cir.yield
// CIR-NEXT:    } while {
// CIR:         }
// CIR-NEXT:    cir.yield
// CIR-NEXT:  }
// CIR-NEXT:  cir.return

// LLVM: define {{.*}}@_Z12Temp2InArrayv()
// LLVM: %[[TMP:.*]] = alloca %struct.Temp2
// LLVM: %[[ARR_IDX:.*]] = alloca ptr
// LLVM: br label %[[EMPTY:.*]]
// LLVM: [[EMPTY]]:
// LLVM: br label %[[CONSTRUCT_TEMP:.*]]
// LLVM: [[CONSTRUCT_TEMP]]:
// LLVM: invoke void @_ZN5Temp2C1Ev(ptr {{.*}}%[[TMP]])
// LLVM-NEXT:        to label %[[EMPTY2:.*]] unwind label %[[EXCEPT_TEMP:.*]]
// LLVM: [[EMPTY2]]:
// LLVM: br label %[[CONSTRUCT_CT:.*]]
// LLVM: [[CONSTRUCT_CT]]:
// LLVM: invoke void @_ZN11CausesTemp2C1E5Temp2(ptr {{.*}} %{{.*}}, ptr nofreeobj noundef align 1 dereferenceable(1) %[[TMP]])
// LLVM-NEXT:         to label %[[EMPTY3:.*]] unwind label %[[EXCEPT:.*]]
// LLVM: [[EMPTY3]]:
// LLVM: br label %[[DTOR_TEMP:.*]]
// LLVM: [[DTOR_TEMP]]:
// LLVM: call void @_ZN5Temp2D1Ev(ptr {{.*}} %[[TMP]])

// LLVM: [[EXCEPT]]:
// LLVM: br label %[[DO_DTOR:.*]]
// LLVM: [[DO_DTOR]]:
// LLVM: call void @_ZN5Temp2D1Ev(ptr {{.*}}%[[TMP]])

// LLVM: [[EXCEPT_TEMP]]:
// LLVM: br label %[[CHECK_TEMP:.*]]
// LLVM: [[CHECK_TEMP]]:
// LLVM: br i1 %{{.*}}, label %[[EMPTY4:.*]], 
// LLVM: [[EMPTY4]]:
// LLVM: br label %[[DTOR_TMP:.*]]
//
// LLVM: [[DTOR_TMP]]:
// LLVM: %[[DTOR_ELT:.*]] = getelementptr inbounds %struct.CausesTemp2, ptr %{{.*}}, i64 -1
// LLVM: call void @_ZN11CausesTemp2D1Ev(ptr {{.*}}%[[DTOR_ELT]])
//
// Array destruction:
// LLVM: %[[GET_ELT:.*]] = getelementptr inbounds %struct.CausesTemp2, ptr %{{.*}}, i64 -1
// LLVM: call void @_ZN11CausesTemp2D1Ev(ptr {{.*}}%[[GET_ELT]])

// OGCG-LABEL: define {{.*}}@_Z12Temp2InArrayv()
// OGCG: %[[TMP:.*]] = alloca %struct.Temp2
// OGCG: invoke void @_ZN5Temp2C1Ev(ptr {{.*}}%[[TMP]])
// OGCG-NEXT:         to label %[[TMP_CTD:.*]] unwind label %[[TMP_UNWIND:.*]]

// OGCG: [[TMP_CTD]]:
// OGCG-NEXT: invoke void @_ZN11CausesTemp2C1E5Temp2(ptr {{.*}}%{{.*}}, ptr nofreeobj noundef align 1 dereferenceable(1) %[[TMP]])
// OGCG-NEXT:      to label %[[CTD:.*]] unwind label %[[UNWIND:.*]]

// OGCG: [[CTD]]:
// OGCG-NEXT: call void @_ZN5Temp2D1Ev(ptr {{.*}}%[[TMP]])

// Array destruction is before cleanups.
// OGCG: %[[DTOR_ELT:.*]] = getelementptr inbounds %struct.CausesTemp2, ptr %{{.*}}, i64 -1
// OGCG: call void @_ZN11CausesTemp2D1Ev(ptr {{.*}}%[[DTOR_ELT]])

// OGCG: [[TMP_UNWIND]]:
// OGCG: br label %[[EH_CLEANUP:.*]]

// OGCG: [[UNWIND]]:
// OGCG: call void @_ZN5Temp2D1Ev(ptr {{.*}} %[[TMP]])
//
// OGCG: [[EH_CLEANUP]]:
// OGCG-NEXT: %[[IS_EMPTY:.*]] = icmp eq
// OGCG-NEXT: br i1 %[[IS_EMPTY]], label %{{.*}}, label %[[CLEANUP_DTOR:.*]]
//
// OGCG: [[CLEANUP_DTOR]]:
// OGCG: %[[DTOR_ELT:.*]] = getelementptr inbounds %struct.CausesTemp2, ptr %{{.*}}, i64 -1
// OGCG: call void @_ZN11CausesTemp2D1Ev(ptr {{.*}}%[[DTOR_ELT]])

struct Agg {
  int a;
  const char *b;
  S s;
};

void side_effect();

// Aggregate initialization has no ExprWithCleanups around the
// initializer. The partial-array EH cleanup still ends when
// initialization finishes. side_effect() is covered by the array
// variable's own destructor cleanup.
void test_partial_cleanup_covers_init_only() {
  Agg arr[2] = {{1, "a"}, {2, "b"}};
  side_effect();
}

// CIR-LABEL: cir.func {{.*}} @_Z37test_partial_cleanup_covers_init_onlyv()
// CIR:       cir.cleanup.scope {
// CIR:         cir.call @_ZN1SC1Ev
// CIR:         cir.call @_ZN1SC1Ev
// CIR-NOT:     cir.call @_Z11side_effectv()
// CIR:       } cleanup eh {
// CIR:         cir.if %{{.*}} {
// CIR:           cir.do {
// CIR:             cir.call @_ZN3AggD1Ev
// CIR:           } while {
// CIR:           }
// CIR:         }
// CIR:       }
// CIR:       cir.cleanup.scope {
// CIR:         cir.call @_Z11side_effectv()
// CIR:       } cleanup all {
// CIR:         cir.do {
// CIR:           cir.call @_ZN3AggD1Ev
// CIR:         } while {
// CIR:         }
// CIR:       }

// Both constructors unwind to the partial-array landing pad. The second
// constructor's normal successor reaches side_effect(), which unwinds to
// the full-array destructor.
// LLVM-LABEL: define {{.*}} @_Z37test_partial_cleanup_covers_init_onlyv()
// LLVM:         invoke void @_ZN1SC1Ev(ptr {{.*}})
// LLVM:           to label %[[CONT1:.*]] unwind label %[[INIT_LPAD:.*]]
// LLVM:       [[CONT1]]:
// LLVM:         invoke void @_ZN1SC1Ev(ptr {{.*}})
// LLVM:           to label %[[CONT2:.*]] unwind label %[[INIT_LPAD]]
// LLVM:       [[CONT2]]:
// LLVM:         br label %[[SIDE:.*]]
// LLVM-NOT:     @_Z11side_effectv()
// LLVM:       [[INIT_LPAD]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:           cleanup
// LLVM:         icmp ne ptr %{{.*}}, %{{.*}}
// LLVM:         call void @_ZN3AggD1Ev(ptr {{.*}})
// LLVM:         resume { ptr, i32 }
// LLVM:       [[SIDE]]:
// LLVM:         invoke void @_Z11side_effectv()
// LLVM:           to label %{{.*}} unwind label %[[FULL_LPAD:.*]]
// LLVM:         call void @_ZN3AggD1Ev(ptr {{.*}})
// LLVM:       [[FULL_LPAD]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:           cleanup
// LLVM:         call void @_ZN3AggD1Ev(ptr {{.*}})
// LLVM:         resume { ptr, i32 }

// The second constructor's continuation calls side_effect(). Original
// codegen emits that normal path before the landing pads.
// OGCG-LABEL: define {{.*}} @_Z37test_partial_cleanup_covers_init_onlyv()
// OGCG:         invoke void @_ZN1SC1Ev(ptr {{.*}})
// OGCG:           to label %[[CONT1:.*]] unwind label %[[INIT_LPAD:.*]]
// OGCG:       [[CONT1]]:
// OGCG:         invoke void @_ZN1SC1Ev(ptr {{.*}})
// OGCG:           to label %[[CONT2:.*]] unwind label %[[INIT_LPAD]]
// OGCG:       [[CONT2]]:
// OGCG:         invoke void @_Z11side_effectv()
// OGCG:           to label %{{.*}} unwind label %[[FULL_LPAD:.*]]
// OGCG:         call void @_ZN3AggD1Ev(ptr {{.*}})
// OGCG:       [[INIT_LPAD]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:           cleanup
// OGCG:         icmp eq ptr %{{.*}}, %{{.*}}
// OGCG:         call void @_ZN3AggD1Ev(ptr {{.*}})
// OGCG:       [[FULL_LPAD]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:           cleanup
// OGCG:         call void @_ZN3AggD1Ev(ptr {{.*}})
// OGCG:         resume { ptr, i32 }

