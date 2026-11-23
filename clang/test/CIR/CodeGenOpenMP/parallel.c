// RUN: %clang_cc1 -fopenmp -triple x86_64-linux-gnu -emit-cir -fclangir %s -o - | FileCheck %s

void before(int);
void during(int);
void after(int);

void emit_simple_parallel() {
  // CHECK: cir.func{{.*}}@emit_simple_parallel
  int i = 5;
  before(i);
  // CHECK: %[[I_LOAD:.*]] = cir.load{{.*}}
  // CHECK-NEXT: cir.call @before(%[[I_LOAD]])

#pragma omp parallel
  {}
  // CHECK-NEXT: omp.parallel {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
#pragma omp parallel
  {
    during(i);
  }
  // CHECK-NEXT: omp.parallel {
  // CHECK-NEXT: {{.*}} = cir.load align(4) %{{.*}} : !cir.ptr<!s32i>, !s32i
  // CHECK-NEXT: cir.call @during(%{{.*}}) : (!s32i {{.*}}) -> ()
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

  after(i);
  // CHECK: %[[I_LOAD:.*]] = cir.load{{.*}}
  // CHECK-NEXT: cir.call @after(%[[I_LOAD]])
}

void parallel_with_operations() {
  // CHECK: cir.func{{.*}}@parallel_with_operations
  int a, b;
  // CHECK-NEXT: cir.alloca "a"
  // CHECK-NEXT: cir.alloca "b"
#pragma omp parallel
  {
   a = a + 1;
   b = b + 1;
  }
  // CHECK-NEXT: omp.parallel {
  // CHECK-NEXT: cir.load align(4) %{{.*}}
  // CHECK-NEXT: cir.const #cir.int<1> : !s32i
  // CHECK-NEXT: cir.add nsw %{{.*}}, %{{.*}} : !s32i
  // CHECK-NEXT: cir.store align(4) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
  // CHECK-NEXT: cir.load align(4) %{{.*}}
  // CHECK-NEXT: cir.const #cir.int<1> : !s32i
  // CHECK-NEXT: cir.add nsw %{{.*}}, %{{.*}} : !s32i
  // CHECK-NEXT: cir.store align(4) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
}
void proc_bind_parallel() {
  // CHECK: cir.func{{.*}}@proc_bind_parallel
#pragma omp parallel proc_bind(master)
  {}
  // CHECK-NEXT: omp.parallel proc_bind(master) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
#pragma omp parallel proc_bind(close)
  {}
  // CHECK-NEXT: omp.parallel proc_bind(close) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
#pragma omp parallel proc_bind(spread)
  {}
  // CHECK-NEXT: omp.parallel proc_bind(spread) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
#pragma omp parallel proc_bind(primary)
  {}
  // CHECK-NEXT: omp.parallel proc_bind(primary) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
#pragma omp parallel proc_bind(default)
  {}
  // CHECK-NEXT: omp.parallel {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
}

void if_parallel() {
  // CHECK: cir.func{{.*}}@if_parallel

  int validCondition = 10;
  int invalidCondition = 0;
  void *nullPtr = ((void *)0);

  // CHECK-NEXT: %[[VALID_CONDITION_ADDR:.*]] = cir.alloca "validCondition"
  // CHECK-NEXT: %[[INVALID_CONDITION_ADDR:.*]] = cir.alloca "invalidCondition"
  // CHECK-NEXT: %[[NULL_ADDR:.*]] = cir.alloca "nullPtr"

  #pragma omp parallel if (1)
  {}
  // CHECK: %[[ONE_U1:.*]] = cir.const #cir.int<1> : !cir.int<u, 1>
  // CHECK-NEXT: %[[ONE_I1:.*]] = cir.builtin_int_cast %[[ONE_U1]]
  // CHECK-NEXT: omp.parallel if(%[[ONE_I1]]) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

#pragma omp parallel if (validCondition)
  {}
  // CHECK-NEXT: %[[VALID_CONDITION_PTR:.*]] = cir.load align(4) %[[VALID_CONDITION_ADDR]]
  // CHECK-NEXT: %[[VALID_CONDITION_BOOL:.*]] = cir.cast int_to_bool %[[VALID_CONDITION_PTR]]
  // CHECK-NEXT: %[[VALID_CONDITION_U1:.*]] = cir.cast bool_to_int %[[VALID_CONDITION_BOOL]]
  // CHECK-NEXT: %[[VALID_CONDITION_I1:.*]] = cir.builtin_int_cast %[[VALID_CONDITION_U1]]
  // CHECK-NEXT: omp.parallel if(%[[VALID_CONDITION_I1]]) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

#pragma omp parallel if (nullPtr)
  {}
  // CHECK-NEXT: %[[NULL_PTR:.*]] = cir.load align(8) %[[NULL_ADDR]]
  // CHECK-NEXT: %[[NULL_BOOL:.*]] = cir.cast ptr_to_bool %[[NULL_PTR]]
  // CHECK-NEXT: %[[NULL_U1:.*]] = cir.cast bool_to_int %[[NULL_BOOL]]
  // CHECK-NEXT: %[[NULL_I1:.*]] = cir.builtin_int_cast %[[NULL_U1]]
  // CHECK-NEXT: omp.parallel if(%[[NULL_I1]]) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

#pragma omp parallel if (invalidCondition) 
  {}
  // CHECK-NEXT: %[[INVALID_CONDITION_PTR:.*]] = cir.load align(4) %[[INVALID_CONDITION_ADDR]]
  // CHECK-NEXT: %[[INVALID_CONDITION_BOOL:.*]] = cir.cast int_to_bool %[[INVALID_CONDITION_PTR]]
  // CHECK-NEXT: %[[INVALID_CONDITION_U1:.*]] = cir.cast bool_to_int %[[INVALID_CONDITION_BOOL]]
  // CHECK-NEXT: %[[INVALID_CONDITION_I1:.*]] = cir.builtin_int_cast %[[INVALID_CONDITION_U1]]
  // CHECK-NEXT: omp.parallel if(%[[INVALID_CONDITION_I1]]) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

#pragma omp parallel if (parallel: validCondition)
  {}
  // CHECK-NEXT: %[[VALID_CONDITION_DIRECTIVE_PTR:.*]] = cir.load align(4) %[[VALID_CONDITION_ADDR]]
  // CHECK-NEXT: %[[VALID_CONDITION_DIRECTIVE_BOOL:.*]] = cir.cast int_to_bool %[[VALID_CONDITION_DIRECTIVE_PTR]]
  // CHECK-NEXT: %[[VALID_CONDITION_DIRECTIVE_U1:.*]] = cir.cast bool_to_int %[[VALID_CONDITION_DIRECTIVE_BOOL]]
  // CHECK-NEXT: %[[VALID_CONDITION_DIRECTIVE_I1:.*]] = cir.builtin_int_cast %[[VALID_CONDITION_DIRECTIVE_U1]]
  // CHECK-NEXT: omp.parallel if(%[[VALID_CONDITION_DIRECTIVE_I1]]) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

#pragma omp parallel if (parallel: invalidCondition)
  {}
  // CHECK-NEXT: %[[INVALID_CONDITION_DIRECTIVE_PTR:.*]] = cir.load align(4) %[[INVALID_CONDITION_ADDR]]
  // CHECK-NEXT: %[[INVALID_CONDITION_DIRECTIVE_BOOL:.*]] = cir.cast int_to_bool %[[INVALID_CONDITION_DIRECTIVE_PTR]]
  // CHECK-NEXT: %[[INVALID_CONDITION_DIRECTIVE_U1:.*]] = cir.cast bool_to_int %[[INVALID_CONDITION_DIRECTIVE_BOOL]]
  // CHECK-NEXT: %[[INVALID_CONDITION_DIRECTIVE_I1:.*]] = cir.builtin_int_cast %[[INVALID_CONDITION_DIRECTIVE_U1]]
  // CHECK-NEXT: omp.parallel if(%[[INVALID_CONDITION_DIRECTIVE_I1]]) {
}

void num_threads_parallel() {
  // CHECK: cir.func{{.*}}@num_threads_parallel

  int numThreads = 4;

  // CHECK-NEXT: %[[NUM_THREADS_ADDR:.*]] = cir.alloca "numThreads"
  // CHECK-NEXT: %[[CONST_4:.*]] = cir.const #cir.int<4>
  // CHECK-NEXT: cir.store align(4) %[[CONST_4]], %[[NUM_THREADS_ADDR]]
  #pragma omp parallel num_threads(16)
  {}
  // CHECK-NEXT: %[[CONST_16:.*]] = cir.const #cir.int<16>
  // CHECK-NEXT: %[[CONST_16_I32:.*]] = cir.builtin_int_cast %[[CONST_16]]
  // CHECK-NEXT: omp.parallel num_threads(%[[CONST_16_I32]] : i32) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

  #pragma omp parallel num_threads(numThreads) 
  {}
  // CHECK-NEXT: %[[NUM_THREADS_PTR:.*]] = cir.load align(4) %[[NUM_THREADS_ADDR]]
  // CHECK-NEXT: %[[NUM_THREADS_I32:.*]] = cir.builtin_int_cast %[[NUM_THREADS_PTR]]
  // CHECK-NEXT: omp.parallel num_threads(%[[NUM_THREADS_I32]] : i32) {
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
}

void shared_parallel() {
  // CHECK: cir.func{{.*}}@shared_parallel
  int a;
  // CHECK-NEXT: %[[A_ADDR:.*]] = cir.alloca "a"
#pragma omp parallel shared(a)
  {
    a = a + 1;
  }
  // CHECK-NEXT: omp.parallel {
  // CHECK-NEXT: %[[A_LOAD:.*]] = cir.load align(4) %[[A_ADDR]]
  // CHECK-NEXT: %[[ONE:.*]] = cir.const #cir.int<1> : !s32i
  // CHECK-NEXT: %[[ADD:.*]] = cir.add nsw %[[A_LOAD]], %[[ONE]] : !s32i
  // CHECK-NEXT: cir.store align(4) %[[ADD]], %[[A_ADDR]] : !s32i, !cir.ptr<!s32i>
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
}

void aux_private_parallel(int x) {
  // CHECK: cir.func{{.*}}@aux_private_parallel

  // CHECK-NEXT: %[[FUNC_X_ADDR:.*]] = cir.alloca "x"
  // CHECK-NEXT: cir.store %arg0, %[[FUNC_X_ADDR]]
  #pragma omp parallel private(x)
  {
    x = 20;
  }
  // CHECK-NEXT: omp.parallel private(@[[FUNC_X_PRIVATIZER:.*]] %[[FUNC_X_ADDR]] -> %[[PRIV_X_ADDR:.*]] {{.*}}) {
  // CHECK-NEXT: %[[AUX_ONE_ADDR:.*]] = cir.const #cir.int<20>
  // CHECK-NEXT: cir.store align(4) %[[AUX_ONE_ADDR]], %[[PRIV_X_ADDR]]
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

  // CHECK: omp.private {type = private} @[[FUNC_X_PRIVATIZER]]
}

void private_parallel() {
  // CHECK: cir.func{{.*}}@private_parallel

  int x = 10;
  int y = 50;

  // CHECK-NEXT: %[[X_LOCAL_ADDR:.*]] = cir.alloca "x"
  // CHECK-NEXT: %[[Y_LOCAL_ADDR:.*]] = cir.alloca "y"
  // CHECK-NEXT: %[[CONST_10_ADDR:.*]] = cir.const #cir.int<10>
  // CHECK-NEXT: cir.store align(4) %[[CONST_10_ADDR]], %[[X_LOCAL_ADDR]]
  // CHECK-NEXT: %[[CONST_50_ADDR:.*]] = cir.const #cir.int<50>
  // CHECK-NEXT: cir.store align(4) %[[CONST_50_ADDR]], %[[Y_LOCAL_ADDR]]
  #pragma omp parallel private(x)
  {
    x = 20;
  }
  // CHECK-NEXT: omp.parallel private(@[[X_PRIVATIZER_1:.*]] %[[X_LOCAL_ADDR]] -> %[[X_PRIV_ADDR:.*]] {{.*}}) {
  // CHECK-NEXT: %[[CONST_20_ADDR:.*]] = cir.const #cir.int<20>
  // CHECK-NEXT: cir.store align(4) %[[CONST_20_ADDR]], %[[X_PRIV_ADDR]]
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

  #pragma omp parallel private(x, y)
  {
    x = 20;
    y = 50;
  }
  // CHECK-NEXT: omp.parallel private(@[[X_PRIVATIZER_2:.*]] %[[X_LOCAL_ADDR]] -> %[[X_PRIV_ADDR:.*]], @[[Y_PRIVATIZER_0:.*]] %[[Y_LOCAL_ADDR]] -> %[[Y_PRIV_ADDR:.*]] : {{.*}}) {
  // CHECK-NEXT: %[[CONST_20_ADDR:.*]] = cir.const #cir.int<20>
  // CHECK-NEXT: cir.store align(4) %[[CONST_20_ADDR]], %[[X_PRIV_ADDR]]
  // CHECK-NEXT: %[[CONST_50_ADDR:.*]] = cir.const #cir.int<50>
  // CHECK-NEXT: cir.store align(4) %[[CONST_50_ADDR]], %[[Y_PRIV_ADDR]]
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

  #pragma omp parallel private(x)
  {
    x = 20;
    #pragma omp parallel private(x, y)
    {
      x = 30;
      y = 100;
    }
    x = 20;
    y = 50;
  }
  // CHECK-NEXT: omp.parallel private(@[[X_PRIVATIZER_3:.*]] %[[X_LOCAL_ADDR]] -> %[[X_PRIV_ADDR:.*]] : {{.*}}) {
  // CHECK-NEXT: %[[CONST_20_ADDR:.*]] = cir.const #cir.int<20>
  // CHECK-NEXT: cir.store align(4) %[[CONST_20_ADDR]], %[[X_PRIV_ADDR]]
  // CHECK-NEXT: omp.parallel private(@[[X_PRIVATIZER_4:.*]] %[[X_PRIV_ADDR]] -> %[[X_INNER_PRIV_ADDR:.*]], @[[Y_PRIVATIZER_1:.*]] %[[Y_LOCAL_ADDR]] -> %[[Y_INNER_PRIV_ADDR:.*]] : {{.*}}) {
  // CHECK-NEXT: %[[CONST_30_ADDR:.*]] = cir.const #cir.int<30>
  // CHECK-NEXT: cir.store align(4) %[[CONST_30_ADDR]], %[[X_INNER_PRIV_ADDR]]
  // CHECK-NEXT: %[[CONST_100_ADDR:.*]] = cir.const #cir.int<100>
  // CHECK-NEXT: cir.store align(4) %[[CONST_100_ADDR]], %[[Y_INNER_PRIV_ADDR]]
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }
  // CHECK-NEXT: %[[CONST_20_ADDR:.*]] = cir.const #cir.int<20>
  // CHECK-NEXT: cir.store align(4) %[[CONST_20_ADDR]], %[[X_PRIV_ADDR]]
  // CHECK-NEXT: %[[CONST_50_ADDR:.*]] = cir.const #cir.int<50> 
  // CHECK-NEXT: cir.store align(4) %[[CONST_50_ADDR]], %[[Y_LOCAL_ADDR]]
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

  aux_private_parallel(x);
  #pragma omp parallel private(x)
  {
    x = 30;
    aux_private_parallel(x);
  }
  // CHECK-NEXT: %[[X_PARAM_ADDR:.*]] = cir.load align(4) %[[X_LOCAL_ADDR]]
  // CHECK-NEXT: cir.call @aux_private_parallel(%[[X_PARAM_ADDR]])
  // CHECK-NEXT: omp.parallel private(@[[X_PRIVATIZER_5:.*]] %[[X_LOCAL_ADDR]] -> %[[X_PRIV_ADDR:.*]] : {{.*}})
  // CHECK-NEXT: %[[CONST_30_ADDR:.*]] = cir.const #cir.int<30>
  // CHECK-NEXT: cir.store align(4) %[[CONST_30_ADDR]], %[[X_PRIV_ADDR]]
  // CHECK-NEXT: %[[X_CALL_ADDR:.*]] = cir.load align(4) %[[X_PRIV_ADDR]]
  // CHECK-NEXT: cir.call @aux_private_parallel(%[[X_CALL_ADDR]])
  // CHECK-NEXT: omp.terminator
  // CHECK-NEXT: }

  // CHECK-NEXT: cir.return
  // CHECK-NEXT: }
  // CHECK-NEXT: omp.private {type = private} @[[X_PRIVATIZER_1]]
  // CHECK-NEXT: omp.private {type = private} @[[X_PRIVATIZER_2]]
  // CHECK-NEXT: omp.private {type = private} @[[Y_PRIVATIZER_0]]
  // CHECK-NEXT: omp.private {type = private} @[[X_PRIVATIZER_3]]
  // CHECK-NEXT: omp.private {type = private} @[[X_PRIVATIZER_4]]
  // CHECK-NEXT: omp.private {type = private} @[[Y_PRIVATIZER_1]]
  // CHECK-NEXT: omp.private {type = private} @[[X_PRIVATIZER_5]]
}
