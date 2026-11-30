// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefixes=CHECK,LLVM
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=CHECK,OGCG

void use(int);

// CHECK-LABEL: define {{.*}} @_Z13unroll_enablei(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_ENABLE:[0-9]+]]
void unroll_enable(int n) {
#pragma unroll
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z12unroll_counti(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_COUNT:[0-9]+]]
void unroll_count(int n) {
#pragma unroll 4
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z8nounrolli(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_NOUNROLL:[0-9]+]]
void nounroll(int n) {
#pragma nounroll
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z11unroll_fullv(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_FULL:[0-9]+]]
void unroll_full() {
#pragma clang loop unroll(full) vectorize_width(4)
  for (int i = 0; i < 8; ++i)
    use(i);
}

template <int N> void unroll_template(int n) {
#pragma unroll N
  for (int i = 0; i < n; ++i)
    use(i);
}
template void unroll_template<8>(int);
// CHECK-LABEL: define {{.*}} @_Z15unroll_templateILi8EEvi(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_TEMPLATE:[0-9]+]]

// CHECK-LABEL: define {{.*}} @_Z12unroll_whilei(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_WHILE:[0-9]+]]
void unroll_while(int n) {
  int i = 0;
#pragma unroll 2
  while (i < n)
    use(i++);
}

// CHECK-LABEL: define {{.*}} @_Z9unroll_doi(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_DO:[0-9]+]]
void unroll_do(int n) {
  int i = 0;
#pragma unroll 2
  do
    use(i++);
  while (i < n);
}

// CHECK-LABEL: define {{.*}} @_Z12unroll_rangeRA16_i(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_RANGE:[0-9]+]]
void unroll_range(int (&arr)[16]) {
#pragma unroll 2
  for (int x : arr)
    use(x);
}

// CHECK-LABEL: define {{.*}} @_Z15unroll_continuei(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_CONTINUE:[0-9]+]]
void unroll_continue(int n) {
#pragma unroll 4
  for (int i = 0; i < n; ++i) {
    if (i % 2)
      continue;
    use(i);
  }
}

// CHECK-LABEL: define {{.*}} @_Z14unroll_and_jami(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_AND_JAM:[0-9]+]]
void unroll_and_jam(int n) {
#pragma unroll_and_jam 2
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z15vectorize_widthi(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_VECTORIZE_WIDTH:[0-9]+]]
void vectorize_width(int n) {
#pragma clang loop vectorize_width(4) interleave_count(2)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z17vectorize_disablei(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_VECTORIZE_DISABLE:[0-9]+]]
void vectorize_disable(int n) {
#pragma clang loop vectorize(disable) interleave(disable)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z19vectorize_predicatei(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_VECTORIZE_PREDICATE:[0-9]+]]
void vectorize_predicate(int n) {
#pragma clang loop vectorize_predicate(enable)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z29distribute_and_unroll_disablei(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_DISTRIBUTE_AND_UNROLL_DISABLE:[0-9]+]]
void distribute_and_unroll_disable(int n) {
#pragma clang loop distribute(enable) unroll(disable)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z35distribute_disable_and_unroll_counti(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_DISTRIBUTE_DISABLE_AND_UNROLL_COUNT:[0-9]+]]
void distribute_disable_and_unroll_count(int n) {
#pragma clang loop distribute(disable) unroll_count(4)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z8pipelinei(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_PIPELINE:[0-9]+]]
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_PIPELINE_2:[0-9]+]]
void pipeline(int n) {
#pragma clang loop pipeline(disable)
  for (int i = 0; i < n; ++i)
    use(i);
#pragma clang loop pipeline_initiation_interval(10)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z19licm_and_code_aligni(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_LICM_AND_CODE_ALIGN:[0-9]+]]
void licm_and_code_align(int n) {
#pragma clang loop licm(disable)
  [[clang::code_align(32)]] for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z8no_hintsi(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_NO_HINTS:[0-9]+]]
void no_hints(int n) {
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z20vectorize_and_unrolli(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_VECTORIZE_AND_UNROLL:[0-9]+]]
void vectorize_and_unroll(int n) {
#pragma clang loop vectorize_width(4) unroll_count(2)
  for (int i = 0; i < n; ++i)
    use(i);
}

// Without vectorize.enable, the follow-up is appended to the loop itself.
// CHECK-LABEL: define {{.*}} @_Z21interleave_and_unrolli(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_INTERLEAVE_AND_UNROLL:[0-9]+]]
void interleave_and_unroll(int n) {
#pragma clang loop interleave_count(2) unroll_count(4)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z36distribute_vectorize_unroll_pipelinei(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_DISTRIBUTE_VECTORIZE_UNROLL_PIPELINE:[0-9]+]]
void distribute_vectorize_unroll_pipeline(int n) {
#pragma clang loop distribute(enable) vectorize(enable) unroll_count(4) pipeline_initiation_interval(10)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z25unroll_and_jam_and_unrolli(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_AND_JAM_AND_UNROLL:[0-9]+]]
void unroll_and_jam_and_unroll(int n) {
#pragma unroll_and_jam 2
#pragma clang loop unroll_count(4)
  for (int i = 0; i < n; ++i)
    use(i);
}

// pipeline(disable) only goes to the follow-up, which has no transformation
// and is dropped.
// CHECK-LABEL: define {{.*}} @_Z19unroll_and_pipelinei(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_AND_PIPELINE:[0-9]+]]
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_UNROLL_AND_PIPELINE_2:[0-9]+]]
void unroll_and_pipeline(int n) {
#pragma clang loop unroll_count(4) pipeline_initiation_interval(10)
  for (int i = 0; i < n; ++i)
    use(i);
#pragma clang loop unroll_count(4) pipeline(disable)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: define {{.*}} @_Z24full_unroll_drops_othersv(
// CHECK: br {{.*}}, !llvm.loop ![[LOOP_FULL_UNROLL_DROPS_OTHERS:[0-9]+]]
void full_unroll_drops_others() {
#pragma clang loop unroll(full) vectorize(enable) distribute(enable)
  for (int i = 0; i < 8; ++i)
    use(i);
}

// CHECK-DAG: ![[MUSTPROGRESS:[0-9]+]] = !{!"llvm.loop.mustprogress"}
// CHECK-DAG: ![[UNROLL_ENABLE:[0-9]+]] = !{!"llvm.loop.unroll.enable"}
// CHECK-DAG: ![[LOOP_UNROLL_ENABLE]] = distinct !{![[LOOP_UNROLL_ENABLE]], ![[MUSTPROGRESS]], ![[UNROLL_ENABLE]]}
// CHECK-DAG: ![[UNROLL_COUNT_4:[0-9]+]] = !{!"llvm.loop.unroll.count", i32 4}
// CHECK-DAG: ![[LOOP_UNROLL_COUNT]] = distinct !{![[LOOP_UNROLL_COUNT]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_4]]}
// CHECK-DAG: ![[UNROLL_DISABLE:[0-9]+]] = !{!"llvm.loop.unroll.disable"}
// CHECK-DAG: ![[LOOP_NOUNROLL]] = distinct !{![[LOOP_NOUNROLL]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]]}
// CHECK-DAG: ![[UNROLL_FULL:[0-9]+]] = !{!"llvm.loop.unroll.full"}
// CHECK-DAG: ![[LOOP_UNROLL_FULL]] = distinct !{![[LOOP_UNROLL_FULL]], ![[MUSTPROGRESS]], ![[UNROLL_FULL]]}
// CHECK-DAG: ![[UNROLL_COUNT_8:[0-9]+]] = !{!"llvm.loop.unroll.count", i32 8}
// CHECK-DAG: ![[LOOP_UNROLL_TEMPLATE]] = distinct !{![[LOOP_UNROLL_TEMPLATE]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_8]]}
// CHECK-DAG: ![[UNROLL_COUNT_2:[0-9]+]] = !{!"llvm.loop.unroll.count", i32 2}
// CHECK-DAG: ![[LOOP_UNROLL_WHILE]] = distinct !{![[LOOP_UNROLL_WHILE]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_2]]}
// CHECK-DAG: ![[LOOP_UNROLL_DO]] = distinct !{![[LOOP_UNROLL_DO]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_2]]}
// CHECK-DAG: ![[LOOP_UNROLL_RANGE]] = distinct !{![[LOOP_UNROLL_RANGE]], ![[UNROLL_COUNT_2]]}
// CHECK-DAG: ![[LOOP_UNROLL_CONTINUE]] = distinct !{![[LOOP_UNROLL_CONTINUE]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_4]]}
// CHECK-DAG: ![[UNROLL_AND_JAM_COUNT_2:[0-9]+]] = !{!"llvm.loop.unroll_and_jam.count", i32 2}
// CHECK-DAG: ![[LOOP_UNROLL_AND_JAM]] = distinct !{![[LOOP_UNROLL_AND_JAM]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]], ![[UNROLL_AND_JAM_COUNT_2]]}
// CHECK-DAG: ![[VECTORIZE_ENABLE:[0-9]+]] = !{!"llvm.loop.vectorize.enable"}
// CHECK-DAG: ![[VECTORIZE_SCALABLE_DISABLE:[0-9]+]] = !{!"llvm.loop.vectorize.scalable.disable"}
// CHECK-DAG: ![[VECTORIZE_WIDTH_4:[0-9]+]] = !{!"llvm.loop.vectorize.width", i32 4}
// CHECK-DAG: ![[INTERLEAVE_COUNT_2:[0-9]+]] = !{!"llvm.loop.interleave.count", i32 2}
// LLVM-DAG: ![[LOOP_VECTORIZE_WIDTH]] = distinct !{![[LOOP_VECTORIZE_WIDTH]], ![[MUSTPROGRESS]], ![[VECTORIZE_ENABLE]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[VECTORIZE_WIDTH_4]], ![[INTERLEAVE_COUNT_2]], ![[UNROLL_DISABLE]]}
// OGCG-DAG: ![[LOOP_VECTORIZE_WIDTH]] = distinct !{![[LOOP_VECTORIZE_WIDTH]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]], ![[VECTORIZE_WIDTH_4]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[INTERLEAVE_COUNT_2]], ![[VECTORIZE_ENABLE]]}
// CHECK-DAG: ![[VECTORIZE_WIDTH_1:[0-9]+]] = !{!"llvm.loop.vectorize.width", i32 1}
// CHECK-DAG: ![[INTERLEAVE_COUNT_1:[0-9]+]] = !{!"llvm.loop.interleave.count", i32 1}
// LLVM-DAG: ![[LOOP_VECTORIZE_DISABLE]] = distinct !{![[LOOP_VECTORIZE_DISABLE]], ![[MUSTPROGRESS]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[VECTORIZE_WIDTH_1]], ![[INTERLEAVE_COUNT_1]], ![[UNROLL_DISABLE]]}
// OGCG-DAG: ![[LOOP_VECTORIZE_DISABLE]] = distinct !{![[LOOP_VECTORIZE_DISABLE]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]], ![[VECTORIZE_WIDTH_1]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[INTERLEAVE_COUNT_1]]}
// CHECK-DAG: ![[VECTORIZE_PREDICATE_ENABLE:[0-9]+]] = !{!"llvm.loop.vectorize.predicate.enable"}
// LLVM-DAG: ![[LOOP_VECTORIZE_PREDICATE]] = distinct !{![[LOOP_VECTORIZE_PREDICATE]], ![[MUSTPROGRESS]], ![[VECTORIZE_ENABLE]], ![[VECTORIZE_PREDICATE_ENABLE]], ![[UNROLL_DISABLE]]}
// OGCG-DAG: ![[LOOP_VECTORIZE_PREDICATE]] = distinct !{![[LOOP_VECTORIZE_PREDICATE]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]], ![[VECTORIZE_PREDICATE_ENABLE]], ![[VECTORIZE_ENABLE]]}
// CHECK-DAG: ![[DISTRIBUTE_ENABLE:[0-9]+]] = !{!"llvm.loop.distribute.enable"}
// CHECK-DAG: ![[LOOP_DISTRIBUTE_AND_UNROLL_DISABLE]] = distinct !{![[LOOP_DISTRIBUTE_AND_UNROLL_DISABLE]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]], ![[DISTRIBUTE_ENABLE]]}
// CHECK-DAG: ![[DISTRIBUTE_DISABLE:[0-9]+]] = !{!"llvm.loop.distribute.disable"}
// LLVM-DAG: ![[LOOP_DISTRIBUTE_DISABLE_AND_UNROLL_COUNT]] = distinct !{![[LOOP_DISTRIBUTE_DISABLE_AND_UNROLL_COUNT]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_4]], ![[DISTRIBUTE_DISABLE]]}
// OGCG-DAG: ![[LOOP_DISTRIBUTE_DISABLE_AND_UNROLL_COUNT]] = distinct !{![[LOOP_DISTRIBUTE_DISABLE_AND_UNROLL_COUNT]], ![[MUSTPROGRESS]], ![[DISTRIBUTE_DISABLE]], ![[UNROLL_COUNT_4]]}
// CHECK-DAG: ![[PIPELINE_DISABLE_TRUE:[0-9]+]] = !{!"llvm.loop.pipeline.disable", i1 true}
// CHECK-DAG: ![[LOOP_PIPELINE]] = distinct !{![[LOOP_PIPELINE]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]], ![[PIPELINE_DISABLE_TRUE]]}
// CHECK-DAG: ![[PIPELINE_INITIATIONINTERVAL_10:[0-9]+]] = !{!"llvm.loop.pipeline.initiationinterval", i32 10}
// CHECK-DAG: ![[LOOP_PIPELINE_2]] = distinct !{![[LOOP_PIPELINE_2]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]], ![[PIPELINE_INITIATIONINTERVAL_10]]}
// CHECK-DAG: ![[ALIGN_32:[0-9]+]] = !{!"llvm.loop.align", i32 32}
// CHECK-DAG: ![[LICM_DISABLE:[0-9]+]] = !{!"llvm.licm.disable"}
// LLVM-DAG: ![[LOOP_LICM_AND_CODE_ALIGN]] = distinct !{![[LOOP_LICM_AND_CODE_ALIGN]], ![[MUSTPROGRESS]], ![[ALIGN_32]], ![[UNROLL_DISABLE]], ![[LICM_DISABLE]]}
// OGCG-DAG: ![[LOOP_LICM_AND_CODE_ALIGN]] = distinct !{![[LOOP_LICM_AND_CODE_ALIGN]], ![[MUSTPROGRESS]], ![[LICM_DISABLE]], ![[ALIGN_32]], ![[UNROLL_DISABLE]]}
// CHECK-DAG: ![[LOOP_NO_HINTS]] = distinct !{![[LOOP_NO_HINTS]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]]}
// LLVM-DAG: ![[ISVECTORIZED:[0-9]+]] = !{!"llvm.loop.isvectorized", i32 1}
// OGCG-DAG: ![[ISVECTORIZED:[0-9]+]] = !{!"llvm.loop.isvectorized"}
// CHECK-DAG: ![[VECTORIZE_FOLLOWUP_ALL:[0-9]+]] = !{!"llvm.loop.vectorize.followup_all", ![[MUSTPROGRESS]], ![[ISVECTORIZED]], ![[UNROLL_COUNT_2]]}
// LLVM-DAG: ![[LOOP_VECTORIZE_AND_UNROLL]] = distinct !{![[LOOP_VECTORIZE_AND_UNROLL]], ![[MUSTPROGRESS]], ![[VECTORIZE_ENABLE]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[VECTORIZE_WIDTH_4]], ![[VECTORIZE_FOLLOWUP_ALL]]}
// OGCG-DAG: ![[LOOP_VECTORIZE_AND_UNROLL]] = distinct !{![[LOOP_VECTORIZE_AND_UNROLL]], ![[MUSTPROGRESS]], ![[VECTORIZE_WIDTH_4]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[VECTORIZE_ENABLE]], ![[VECTORIZE_FOLLOWUP_ALL]]}
// LLVM-DAG: ![[LOOP_INTERLEAVE_AND_UNROLL]] = distinct !{![[LOOP_INTERLEAVE_AND_UNROLL]], ![[MUSTPROGRESS]], ![[ISVECTORIZED]], ![[INTERLEAVE_COUNT_2]], ![[UNROLL_COUNT_4]]}
// OGCG-DAG: ![[LOOP_INTERLEAVE_AND_UNROLL]] = distinct !{![[LOOP_INTERLEAVE_AND_UNROLL]], ![[MUSTPROGRESS]], ![[INTERLEAVE_COUNT_2]], ![[ISVECTORIZED]], ![[UNROLL_COUNT_4]]}
// CHECK-DAG: ![[UNROLL_FOLLOWUP_ALL:[0-9]+]] = !{!"llvm.loop.unroll.followup_all", ![[MUSTPROGRESS]], ![[ISVECTORIZED]], ![[UNROLL_DISABLE]], ![[PIPELINE_INITIATIONINTERVAL_10]]}
// CHECK-DAG: ![[VECTORIZE_FOLLOWUP_ALL_1:[0-9]+]] = !{!"llvm.loop.vectorize.followup_all", ![[MUSTPROGRESS]], ![[ISVECTORIZED]], ![[UNROLL_COUNT_4]], ![[UNROLL_FOLLOWUP_ALL]]}
// CHECK-DAG: ![[DISTRIBUTE_FOLLOWUP_ALL:[0-9]+]] = !{!"llvm.loop.distribute.followup_all", ![[MUSTPROGRESS]], ![[VECTORIZE_ENABLE]], ![[VECTORIZE_FOLLOWUP_ALL_1]]}
// CHECK-DAG: ![[LOOP_DISTRIBUTE_VECTORIZE_UNROLL_PIPELINE]] = distinct !{![[LOOP_DISTRIBUTE_VECTORIZE_UNROLL_PIPELINE]], ![[MUSTPROGRESS]], ![[DISTRIBUTE_ENABLE]], ![[DISTRIBUTE_FOLLOWUP_ALL]]}
// CHECK-DAG: ![[UNROLL_AND_JAM_DISABLE:[0-9]+]] = !{!"llvm.loop.unroll_and_jam.disable"}
// LLVM-DAG: ![[UNROLL_AND_JAM_FOLLOWUP_OUTER:[0-9]+]] = !{!"llvm.loop.unroll_and_jam.followup_outer", ![[MUSTPROGRESS]], ![[UNROLL_COUNT_4]], ![[UNROLL_AND_JAM_DISABLE]]}
// OGCG-DAG: ![[UNROLL_AND_JAM_FOLLOWUP_OUTER:[0-9]+]] = !{!"llvm.loop.unroll_and_jam.followup_outer", ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_DISABLE]], ![[UNROLL_COUNT_4]]}
// CHECK-DAG: ![[LOOP_UNROLL_AND_JAM_AND_UNROLL]] = distinct !{![[LOOP_UNROLL_AND_JAM_AND_UNROLL]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2]], ![[UNROLL_AND_JAM_FOLLOWUP_OUTER]]}
// CHECK-DAG: ![[UNROLL_FOLLOWUP_ALL_1:[0-9]+]] = !{!"llvm.loop.unroll.followup_all", ![[MUSTPROGRESS]], ![[UNROLL_DISABLE]], ![[PIPELINE_INITIATIONINTERVAL_10]]}
// CHECK-DAG: ![[LOOP_UNROLL_AND_PIPELINE]] = distinct !{![[LOOP_UNROLL_AND_PIPELINE]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_4]], ![[UNROLL_FOLLOWUP_ALL_1]]}
// CHECK-DAG: ![[LOOP_UNROLL_AND_PIPELINE_2]] = distinct !{![[LOOP_UNROLL_AND_PIPELINE_2]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_4]]}
// CHECK-DAG: ![[LOOP_FULL_UNROLL_DROPS_OTHERS]] = distinct !{![[LOOP_FULL_UNROLL_DROPS_OTHERS]], ![[MUSTPROGRESS]], ![[UNROLL_FULL]]}
