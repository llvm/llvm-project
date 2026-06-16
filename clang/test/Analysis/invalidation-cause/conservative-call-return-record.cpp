// RUN: %clang_analyze_cc1 %s -analyze-function="record()" \
// RUN:   -analyzer-checker=debug.AnalysisOrder \
// RUN:   -analyzer-config debug.AnalysisOrder:RegionChanges=true \
// RUN:   2>&1 | FileCheck %s --check-prefix=RECORD

// RUN: %clang_analyze_cc1 %s -analyze-function="scalar()" \
// RUN:   -analyzer-checker=debug.AnalysisOrder \
// RUN:   -analyzer-config debug.AnalysisOrder:RegionChanges=true \
// RUN:   2>&1 | FileCheck %s --check-prefix=SCALAR

// A conservatively evaluated call invalidates its arguments and the globals.

// When it returns a record by value, ExprEngine::bindReturnValue also
// invalidates the return-value temporary, and it passes the call along, so the
// globals are invalidated a second time.

// FIXME: Only the temporary should be invalidated there.
// Passing no call would do that, but it changes what checkRegionChanges
// callbacks see (MoveChecker would then forget moved-from objects enclosing the temporary).

struct S {
  int a;
  S();
  S(const S &);
};
S makeRecord();
int makeInt();

void record() { S s = makeRecord(); }
// RECORD:      RegionChanges: GlobalInternalSpaceRegion, GlobalSystemSpaceRegion{{$}}
// FIXME: This should only list 's'.
// RECORD-NEXT: RegionChanges: s, GlobalSystemSpaceRegion, GlobalInternalSpaceRegion, GlobalInternalSpaceRegion, GlobalSystemSpaceRegion{{$}}
// RECORD-NOT:  RegionChanges:

void scalar() { makeInt(); }
// SCALAR:     RegionChanges: GlobalInternalSpaceRegion, GlobalSystemSpaceRegion{{$}}
// SCALAR-NOT: RegionChanges:
