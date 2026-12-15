// RUN: mlir-opt %s -test-pdl-bytecode-pass="use-conversion" -split-input-file -verify-diagnostics | FileCheck %s

// Tests that `pdl_interp.move_block` and `pdl_interp.take_region` fail the
// rewrite, without modifying the IR, when given null or nested operands. A
// dialect conversion is used so that the failure can be recovered from; it
// then reports the operation as not legalized.

// Moving a block before a block nested within it fails.
module @patterns {
  pdl_interp.func @matcher(%root : !pdl.operation) {
    pdl_interp.check_operation_name of %root is "test.inner" -> ^nav, ^end

  ^nav:
    %parent = pdl_interp.get_parent_op of %root
    %outerRegion = pdl_interp.get_region 0 of %parent
    %outerBlock = pdl_interp.get_block 0 of %outerRegion
    %innerRegion = pdl_interp.get_region 0 of %root
    %innerBlock = pdl_interp.get_block 0 of %innerRegion
    pdl_interp.is_not_null %innerBlock : !pdl.block -> ^pat, ^end

  ^pat:
    pdl_interp.record_match @rewriters::@move(%root, %outerBlock, %innerBlock : !pdl.operation, !pdl.block, !pdl.block) : benefit(1), loc([%root]) -> ^end

  ^end:
    pdl_interp.finalize
  }

  module @rewriters {
    pdl_interp.func @move(%root : !pdl.operation, %outerBlock : !pdl.block, %innerBlock : !pdl.block) {
      pdl_interp.move_block %outerBlock before %innerBlock
      pdl_interp.finalize
    }
  }
}

// CHECK-LABEL: test.move_block_nested
// CHECK: "test.outer"() ({
// CHECK-NEXT: "test.inner"() ({
// CHECK-NEXT:   "test.x"
module @ir attributes { test.move_block_nested } {
  "test.outer"() ({
    // expected-error@below {{failed to legalize operation 'test.inner' that was explicitly marked illegal}}
    "test.inner"() ({
      "test.x"() : () -> ()
    }) {test.illegal} : () -> ()
  }) : () -> ()
}

// -----

// Taking a region into a region nested within it fails.
module @patterns {
  pdl_interp.func @matcher(%root : !pdl.operation) {
    pdl_interp.check_operation_name of %root is "test.inner" -> ^nav, ^end

  ^nav:
    %parent = pdl_interp.get_parent_op of %root
    %outerRegion = pdl_interp.get_region 0 of %parent
    %innerRegion = pdl_interp.get_region 0 of %root
    pdl_interp.is_not_null %innerRegion : !pdl.region -> ^pat, ^end

  ^pat:
    pdl_interp.record_match @rewriters::@take(%root, %outerRegion, %innerRegion : !pdl.operation, !pdl.region, !pdl.region) : benefit(1), loc([%root]) -> ^end

  ^end:
    pdl_interp.finalize
  }

  module @rewriters {
    pdl_interp.func @take(%root : !pdl.operation, %outerRegion : !pdl.region, %innerRegion : !pdl.region) {
      pdl_interp.take_region %outerRegion before %innerRegion
      pdl_interp.finalize
    }
  }
}

// CHECK-LABEL: test.take_region_nested
// CHECK: "test.outer"() ({
// CHECK-NEXT: "test.inner"() ({
// CHECK-NEXT:   "test.x"
module @ir attributes { test.take_region_nested } {
  "test.outer"() ({
    // expected-error@below {{failed to legalize operation 'test.inner' that was explicitly marked illegal}}
    "test.inner"() ({
      "test.x"() : () -> ()
    }) {test.illegal} : () -> ()
  }) : () -> ()
}

// -----

// Moving a block before a null block fails.
module @patterns {
  pdl_interp.func @matcher(%root : !pdl.operation) {
    pdl_interp.check_operation_name of %root is "test.src" -> ^pat, ^end

  ^pat:
    pdl_interp.record_match @rewriters::@move(%root : !pdl.operation) : benefit(1), loc([%root]) -> ^end

  ^end:
    pdl_interp.finalize
  }

  module @rewriters {
    pdl_interp.func @move(%root : !pdl.operation) {
      %region = pdl_interp.get_region 0 of %root
      %block = pdl_interp.get_block 0 of %region
      %nullBlock = pdl_interp.get_block 1 of %region
      pdl_interp.move_block %block before %nullBlock
      pdl_interp.finalize
    }
  }
}

// CHECK-LABEL: test.move_block_null
// CHECK: "test.src"() ({
// CHECK-NEXT: "test.x"
module @ir attributes { test.move_block_null } {
  // expected-error@below {{failed to legalize operation 'test.src' that was explicitly marked illegal}}
  "test.src"() ({
    "test.x"() : () -> ()
  }) {test.illegal} : () -> ()
}

// -----

// Taking a region into a null region (an operation created without regions)
// fails.
module @patterns {
  pdl_interp.func @matcher(%root : !pdl.operation) {
    pdl_interp.check_operation_name of %root is "test.src" -> ^pat, ^end

  ^pat:
    pdl_interp.record_match @rewriters::@take(%root : !pdl.operation) : benefit(1), loc([%root]) -> ^end

  ^end:
    pdl_interp.finalize
  }

  module @rewriters {
    pdl_interp.func @take(%root : !pdl.operation) {
      %region = pdl_interp.get_region 0 of %root
      %new = pdl_interp.create_operation "test.new"
      %nullRegion = pdl_interp.get_region 0 of %new
      pdl_interp.take_region %region before %nullRegion
      pdl_interp.erase %root
      pdl_interp.finalize
    }
  }
}

// CHECK-LABEL: test.take_region_null
// CHECK-NOT: "test.new"
// CHECK: "test.src"() ({
// CHECK-NEXT: "test.x"
module @ir attributes { test.take_region_null } {
  // expected-error@below {{failed to legalize operation 'test.src' that was explicitly marked illegal}}
  "test.src"() ({
    "test.x"() : () -> ()
  }) {test.illegal} : () -> ()
}

// -----

// The same rewrite succeeds when the new operation is created with a region.
module @patterns {
  pdl_interp.func @matcher(%root : !pdl.operation) {
    pdl_interp.check_operation_name of %root is "test.src" -> ^pat, ^end

  ^pat:
    pdl_interp.record_match @rewriters::@take(%root : !pdl.operation) : benefit(1), loc([%root]) -> ^end

  ^end:
    pdl_interp.finalize
  }

  module @rewriters {
    pdl_interp.func @take(%root : !pdl.operation) {
      %region = pdl_interp.get_region 0 of %root
      %new = pdl_interp.create_operation "test.new" regions(1)
      %newRegion = pdl_interp.get_region 0 of %new
      pdl_interp.take_region %region before %newRegion
      pdl_interp.erase %root
      pdl_interp.finalize
    }
  }
}

// CHECK-LABEL: test.take_region_created
// CHECK-NOT: "test.src"
// CHECK: "test.new"() ({
// CHECK-NEXT: "test.x"
module @ir attributes { test.take_region_created } {
  "test.src"() ({
    "test.x"() : () -> ()
  }) {test.illegal} : () -> ()
}

// -----

// Creating an operation before an anchor with no parent block (the top-level
// module) fails cleanly instead of leaking a detached operation.
module @patterns {
  pdl_interp.func @matcher(%root : !pdl.operation) {
    pdl_interp.check_operation_name of %root is "test.src" -> ^nav, ^end

  ^nav:
    %irModule = pdl_interp.get_parent_op of %root
    %topModule = pdl_interp.get_parent_op of %irModule
    pdl_interp.is_not_null %topModule : !pdl.operation -> ^pat, ^end

  ^pat:
    pdl_interp.record_match @rewriters::@create(%root, %topModule : !pdl.operation, !pdl.operation) : benefit(1), loc([%root]) -> ^end

  ^end:
    pdl_interp.finalize
  }

  module @rewriters {
    pdl_interp.func @create(%root : !pdl.operation, %topModule : !pdl.operation) {
      %new = pdl_interp.create_operation "test.new" before %topModule
      pdl_interp.erase %root
      pdl_interp.finalize
    }
  }
}

// CHECK-LABEL: test.create_before_top_level
// CHECK-NOT: "test.new"
// CHECK: "test.src"
module @ir attributes { test.create_before_top_level } {
  // expected-error@below {{failed to legalize operation 'test.src' that was explicitly marked illegal}}
  "test.src"() {test.illegal} : () -> ()
}
