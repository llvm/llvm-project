// RUN: mlir-opt %s --transform-interpreter --verify-diagnostics --allow-unregistered-dialect

module attributes {transform.with_named_sequence} {
  transform.named_sequence @constraint_using_unregistered_ops(%arg0: !transform.any_op {transform.readonly}) {
    %param_as_param = transform.param.constant 42 -> !transform.param<i64>
    // expected-error@below {{ops contained in region should belong to SMT-dialect}}
    transform.smt.constrain_params(%param_as_param) : (!transform.param<i64>) -> () {
      ^bb0(%param_as_smt_var: !smt.int):
      "foo.bar"() : () -> ()
    }
    transform.yield
  }
}
