// RUN: mlir-opt %s -verify-diagnostics

module {
    func.func @invalid_mopa_predicate_shape(
        %p1: vector<[4]xi1>,
        %p2: vector<[2]xi1>,
        %v1: vector<[4]xf32>,
        %v2: vector<[4]xf32>) {
        // expected-error@+1 {{failed to verify that all of {lhs_predicate, rhs_predicate, lhs_vector, rhs_vector} have same shape}}
        "arm_sme.intr.mopa"(%p1, %p2, %v1, %v2)
        <{tile_id = 0 : i32}> :
        (vector<[4]xi1>, vector<[2]xi1>,
        vector<[4]xf32>, vector<[4]xf32>) -> ()
    return
}

    func.func @invalid_mopa_predicate_vector_shape(
        %p1: vector<[2]xi1>,
        %p2: vector<[2]xi1>,
        %v1: vector<[4]xf32>,
        %v2: vector<[4]xf32>) {
        // expected-error@+1 {{failed to verify that all of {lhs_predicate, rhs_predicate, lhs_vector, rhs_vector} have same shape}}
        "arm_sme.intr.mopa"(%p1, %p2, %v1, %v2)
        <{tile_id = 0 : i32}> :
        (vector<[2]xi1>, vector<[2]xi1>,
        vector<[4]xf32>, vector<[4]xf32>) -> ()
    return
}

    func.func @invalid_mopa_vector_shape(
        %p1: vector<[4]xi1>,
        %p2: vector<[4]xi1>,
        %v1: vector<[4]xf32>,
        %v2: vector<[2]xf32>) {
        // expected-error@+1 {{failed to verify that all of {lhs_predicate, rhs_predicate, lhs_vector, rhs_vector} have same shape}}
        "arm_sme.intr.mopa"(%p1, %p2, %v1, %v2)
            <{tile_id = 0 : i32}> :
        (vector<[4]xi1>, vector<[4]xi1>,
        vector<[4]xf32>, vector<[2]xf32>) -> ()
    return
}
    func.func @invalid_mopa_different_element_types(
        %p1: vector<[4]xi1>,
        %p2: vector<[4]xi1>,
        %v1: vector<[4]xf32>,
        %v2: vector<[4]xf64>) {

        // expected-error@+1 {{failed to verify that all of {lhs_vector, rhs_vector} have same element type}}
        "arm_sme.intr.mopa"(%p1, %p2, %v1, %v2)
        <{tile_id = 0 : i32}> :
        (vector<[4]xi1>, vector<[4]xi1>,
        vector<[4]xf32>, vector<[4]xf64>) -> ()

    return
}
}
