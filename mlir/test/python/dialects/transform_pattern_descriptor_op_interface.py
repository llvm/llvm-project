# RUN: env PYTHONUNBUFFERED=1 %PYTHON %s 2>&1 | FileCheck %s

from contextlib import contextmanager

from mlir import ir, rewrite
from mlir.dialects import transform, func, arith, ext
from mlir.dialects.transform import AnyOpType, structured
from mlir.passmanager import PassManager


class MyPatternDescriptors(ext.Dialect, name="my_pattern_descriptors"):
    pass


def run(emit_schedule):
    print(f"Test: {emit_schedule.__name__}")
    with ir.Context(), ir.Location.unknown():
        payload = emit_payload()

        MyPatternDescriptors.load()

        # NB: Pattern descriptor ops have their interfaces attached
        #     in their respective test functions.
        schedule = emit_schedule()

        (_named_seq := schedule.body.operations[0]).apply(payload)

        print(payload)


# Payload used by all tests.
def emit_payload():
    payload_module = ir.Module.create()
    with ir.InsertionPoint(payload_module.body):
        i32 = ir.IntegerType.get_signless(32)

        @func.FuncOp.from_py_func(i32, i32)
        def test_func(a, b):
            c = arith.addi(a, b)
            d = arith.subi(c, b)
            return d

    return payload_module


@contextmanager
def schedule_boilerplate():
    schedule = ir.Module.create()
    schedule.operation.attributes["transform.with_named_sequence"] = ir.UnitAttr.get()
    with ir.InsertionPoint(schedule.body):
        named_sequence = transform.NamedSequenceOp(
            "__transform_main",
            [AnyOpType.get()],
            [AnyOpType.get()],
            arg_attrs=[{"transform.consumed": ir.UnitAttr.get()}],
        )
        with ir.InsertionPoint(named_sequence.body):
            yield schedule, named_sequence


class SubiAddiRewritePatternOp(MyPatternDescriptors.Operation, name="add_pattern"):
    @classmethod
    def attach_interface_impls(cls, ctx=None):
        cls.PatternDescriptorOpInterfaceFallbackModel.attach(
            cls.OPERATION_NAME, context=ctx
        )

    class PatternDescriptorOpInterfaceFallbackModel(
        transform.PatternDescriptorOpInterface
    ):
        @staticmethod
        def populate_patterns(
            op: "SubiAddiRewritePatternOp",
            patterns: rewrite.RewritePatternSet,
        ) -> None:
            # Define a pattern that rewrites subi(addi(a, b), b) -> a
            def match_and_rewrite(subi, rewriter):
                if not isinstance(addi := subi.lhs.owner, arith.AddiOp):
                    return True  # Failed match, return truthy value
                if subi.rhs != addi.rhs:
                    return True
                # Replace subi's result with addi's lhs
                rewriter.replace_op(subi, [addi.lhs])
                return None  # Success

            # Add the pattern to the pattern set.
            patterns.add("arith.subi", match_and_rewrite, benefit=1)


# CHECK-LABEL: Test: test_pattern_descriptor_add_pattern
@run
def test_pattern_descriptor_add_pattern():
    """Tests python-defined rewrite pattern via PatternDescriptorOpInterface on AddPatternOp"""

    SubiAddiRewritePatternOp.attach_interface_impls()

    with schedule_boilerplate() as (schedule, named_seq):
        func_handle = structured.MatchOp.match_op_names(
            named_seq.bodyTarget, ["func.func"]
        ).result

        # After pattern application, check that subi is removed and func returns
        # the first argument directly:
        # CHECK: func.func @test_func(%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32)
        # CHECK: return %[[ARG0]] : i32
        apply_patterns_op = transform.ApplyPatternsOp(func_handle)
        with ir.InsertionPoint(apply_patterns_op.patterns):
            SubiAddiRewritePatternOp()

        transform.yield_([func_handle])
        named_seq.verify()

    return schedule


class StatelessOp(MyPatternDescriptors.Operation, name="stateless"):
    pass


class StatefulOp(MyPatternDescriptors.Operation, name="stateful"):
    pass


# CHECK-LABEL: Test: test_pattern_descriptor_via_pass_manager
def test_pattern_descriptor_via_pass_manager():
    """Callbacks into Python have to acquire the GIL, which `PassManager.run`
    releases."""
    print("Test: test_pattern_descriptor_via_pass_manager")
    with ir.Context(), ir.Location.unknown():
        payload = emit_payload()
        MyPatternDescriptors.load()

        class StatelessModel(transform.PatternDescriptorOpInterface):
            @staticmethod
            def populate_patterns(_op, _patterns):
                print("populate_patterns called")

        class StatefulModel(transform.PatternDescriptorOpInterface):
            @staticmethod
            def populate_patterns(_op, _patterns):
                raise AssertionError("expected the stateful variant to be used")

            @staticmethod
            def populate_patterns_with_state(_op, _patterns, _state):
                print("populate_patterns_with_state called")

        StatelessModel.attach(StatelessOp.OPERATION_NAME)
        StatefulModel.attach(StatefulOp.OPERATION_NAME)

        with schedule_boilerplate() as (schedule, named_seq):
            func_handle = structured.MatchOp.match_op_names(
                named_seq.bodyTarget, ["func.func"]
            ).result
            apply_patterns_op = transform.ApplyPatternsOp(func_handle)
            with ir.InsertionPoint(apply_patterns_op.patterns):
                StatelessOp()
                StatefulOp()
            transform.yield_([func_handle])
        named_seq.attributes["sym_name"] = ir.StringAttr.get("__transform_main")

        # The pass looks up the entry point inside of the payload root.
        payload.operation.attributes["transform.with_named_sequence"] = (
            ir.UnitAttr.get()
        )
        named_seq.operation.clone(ip=ir.InsertionPoint(payload.body))

        # CHECK: populate_patterns called
        # CHECK: populate_patterns_with_state called
        # CHECK: pass pipeline succeeded
        PassManager.parse("builtin.module(transform-interpreter)").run(
            payload.operation
        )
        print("pass pipeline succeeded")


test_pattern_descriptor_via_pass_manager()
