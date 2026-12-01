# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The ``compiler`` plugin over MLIR's pass manager and execution engine.

The pass pipeline is data: ``BaseDSL.pipeline`` is the DSL's pass list and
``Compiler.compile`` runs whatever string it is given.
"""

from typing import Any

from .... import ir, passmanager
from ...core.common import DSLRuntimeError
from ...core.plugin import CompilerPlugin
from .jit_executor import JitCompiledFunction, lookup_packed_function


class Compiler(CompilerPlugin):
    """Lower with ``mlir.passmanager`` and run on the CPU through
    ``mlir.execution_engine``, which is imported at the first compile."""

    def compile(self, module: ir.Module, pipeline: str) -> ir.Module:
        """Run ``pipeline`` (``builtin.module(...)``) on ``module`` in place."""
        try:
            pm = passmanager.PassManager.parse(pipeline, context=module.context)
            pm.run(module.operation)
        except (ValueError, ir.MLIRError) as e:
            raise DSLRuntimeError(
                f"the pass pipeline `{pipeline}` failed", cause=e
            ) from e
        return module

    def jit(self, module: ir.Module) -> Any:
        """Wrap a module lowered to the LLVM dialect in an ``ExecutionEngine``."""
        from .... import execution_engine

        try:
            return execution_engine.ExecutionEngine(module, opt_level=2)
        except RuntimeError as e:
            raise DSLRuntimeError(
                "failed to create the execution engine: the passes of "
                "`pipeline()` must lower the module to the LLVM dialect",
                cause=e,
            ) from e

    def compile_and_jit(self, module: ir.Module, pipeline: str) -> Any:
        return self.jit(self.compile(module, pipeline))

    def load(
        self, engine: Any, function_name: str, *, result_ctype: type | None = None
    ) -> JitCompiledFunction:
        entry = lookup_packed_function(engine, function_name)
        return JitCompiledFunction(
            engine=engine, capi_func=entry, result_ctype=result_ctype
        )
