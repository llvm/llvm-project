"""
Test the frame lldb-dap asks the client to focus in a stopped event.

"""

from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.lldb_dap import DAPTestCaseBase
from lldbsuite.test.tools.lldb_dap.types import LaunchArgs


class TestDAP_focusedFrame(DAPTestCaseBase):
    @requireNotLinux(
        "Does not recognise glibc assertions correctly. https://github.com/llvm/llvm-project/issues/56144"
    )
    @requireSignals
    def test_stopped_event_focused_frame(self):
        """Test that a stopped event reports the stopped thread's selected
        frame, with the id the stackTrace request uses. An assertion selects
        the frame that called `assert`, not the top frame."""
        program = self.getBuildArtifact("a.out")
        session = self.build_and_create_session()
        process_event = session.launch(LaunchArgs(program, args=["1"]))
        stop_event = session.wait_for_stopped_event(after=process_event)

        thread_id = self.expect_not_none(stop_event.body.threadId)
        frames = session.stack_trace(thread_id).body.stackFrames
        check_frames = [f for f in frames if f.name.startswith("check")]
        if not check_frames:
            frame_names = [f.name for f in frames]
            self.fail(f"expect 'check' in frames {frame_names}")
        [check_frame] = check_frames
        self.assertNotEqual(check_frame.id, frames[0].id)
        self.assertEqual(stop_event.body.focusedStackFrameId, check_frame.id)

    def test_stop_hook_focused_frame(self):
        """Test that a stopped event reports a frame a stop hook selects."""
        program = self.getBuildArtifact("a.out")
        session = self.build_and_create_session()
        launch_args = LaunchArgs(
            program,
            args=["1"],
            preRunCommands=["target stop-hook add -o 'frame select 1'"],
        )
        with session.configure(launch_args) as ctx:
            source = "main.c"
            session.resolve_source_breakpoints(
                source, [line_number(source, "// breakpoint")]
            )
        stop_event = session.verify_stopped_on_breakpoint(after=ctx.process_event)

        thread_id = self.expect_not_none(stop_event.body.threadId)
        frames = session.stack_trace(thread_id).body.stackFrames
        # Stacktrace is
        #   [0] check
        #   [1] main
        frame_1 = frames[1]
        self.assertTrue(frame_1.name.startswith("main"), frame_1.name)
        self.assertEqual(stop_event.body.focusedStackFrameId, frame_1.id)
