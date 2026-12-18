"""
Test lldb-dap attach request
"""

import os
import subprocess
import uuid
from pathlib import Path
from typing import Optional

from lldbsuite.test import lldbutil
from lldbsuite.test.decorators import *
from lldbsuite.test.tools.lldb_dap import DAPTestCaseBase, DebugAdapterOptions
from lldbsuite.test.tools.lldb_dap.types import *


# Often fails on Arm/AArch64 Linux, but not specifically because of the
# architecture, something in process scheduling can cause a massive (minutes)
# delay during this test.
# https://github.com/llvm/llvm-project/issues/137660
@skipIf(oslist=["linux"], archs=["arm$", "aarch64"])
@requireNotWasm("no attach support")
class TestDAP_attach(DAPTestCaseBase):
    SHARED_BUILD_TESTCASE = False

    def spawn(
        self,
        program: str,
        *,
        wait_for_sync: bool = True,
        shim: Optional[str] = None,
    ):
        """Spawn the target and (by default) block until it has called `lldb_enable_attach`.

        When `shim` is provided, launch `shim` with `program` as its first
        argument so the shim enables attach permissions before `exec`ing
        `program`.
        """
        sync_token = lldbutil.append_to_process_working_directory(
            self, f"sync_{uuid.uuid4().hex}"
        )
        executable = shim if shim else program
        args = [program, sync_token] if shim else [sync_token]
        proc = self.spawnSubprocess(
            executable=executable,
            args=args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        if wait_for_sync:
            lldbutil.wait_for_file_on_target(self, sync_token)

        self.subprocesses.append(proc)
        return proc

    def verify_pid(self, proc):
        out, _ = proc.communicate("f")

        self.assertIn(f"char = f", out)
        self.assertIn(f"pid = {proc.pid}", out)

    def test_by_pid(self):
        """Tests attaching to a process by process ID."""
        program = self.build_for_attach()
        session = self.create_session()

        proc = self.spawn(program=program)
        self.assertIsNone(proc.poll(), "process should be running")

        process_event = session.attach(AttachArgs(pid=proc.pid))
        self.assertEqual(process_event.body.systemProcessId, proc.pid)
        self.verify_pid(proc)

    def test_by_name(self):
        """Tests attaching to a process by process name."""
        program = self.build_for_attach()
        session = self.create_session()

        proc = self.spawn(program=program)

        process_event = session.attach(AttachArgs(program=program))
        self.assertEqual(process_event.body.systemProcessId, proc.pid)
        self.verify_pid(proc)

    def test_by_name_not_a_file(self):
        """Tests attaching by a process name that isn't a file lldb-dap can find."""
        program = self.build_for_attach()
        # Run lldb-dap in a different directory from the program, so the adapter does not
        # resolve the program when creating the target.
        adapter_cwd = self.getBuildArtifact("adapter_cwd")
        os.makedirs(adapter_cwd)
        adapter = self.create_debug_adapter(DebugAdapterOptions(cwd=adapter_cwd))
        session = self.create_session(adapter)

        proc = self.spawn(program=program)

        process_event = session.attach(AttachArgs(program=Path(program).name))
        self.assertEqual(process_event.body.systemProcessId, proc.pid)

        # The process has its own target.
        response = session.run_command("target list")
        self.assertIn(f"pid={proc.pid}", response.body.result)
        self.verify_pid(proc)

    @skipIfWindowsAndNoLLDBServer  # The in process plugin cannot support this feature.
    def test_by_name_waitFor(self):
        """
        Tests waiting for, and attaching to a process by process name that
        doesn't exist yet.
        """
        self.do_attach_waitFor(use_basename=False)

    @expectedFailureWindows
    @skipIfWindowsAndLLDBServer()
    def test_by_basename_waitFor(self):
        """
        Tests waiting for and attaching to a process by the process base name
        that doesn't exist yet.
        """
        self.do_attach_waitFor(use_basename=True)

    def do_attach_waitFor(self, use_basename: bool):
        """Kick off attach with waitFor=True; spawn the target once lldb-dap
        signals it has entered the wait-for-process polling loop."""
        session = self.create_session()
        program = self.build_for_attach()
        # Under Linux Yama ptrace_scope=1, lldb-server can see the newly exec'd
        # process and attempt PTRACE_ATTACH before main() reaches
        # lldb_enable_attach(). Launch via a shim that enables attach before
        # exec'ing `program` (preserving its PID).
        shim = None
        if self.getPlatform() in ["linux", "android"]:
            self.build(dictionary={"EXE": "shim", "C_SOURCES": "shim.c"})
            shim = self.getBuildArtifact("shim")
            program = lldbutil.install_to_target(self, program)
        attach_name = Path(program).name if use_basename else program

        init_response = session.initialize_sequence(session.initialize_args)
        pending = session.send_request(AttachArgs(program=attach_name, waitFor=True))

        # Wait until lldb-dap is actually polling for the process before we
        # spawn it, so we don't race the poll setup.
        session.wait_for_event(
            ProgressStartEvent,
            until=lambda e: "Waiting to attach" in e.body.title,
            after=init_response,
            timeout_msg="Waiting for attach progress event.",
        )

        proc = self.spawn(program=program, wait_for_sync=False, shim=shim)

        session.ensure_initialized()
        session.verify_configuration_done()

        process_event = session.wait_for_event(ProcessEvent, after=init_response)
        pending.result("expects attach response.")

        self.assertEqual(process_event.body.systemProcessId, proc.pid)
        self.verify_pid(proc)

    def waitFor_attach_request(self, session):
        """Sends a waitFor attach and returns it once it is waiting."""
        program = self.build_for_attach()
        init_response = session.initialize_sequence(session.initialize_args)
        pending = session.send_request(AttachArgs(program=program, waitFor=True))
        session.wait_for_event(
            ProgressStartEvent,
            until=lambda e: "Waiting to attach" in e.body.title,
            after=init_response,
            timeout_msg="Waiting for attach progress event.",
        )
        return pending

    @expectedFailureWindows
    @skipIfWindowsAndLLDBServer()
    def test_waitFor_cancel(self):
        """
        Tests that a cancel request ends an attach that is still waiting for
        the process to launch.
        """
        session = self.create_session(disconnect_automatically=False)
        pending = self.waitFor_attach_request(session)

        session.send_request(CancelArgs(requestId=pending.seq)).result()

        session.disconnect()
        pending.error("expects attach response.")

    @expectedFailureWindows
    @skipIfWindowsAndLLDBServer()
    def test_waitFor_disconnect(self):
        """
        Tests that a disconnect request alone ends an attach that is still
        waiting for the process to launch.
        """
        session = self.create_session(disconnect_automatically=False)
        pending = self.waitFor_attach_request(session)

        session.disconnect()
        pending.error("expects attach response.")
