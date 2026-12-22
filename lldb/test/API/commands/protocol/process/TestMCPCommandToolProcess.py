"""
Test that the MCP command tool can run a process, in the selected target or in
the target it is given. The tool holds the API mutex of the target while the
process runs.
"""

import json
import os
import socket
import tempfile

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *

# To be safe and portable, Unix domain socket paths should be kept at or below
# 108 characters on Linux, and around 104 characters on macOS:
MAX_SOCKET_PATH_LENGTH = 104


class MCPCommandToolProcessTestCase(TestBase):
    def start_server(self):
        """Start the MCP server and return a function that runs a command
        through the command tool."""
        temp_directory = tempfile.TemporaryDirectory()
        self.addTearDownHook(temp_directory.cleanup)
        socket_file = os.path.join(temp_directory.name, "mcp.sock")

        if len(socket_file) >= MAX_SOCKET_PATH_LENGTH:
            self.skipTest(
                f"Socket path {socket_file} exceeds the {MAX_SOCKET_PATH_LENGTH} character limit"
            )

        self.runCmd(f"protocol-server start MCP accept://{socket_file}")
        self.addTearDownHook(
            lambda: self.runCmd("protocol-server stop MCP", check=False)
        )

        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addTearDownHook(client.close)
        # Fail instead of hanging if the tool deadlocks.
        client.settimeout(60)
        client.connect(socket_file)
        reader = client.makefile()

        def run_command(command, target=None):
            arguments = {"debugger": str(self.dbg.GetID()), "command": command}
            if target is not None:
                arguments["target"] = self.dbg.GetIndexOfTarget(target)
            request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "command", "arguments": arguments},
            }
            client.sendall((json.dumps(request) + "\n").encode())
            result = json.loads(reader.readline())["result"]
            self.assertFalse(result.get("isError", False), result["content"][0]["text"])

        return run_command

    @requirePOSIX
    @requireSocketPermission
    @skipIfRemote
    @no_debug_info_test
    def test_run_to_breakpoint(self):
        self.build()
        target = self.dbg.CreateTarget(self.getBuildArtifact("a.out"))
        self.assertTrue(target.IsValid())

        run_command = self.start_server()

        run_command("breakpoint set --name main")
        # A breakpoint command runs while the tool waits for the stop.
        run_command("breakpoint command add --one-liner 'frame info' 1")

        # The debugger is synchronous, so the tool returns once the process
        # has stopped.
        run_command("process launch")
        process = target.GetProcess()
        self.assertState(process.GetState(), lldb.eStateStopped)
        breakpoint = target.FindBreakpointByID(1)
        self.assertEqual(
            len(lldbutil.get_threads_stopped_at_breakpoint(process, breakpoint)), 1
        )

        run_command("process continue")
        self.assertState(process.GetState(), lldb.eStateExited)

    @requirePOSIX
    @requireSocketPermission
    @skipIfRemote
    @no_debug_info_test
    def test_run_in_unselected_target(self):
        self.build()
        target = self.dbg.CreateTarget(self.getBuildArtifact("a.out"))
        selected_target = self.dbg.CreateTarget(self.getBuildArtifact("a.out"))
        self.assertEqual(self.dbg.GetSelectedTarget(), selected_target)

        run_command = self.start_server()

        run_command("breakpoint set --name main", target)
        self.assertEqual(target.GetNumBreakpoints(), 1)
        self.assertEqual(selected_target.GetNumBreakpoints(), 0)

        # Without a target, the command runs against the selected target.
        run_command("breakpoint set --name main")
        self.assertEqual(target.GetNumBreakpoints(), 1)
        self.assertEqual(selected_target.GetNumBreakpoints(), 1)

        run_command("process launch", target)
        process = target.GetProcess()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertFalse(selected_target.GetProcess().IsValid())

        run_command("process continue", target)
        self.assertState(process.GetState(), lldb.eStateExited)
        self.assertEqual(self.dbg.GetSelectedTarget(), selected_target)
