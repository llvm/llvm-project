"""
Test that the MCP command tool can run a process. The tool holds the API mutex
of the target while the process runs.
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
    @requirePOSIX
    @requireSocketPermission
    @skipIfRemote
    @no_debug_info_test
    def test_run_to_breakpoint(self):
        temp_directory = tempfile.TemporaryDirectory()
        socket_file = os.path.join(temp_directory.name, "mcp.sock")

        if len(socket_file) >= MAX_SOCKET_PATH_LENGTH:
            self.skipTest(
                f"Socket path {socket_file} exceeds the {MAX_SOCKET_PATH_LENGTH} character limit"
            )

        self.build()
        target = self.dbg.CreateTarget(self.getBuildArtifact("a.out"))
        self.assertTrue(target.IsValid())

        self.runCmd(f"protocol-server start MCP accept://{socket_file}")
        self.addTearDownHook(
            lambda: self.runCmd("protocol-server stop MCP", check=False)
        )

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            # Fail instead of hanging if the tool deadlocks.
            client.settimeout(60)
            client.connect(socket_file)
            reader = client.makefile()

            def run_command(command):
                request = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "command",
                        "arguments": {
                            "debugger": str(self.dbg.GetID()),
                            "command": command,
                        },
                    },
                }
                client.sendall((json.dumps(request) + "\n").encode())
                result = json.loads(reader.readline())["result"]
                self.assertFalse(
                    result.get("isError", False), result["content"][0]["text"]
                )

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
