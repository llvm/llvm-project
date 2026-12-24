import lldb

# The address the test's stop reply expedites.
EXPEDITED_ADDRESS = 0x8000


class OperatingSystemPlugIn(object):
    """Reads memory while lldb updates the thread list, the way an OS plug-in
    reads its thread structures."""

    def __init__(self, process):
        self.process = process

    def get_thread_info(self):
        error = lldb.SBError()
        self.process.ReadMemory(EXPEDITED_ADDRESS, 8, error)
        return [
            {
                "tid": 0x1,
                "name": "one",
                "queue": "queue1",
                "state": "stopped",
                "stop_reason": "none",
                "core": 0,
            }
        ]
