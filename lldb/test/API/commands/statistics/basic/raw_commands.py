import lldb


def function_command(debugger, command, result, internal_dict):
    result.SetStatus(lldb.eReturnStatusSuccessFinishNoResult)


class ClassCommand:
    def __init__(self, debugger, internal_dict):
        pass

    def __call__(self, debugger, command, exe_ctx, result):
        result.SetStatus(lldb.eReturnStatusSuccessFinishNoResult)
