import lldb
from lldb.plugins.scripted_hook import ScriptedHook


def report_command(debugger, command, exe_ctx, result, internal_dict):
    global stop_thread
    print(f"About to report out stop_thread: {stop_thread}")
    mssg = f"Stop Threads: {stop_thread}"
    result.AppendMessage(mssg)

    result.SetStatus(lldb.eReturnStatusSuccessFinishResult)


class stop_handler:
    def __init__(self, target, extra_args, dict):
        global stop_thread
        stop_thead = 0
        self.target = target

    def handle_stop(self, exe_ctx, stream):
        global stop_thread
        thread = exe_ctx.thread
        stop_thread = thread.idx


def report_hook_contexts(debugger, command, exe_ctx, result, internal_dict):
    global hook_contexts
    for name, has_process, has_thread in hook_contexts:
        result.AppendMessage(f"Hook {name}: process={has_process} thread={has_thread}")
    result.SetStatus(lldb.eReturnStatusSuccessFinishResult)


class context_recorder(ScriptedHook):
    """Records which parts of the execution context the hook was called with."""

    def __init__(self, target, args):
        super().__init__(target, args)
        self.name = args.GetValueForKey("name").GetStringValue(100)

    def handle_stop(self, exe_ctx, stream):
        global hook_contexts
        hook_contexts.append(
            (self.name, exe_ctx.process.IsValid(), exe_ctx.thread.IsValid())
        )
        return True


def __lldb_init_module(debugger, internal_dict):
    global stop_thread
    global hook_contexts
    stop_thread = 0
    hook_contexts = []
    debugger.HandleCommand(
        f"command script add -o -f '{__name__}.report_command' report_command"
    )
    debugger.HandleCommand(
        f"command script add -o -f '{__name__}.report_hook_contexts' "
        "report_hook_contexts"
    )
