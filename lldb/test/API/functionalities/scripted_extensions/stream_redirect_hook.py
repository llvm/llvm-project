class RedirectStreamHook:
    def __init__(self, target, args):
        self.output_path = args.GetValueForKey("path").GetStringValue(1024)

    def handle_module_loaded(self, stream):
        stream.RedirectToFile(self.output_path, False)
        stream.Print("module loaded\n")

    def handle_stop(self, exe_ctx, stream):
        return True
