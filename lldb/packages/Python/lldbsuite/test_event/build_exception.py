import shlex


class BuildError(Exception):
    def __init__(self, called_process_error):
        super(BuildError, self).__init__("Error when building test subject")
        self.command = shlex.join(called_process_error.cmd)
        self.build_error = called_process_error.output
        self.returncode = called_process_error.returncode

    def __str__(self):
        return self.format_build_error(self.command, self.build_error, self.returncode)

    @staticmethod
    def format_build_error(command, command_output, returncode):
        return "Error when building test subject.\n\nBuild Command:\n{}\n\nBuild Command Exit Code: {}\n\nBuild Command Output:\n{}".format(
            command, returncode, command_output
        )
