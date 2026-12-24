# Clang-Doc


{program}`clang-doc` is a tool for generating C and C++ documentation from
source code and comments.

The tool is in a very early development stage, so you might encounter bugs and
crashes. Submitting reports with information about how to reproduce the issue
to [the LLVM bug tracker](https://github.com/llvm/llvm-project/issues/) will definitely help the
project. If you have any ideas or suggestions, please to put a feature request
there.

## Use

{program}`clang-doc` is a [LibTooling](https://clang.llvm.org/docs/LibTooling.html)-based tool, and so requires a
compile command database for your project (for an example of how to do this
see [How To Setup Tooling For LLVM](https://clang.llvm.org/docs/HowToSetupToolingForLLVM.html)).

The tool will process a list of files by default:

```console
$ clang-doc File1.cpp File2.cpp ... FileN.cpp
```

The tool can be also used with a compile commands database:

```console
$ clang-doc --executor=all-TUs compile_commands.json
```

To select only a subset of files from the database, use the `--filter` flag:

```console
$ clang-doc --executor=all-TUs --filter=File[0-9]+.cpp compile_commands.json
```

## Output

{program}`clang-doc` produces a directory of documentation. One file is produced
for each namespace and record in the project source code, containing all
documentation (including contained functions, methods, and enums) for that item.

The top-level directory is configurable through the `output` flag:

```console
$ clang-doc --output=output/directory/ compile_commands.json
```

## Configuration

Configuration for {program}`clang-doc` is currently limited to command-line options.
In the future, it may develop the ability to use a configuration file, but no such
efforts are currently in progress.

### Options

{program}`clang-doc` offers the following options:

```console
$ clang-doc --help
OVERVIEW: Generates documentation from source code and comments.

Example usage for files without flags (default):

  $ clang-doc File1.cpp File2.cpp ... FileN.cpp

Example usage for a project using a compile commands database:

  $ clang-doc --executor=all-TUs compile_commands.json

USAGE: clang-doc [options] <source0> [... <sourceN>]

OPTIONS:

Generic Options:

  --help                            - Display available options (--help-hidden for more)
  --help-list                       - Display list of available options (--help-list-hidden for more)
  --version                         - Display the version of this program

clang-doc options:

  --asset=<string>                  - User supplied asset path to override the default css and js files for html output
  --base=<string>                   - Base Directory for generated documentation.
                                      URLs will be rooted at this directory for HTML links.
  --doxygen                         - Use only doxygen-style comments to generate docs.
  --extra-arg=<string>              - Additional argument to append to the compiler command line
  --extra-arg-before=<string>       - Additional argument to prepend to the compiler command line
  --format=<value>                  - Format for outputted docs.
    =md                             -   Documentation in MD format.
    =html                           -   Documentation in HTML format.
    =json                           -   Documentation in JSON format
  --ftime-trace                     -
                                      Turn on time profiler. Generates clang-doc-tracing.json
  --ignore-map-errors               - Continue if files are not mapped correctly.
  --output=<string>                 - Directory for outputting generated files.
  -p <string>                       - Build path
  --pretty-json                     - Serialize JSON with whitespace.
  --project-name=<string>           - Name of project.
  --public                          - Document only public declarations.
  --repository=<string>             -
                                      URL of repository that hosts code.
                                      Used for links to definition locations.
  --repository-line-prefix=<string> - Prefix of line code for repository.
  --source-root=<string>            -
                                      Directory where processed files are stored.
                                      Links to definition locations will only be
                                      generated if the file is in this dir.
  --stylesheets=<string>            - CSS stylesheets to extend the default styles.
```

The default format is `json`.

The following flags only affect HTML output:
- `asset`
- `stylesheets`

The following flags control links to definition locations in HTML and JSON
output:
- `repository`
- `repository-line-prefix`
- `source-root`
