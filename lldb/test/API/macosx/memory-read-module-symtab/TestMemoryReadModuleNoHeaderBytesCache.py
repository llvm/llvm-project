import time
import lldb
import glob
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class MemoryReadModuleNoHeaderBytesCacheTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True
    SHARED_BUILD_TESTCASE = False

    def attach_to_process(self, pid):
        target = self.dbg.CreateTarget(None)
        self.assertTrue(target.IsValid(), "Got a vaid empty target.")
        error = lldb.SBError()
        attach_info = lldb.SBAttachInfo()
        attach_info.SetProcessID(pid)
        attach_info.SetIgnoreExisting(False)
        process = target.Attach(attach_info, error)
        self.assertSuccess(error, "Didn't attach successfully to %d" % (pid))
        return target, process

    @requireDarwin
    def test_memory_read_module_no_header_bytes_cache(self):
        """Attach to a process where no on-disk copy of the binary exists,
        with symbols.lldb-index-cache.type.memory-module-header-bytes
        disabled and memory-module-symtab enabled.
        Confirm that a DataFileCache symtab file is created for the
        binary read out of memory, but no 'headerbytes' file is."""
        self.build()
        exe = self.getBuildArtifact("a.out")

        # Use a file as a synchronization point between test and inferior: the
        # inferior writes its pid only after it has removed its binary.
        pid_file_path = lldbutil.append_to_process_working_directory(
            self, "pid_file_%d" % (int(time.time()))
        )
        self.addTearDownHook(
            lambda: self.run_platform_command("rm %s" % (pid_file_path))
        )

        cache_dir = os.path.join(self.getBuildDir(), "lldb-module-cache")
        self.runCmd('settings set -g symbols.lldb-index-cache.path "%s"' % (cache_dir))
        self.runCmd("settings set -g symbols.lldb-index-cache.type.symtab false")
        self.runCmd(
            "settings set -g symbols.lldb-index-cache.type.memory-module-symtab true"
        )
        self.runCmd(
            "settings set -g symbols.lldb-index-cache.type.memory-module-header-bytes false"
        )

        # Launch the process, so it can remove the binary before
        # lldb attaches.
        popen = self.spawnSubprocess(exe, [pid_file_path])
        pid = int(lldbutil.wait_for_file_on_target(self, pid_file_path))

        target, process = self.attach_to_process(pid)

        exe_module = target.FindModule(lldb.SBFileSpec("a.out"))
        self.assertTrue(exe_module.IsValid())
        self.assertTrue(
            exe_module.GetSymtabState() & lldb.eSymtabStateParsedFromObjectFile
        )

        # The memory module symtab is still cached, so the DataFileCache
        # is in use for this binary.
        symtab_glob = os.path.join(cache_dir, "llvmcache-*a.out*-symtab-*")
        self.assertEqual(
            len(glob.glob(symtab_glob)),
            1,
            "a.out's symtab was cached in %s" % (cache_dir),
        )

        # No module's header bytes were cached.  This glob also matches
        # the "<file>-<uuid>-sharedcache-<uuid>-headerbytes" form of the key.
        headerbytes_glob = os.path.join(cache_dir, "llvmcache-*-headerbytes")
        headerbytes_files = glob.glob(headerbytes_glob)
        self.assertEqual(
            len(headerbytes_files),
            0,
            "No headerbytes files should be created with "
            "memory-module-header-bytes disabled, found: %s" % (headerbytes_files),
        )

        process.Detach()
