#!/usr/bin/env python
"""Confined execution of the Python that CoSineVerifier-Tool-4B generates.

The verifier's prompt contains text written by the Challenger, so its tool calls
are untrusted code. Run as `python -I tool_sandbox.py <workdir>` with the code on
stdin. Before any of that code runs, this process drops to:

  * rlimits: CPU, address space, file size, open files, no core dumps
  * Landlock: read-only system + interpreter paths, write only to <workdir>,
    no TCP bind/connect
  * seccomp: an allow-list of what single-threaded numeric Python needs. Everything
    else (sockets, exec, fork/clone, signals, ptrace, chmod, chown, ...) gets EPERM.

Any layer failing to install aborts without running the code (fail closed), and
the caller reports a tool error to the model. The parent (`run_python`) also
clears the environment, so secrets such as HF_TOKEN are never inherited.
"""

from __future__ import annotations

import ctypes
import json
import os
import resource
import struct
import sys

# ---- Landlock (kernel >= 5.13; network rules need ABI >= 4, kernel >= 6.7) ----
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LL_RULE_PATH_BENEATH = 1
_LL_FS_EXECUTE = 1 << 0
_LL_FS_READ_FILE = 1 << 2
_LL_FS_READ_DIR = 1 << 3
_LL_FS_RO = _LL_FS_EXECUTE | _LL_FS_READ_FILE | _LL_FS_READ_DIR
_LL_FS_WRITE_FILE = 1 << 1
_LL_FS_TRUNCATE = 1 << 14  # ABI >= 3
_LL_FS_ALL = (1 << 15) - 1
_LL_NET_ALL = 0b11  # BIND_TCP | CONNECT_TCP
_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2

_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long


def _landlock(workdir: str) -> None:
    abi = _libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    if abi < 4:
        raise OSError(f"Landlock ABI >= 4 required (got {abi})")
    attr = struct.pack("=QQ", _LL_FS_ALL, _LL_NET_ALL)
    fd = _libc.syscall(
        _SYS_LANDLOCK_CREATE_RULESET,
        ctypes.c_char_p(attr),
        ctypes.c_size_t(len(attr)),
        ctypes.c_uint32(0),
    )
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")

    def allow(path: str, rights: int) -> None:
        if not os.path.exists(path):
            return
        pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            # Files only accept file rights, directories accept all of them.
            r = rights if os.path.isdir(path) else rights & (_LL_FS_EXECUTE | _LL_FS_READ_FILE | _LL_FS_WRITE_FILE | _LL_FS_TRUNCATE)
            rule = struct.pack("=Qi", r, pfd)
            if _libc.syscall(
                _SYS_LANDLOCK_ADD_RULE,
                ctypes.c_int(fd),
                ctypes.c_int(_LL_RULE_PATH_BENEATH),
                ctypes.c_char_p(rule),
                ctypes.c_uint32(0),
            ):
                raise OSError(ctypes.get_errno(), f"landlock_add_rule {path}")
        finally:
            os.close(pfd)

    for p in {"/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache", "/dev/null", "/dev/urandom",
              os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix), sys.prefix}:
        allow(p, _LL_FS_RO)
    allow(workdir, _LL_FS_ALL)
    if _libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(fd), ctypes.c_uint32(0)):
        raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    os.close(fd)


# ---- seccomp: allow-list, anything else gets EPERM (x86_64 syscall numbers) ----
_ALLOWED_SYSCALLS = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  # read write open close stat fstat lstat poll lseek mmap mprotect munmap brk
    13, 14, 15, 16, 17, 18, 19, 20, 21,  # rt_sigaction rt_sigprocmask rt_sigreturn ioctl pread64 pwrite64 readv writev access
    23, 24, 25, 28, 32, 33, 35,  # select sched_yield mremap madvise dup dup2 nanosleep
    39, 60, 63, 72, 77, 78, 79, 80, 81,  # getpid exit uname fcntl ftruncate getdents getcwd chdir fchdir
    82, 83, 84, 87, 89,  # rename mkdir rmdir unlink readlink
    96, 97, 98, 99, 100,  # gettimeofday getrlimit getrusage sysinfo times
    102, 104, 107, 108, 110, 111, 115, 131,  # getuid getgid geteuid getegid getppid getpgrp getgroups sigaltstack
    158, 186, 201, 202, 204, 218, 228, 229, 230, 231,  # arch_prctl gettid time futex sched_getaffinity set_tid_address
    # clock_gettime clock_getres clock_nanosleep exit_group
    217, 257, 258, 262, 263, 264, 267, 269, 270, 271,  # getdents64 openat mkdirat newfstatat unlinkat renameat
    # readlinkat faccessat pselect6 ppoll
    273, 302, 316, 318, 332, 334, 439,  # set_robust_list prlimit64 renameat2 getrandom statx rseq faccessat2
]
# Allowed syscalls that could still reach another process, so their arguments matter.
_SYS_FCNTL, _SYS_PRLIMIT64 = 72, 302
_FCNTL_SIGNAL_CMDS = (8, 10, 15, 1024)  # F_SETOWN F_SETSIG F_SETOWN_EX F_SETLEASE
_ARG0_LO, _ARG0_HI, _ARG1_LO = 16, 20, 24  # offsets into struct seccomp_data


def _seccomp() -> None:
    def stmt(code, k):
        return struct.pack("=HBBI", code, 0, 0, k)

    def jump(code, k, jt, jf):
        return struct.pack("=HBBI", code, jt, jf, k)

    BPF_LD_W_ABS, BPF_JEQ, BPF_JGE, BPF_RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, KILL, ERRNO_EPERM = 0x7FFF0000, 0x80000000, 0x00050000 | 1
    AUDIT_ARCH_X86_64 = 0xC000003E
    n = len(_ALLOWED_SYSCALLS)
    prog = [stmt(BPF_LD_W_ABS, 4), jump(BPF_JEQ, AUDIT_ARCH_X86_64, 1, 0), stmt(BPF_RET, KILL), stmt(BPF_LD_W_ABS, 0)]
    # x32 ABI numbers carry bit 30 and would otherwise alias the list below.
    prog += [jump(BPF_JGE, 0x40000000, 0, 1), stmt(BPF_RET, ERRNO_EPERM)]
    # fcntl: no commands that make the kernel signal another process.
    block = [stmt(BPF_LD_W_ABS, _ARG1_LO)]
    for cmd in _FCNTL_SIGNAL_CMDS:
        block += [jump(BPF_JEQ, cmd, 0, 1), stmt(BPF_RET, ERRNO_EPERM)]
    block.append(stmt(BPF_LD_W_ABS, 0))
    prog += [jump(BPF_JEQ, _SYS_FCNTL, 0, len(block))] + block
    # prlimit64: own process only (pid 0).
    block = [
        stmt(BPF_LD_W_ABS, _ARG0_LO),
        jump(BPF_JEQ, 0, 1, 0),
        stmt(BPF_RET, ERRNO_EPERM),
        stmt(BPF_LD_W_ABS, _ARG0_HI),
        jump(BPF_JEQ, 0, 1, 0),
        stmt(BPF_RET, ERRNO_EPERM),
        stmt(BPF_LD_W_ABS, 0),
    ]
    prog += [jump(BPF_JEQ, _SYS_PRLIMIT64, 0, len(block))] + block
    for i, nr in enumerate(_ALLOWED_SYSCALLS):
        prog.append(jump(BPF_JEQ, nr, n - i, 0))
    prog.append(stmt(BPF_RET, ERRNO_EPERM))
    prog.append(stmt(BPF_RET, ALLOW))
    raw = b"".join(prog)
    buf = ctypes.create_string_buffer(raw)

    class Fprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    fp = Fprog(len(prog), ctypes.addressof(buf))
    if _libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(fp), 0, 0):
        raise OSError(ctypes.get_errno(), "seccomp")


def _rlimits() -> None:
    for lim, val in (
        (resource.RLIMIT_CPU, int(os.environ.get("TOOL_CPU_SECS", "5"))),
        (resource.RLIMIT_AS, 4 << 30),
        (resource.RLIMIT_FSIZE, 1 << 20),
        (resource.RLIMIT_NOFILE, 64),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(lim, (val, val))


# Advertised by the model's tool description ("common packages are pre-imported").
_PRELUDE = (
    "import math, cmath, re, collections, itertools, functools, fractions, decimal, "
    "statistics, random, string, json, operator, heapq, bisect, datetime\n"
    "from fractions import Fraction\nfrom decimal import Decimal\n"
)


def strip_fence(code: str) -> str:
    s = code.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s


def _main() -> None:
    workdir = sys.argv[1]
    code = strip_fence(sys.stdin.read())
    try:
        _rlimits()
        if _libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
            raise OSError(ctypes.get_errno(), "no_new_privs")
        _landlock(workdir)
        _seccomp()
    except Exception as exc:  # fail closed: never run the code unconfined
        print(json.dumps({"sandbox_error": repr(exc)}), file=sys.stderr)
        os._exit(99)
    os.chdir(workdir)
    g = {"__name__": "__main__", "__builtins__": __builtins__}
    exec(compile(_PRELUDE, "<prelude>", "exec"), g)
    exec(compile(code, "<tool>", "exec"), g)


if __name__ == "__main__":
    _main()
