"""Linux x86-64 Landlock launcher for an unprivileged EvalPlus subprocess."""
import ctypes as C
import errno
import os
from pathlib import Path
import sys

lib=C.CDLL(None,use_errno=True)
def checked(result):
    if result<0: raise OSError(C.get_errno(),os.strerror(C.get_errno()))
    return result

read=1|4|8
all_fs=(1<<15)-1
class Rule(C.Structure):
    _pack_=1
    _fields_=[('access',C.c_uint64),('parent',C.c_int)]
ruleset=checked(lib.syscall(444,C.byref(C.c_uint64(all_fs)),8,0))
def allow(path,rights):
    if not Path(path).exists(): return
    fd=os.open(path,os.O_PATH)
    checked(lib.syscall(445,ruleset,1,C.byref(Rule(rights,fd)),0))
    os.close(fd)

for path in ['/usr','/venv/main','/lib','/lib64']:
    allow(path,read)
for path in ['/etc/ld.so.cache','/etc/localtime','/etc/passwd','/dev/urandom','/proc/meminfo','/proc/cpuinfo']:
    allow(path,4)
allow('/dev/shm',2|4|8|32|256|(1<<14))
allow('/dev/null',2|4)
allow(os.getcwd(),all_fs)
checked(lib.prctl(38,1,0,0,0))
checked(lib.syscall(446,ruleset,0))
os.close(ruleset)
sec=C.CDLL('libseccomp.so.2')
sec.seccomp_init.restype=C.c_void_p
ctx=C.c_void_p(sec.seccomp_init(0x7fff0000))
for name in ('socket','connect','ptrace','process_vm_readv','process_vm_writev','mount'):
    nr=sec.seccomp_syscall_resolve_name(name.encode())
    checked(sec.seccomp_rule_add(ctx,0x50000|errno.EPERM,nr,0))
checked(sec.seccomp_load(ctx))
if sys.argv[1:2]==['--lcb-worker']:
    import resource
    resource.setrlimit(resource.RLIMIT_AS,(3*2**30,3*2**30))
    resource.setrlimit(resource.RLIMIT_FSIZE,(16*2**20,16*2**20))
    resource.setrlimit(resource.RLIMIT_NPROC,(1,1))
    os.execv(sys.executable,[sys.executable,'worker.py'])
os.execv(sys.executable,[sys.executable,'-m','evalplus.evaluate',*sys.argv[1:]])
