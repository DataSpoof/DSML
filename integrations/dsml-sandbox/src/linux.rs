//! Resource limits, Landlock (files, network) and seccomp (system calls).

use super::Sandbox;
use dsml_core::{DsmlError, Result};
use std::ffi::CString;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command};

// ---------------------------------------------------------------- Landlock

/// `struct landlock_ruleset_attr`; older kernels accept the longer struct when the rest is zero.
#[repr(C)]
#[derive(Default)]
struct RulesetAttr {
    fs: u64,
    net: u64,
    scoped: u64,
}
#[repr(C, packed)]
struct PathAttr {
    allowed: u64,
    parent: i32,
}
const EXECUTE: u64 = 1;
const WRITE_FILE: u64 = 1 << 1;
const READ_FILE: u64 = 1 << 2;
const READ_DIR: u64 = 1 << 3;
const TRUNCATE: u64 = 1 << 14;
const IOCTL_DEV: u64 = 1 << 15;
const FILE_RIGHTS: u64 = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV;
/// Signals and abstract sockets only within the sandbox (version 6).
const SCOPES: u64 = 0b11;

/// Version of Landlock in this kernel; 0 if there is none.
fn landlock_version() -> i64 {
    let none = std::ptr::null::<u8>();
    // SAFETY: with these arguments the call only reports the version
    let v = unsafe { libc::syscall(libc::SYS_landlock_create_ruleset, none, 0usize, 1u32) };
    v.max(0)
}

/// All rights that version `v` knows. Handling a right means: forbidden unless a rule allows it.
fn all_rights(v: i64) -> u64 {
    let bits = match v {
        ..=1 => 13,
        2 => 14,
        3 | 4 => 15,
        _ => 16,
    };
    (1 << bits) - 1
}

const SYSTEM: [&str; 9] = [
    "/usr",
    "/lib",
    "/lib64",
    "/lib32",
    "/bin",
    "/sbin",
    "/etc/ld.so.cache",
    "/etc/alternatives",
    "/etc/localtime",
];
const DEVICES: [&str; 4] = ["/dev/null", "/dev/zero", "/dev/random", "/dev/urandom"];

fn ruleset(s: &Sandbox, version: i64) -> io::Result<OwnedFd> {
    let all = all_rights(version);
    let attr = RulesetAttr {
        fs: if s.all_files { 0 } else { all },
        net: 0, // seccomp closes the network completely
        scoped: if version >= 6 { SCOPES } else { 0 },
    };
    let size = std::mem::size_of::<RulesetAttr>();
    // SAFETY: `attr` is valid for `size` bytes
    let fd = unsafe { libc::syscall(libc::SYS_landlock_create_ruleset, &attr, size, 0u32) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a new descriptor that nobody else owns
    let set = unsafe { OwnedFd::from_raw_fd(fd as i32) };
    if s.all_files {
        return Ok(set);
    }
    let read = EXECUTE | READ_FILE | READ_DIR;
    for p in SYSTEM {
        allow(&set, Path::new(p), read, true)?;
    }
    for p in DEVICES {
        allow(&set, Path::new(p), (READ_FILE | WRITE_FILE) & all, true)?;
    }
    for p in &s.read {
        allow(&set, p, read, false)?;
    }
    for p in &s.write {
        allow(&set, p, all, false)?;
    }
    Ok(set)
}

fn allow(set: &OwnedFd, path: &Path, rights: u64, optional: bool) -> io::Result<()> {
    let about = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
    let name = CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: a valid C string
    let fd = unsafe { libc::open(name.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
    if fd < 0 {
        let e = io::Error::last_os_error();
        let missing = optional && e.kind() == io::ErrorKind::NotFound;
        return if missing { Ok(()) } else { Err(about(e)) };
    }
    // SAFETY: a new descriptor that nobody else owns
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    // folder rights on a plain file are an error
    let folder = std::fs::metadata(path).map_err(about)?.is_dir();
    let attr = PathAttr {
        allowed: if folder { rights } else { rights & FILE_RIGHTS },
        parent: fd.as_raw_fd(),
    };
    // SAFETY: rule type 1 takes a `landlock_path_beneath_attr`
    let r = unsafe {
        libc::syscall(
            libc::SYS_landlock_add_rule,
            set.as_raw_fd(),
            1u32,
            &attr,
            0u32,
        )
    };
    if r != 0 {
        return Err(about(io::Error::last_os_error()));
    }
    Ok(())
}

// ---------------------------------------------------------------- seccomp

#[cfg(target_arch = "x86_64")]
const ARCH: u32 = 0xc000_003e;
#[cfg(target_arch = "aarch64")]
const ARCH: u32 = 0xc000_00b7;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("dsml-sandbox supports x86_64 and aarch64 on Linux");

const ALLOW: u32 = 0x7fff_0000;
const KILL: u32 = 0x8000_0000;
const fn error(code: i32) -> u32 {
    0x0005_0000 | code as u32
}

/// Calls that ordinary programs do not need and that have a history of kernel bugs, reach into
/// other processes, or would get around the other rules.
const FORBIDDEN: &[i64] = &[
    libc::SYS_ptrace,
    libc::SYS_process_vm_readv,
    libc::SYS_process_vm_writev,
    libc::SYS_pidfd_getfd,
    libc::SYS_kcmp,
    libc::SYS_mount,
    libc::SYS_umount2,
    libc::SYS_pivot_root,
    libc::SYS_chroot,
    libc::SYS_open_tree,
    libc::SYS_move_mount,
    libc::SYS_fsopen,
    libc::SYS_fsconfig,
    libc::SYS_fsmount,
    libc::SYS_fspick,
    libc::SYS_mount_setattr,
    libc::SYS_unshare,
    libc::SYS_setns,
    libc::SYS_bpf,
    libc::SYS_perf_event_open,
    libc::SYS_userfaultfd,
    libc::SYS_init_module,
    libc::SYS_finit_module,
    libc::SYS_delete_module,
    libc::SYS_kexec_load,
    libc::SYS_reboot,
    libc::SYS_swapon,
    libc::SYS_swapoff,
    libc::SYS_acct,
    libc::SYS_settimeofday,
    libc::SYS_clock_settime,
    libc::SYS_clock_adjtime,
    libc::SYS_adjtimex,
    libc::SYS_sethostname,
    libc::SYS_setdomainname,
    libc::SYS_add_key,
    libc::SYS_request_key,
    libc::SYS_keyctl,
    libc::SYS_open_by_handle_at,
    libc::SYS_name_to_handle_at,
    libc::SYS_quotactl,
    libc::SYS_syslog,
    libc::SYS_personality,
    // io_uring opens files and sockets without the calls that are filtered here
    libc::SYS_io_uring_setup,
    libc::SYS_io_uring_enter,
    libc::SYS_io_uring_register,
    // leaving the process group would escape being killed with it
    libc::SYS_setsid,
    libc::SYS_setpgid,
];

fn op(code: u32, k: u32, jt: u8, jf: u8) -> libc::sock_filter {
    libc::sock_filter {
        code: code as u16,
        jt,
        jf,
        k,
    }
}
const LOAD: u32 = 0x20; // BPF_LD | BPF_W | BPF_ABS
const EQUAL: u32 = 0x15; // BPF_JMP | BPF_JEQ | BPF_K
const AT_LEAST: u32 = 0x35; // BPF_JMP | BPF_JGE | BPF_K
const ANY_BIT: u32 = 0x45; // BPF_JMP | BPF_JSET | BPF_K
const RETURN: u32 = 0x06;

/// The filter program. Offsets into the call data: 0 number, 4 architecture, 16 first argument.
fn filter(s: &Sandbox, scoped_signals: bool) -> Vec<libc::sock_filter> {
    let mut p = vec![
        op(LOAD, 4, 0, 0),
        op(EQUAL, ARCH, 1, 0),
        op(RETURN, KILL, 0, 0),
        op(LOAD, 0, 0, 0),
        // x86-64 has a second set of numbers for the x32 variant, which would get around the list
        op(AT_LEAST, 0x4000_0000, 0, 1),
        op(RETURN, KILL, 0, 0),
    ];
    let mut deny = |calls: &[i64], code: i32| {
        for &c in calls {
            p.push(op(EQUAL, c as u32, 0, 1));
            p.push(op(RETURN, error(code), 0, 0));
        }
    };
    deny(FORBIDDEN, libc::EPERM);
    // its flags are behind a pointer, which a filter cannot follow; libc then falls back to clone
    deny(&[libc::SYS_clone3], libc::ENOSYS);
    if !s.network {
        deny(&[libc::SYS_socket], libc::EPERM);
    }
    if !scoped_signals {
        // without Landlock's help the only way to protect the user's other programs
        let kill = [
            libc::SYS_kill,
            libc::SYS_tkill,
            libc::SYS_tgkill,
            libc::SYS_rt_sigqueueinfo,
            libc::SYS_rt_tgsigqueueinfo,
            libc::SYS_pidfd_send_signal,
        ];
        deny(&kill, libc::EPERM);
    }
    #[cfg(target_arch = "x86_64")]
    if !s.subprocesses {
        deny(&[libc::SYS_fork, libc::SYS_vfork], libc::EPERM);
    }
    // clone: new namespaces never, new processes if allowed, threads always
    let namespaces = 0x7e02_0080u32;
    p.push(op(EQUAL, libc::SYS_clone as u32, 0, 4));
    p.push(op(LOAD, 16, 0, 0));
    p.push(op(ANY_BIT, namespaces, 1, 0));
    let thread = libc::CLONE_THREAD as u32;
    p.push(op(ANY_BIT, if s.subprocesses { !0 } else { thread }, 1, 0));
    p.push(op(RETURN, error(libc::EPERM), 0, 0));
    p.push(op(RETURN, ALLOW, 0, 0));
    p
}

// ---------------------------------------------------------------- starting

pub fn check(s: &Sandbox) -> Result<()> {
    if !s.all_files && landlock_version() == 0 {
        return Err(DsmlError::security(
            "this kernel cannot restrict file access (Landlock is missing or switched off)",
        ));
    }
    Ok(())
}

/// Ends the whole process group.
pub struct Guard(i32);

impl Guard {
    pub fn kill(&self) {
        // SAFETY: a negative number means the process group, which the child leads
        unsafe { libc::kill(-self.0, libc::SIGKILL) };
    }
}

fn ok(r: i64) -> io::Result<()> {
    if r < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

pub fn spawn(mut cmd: Command, s: &Sandbox) -> Result<(Child, Guard)> {
    let version = landlock_version();
    let rules = match version {
        0 => None,
        v if s.all_files && v < 6 => None,
        v => Some(ruleset(s, v)?),
    };
    let program = filter(s, version >= 6);
    // several descriptors per library are normal; processes cannot be counted per sandbox
    let limits = [
        (libc::RLIMIT_AS, s.memory),
        (libc::RLIMIT_CPU, s.cpu_seconds),
        (libc::RLIMIT_FSIZE, s.file_size),
        (libc::RLIMIT_CORE, 0),
        (libc::RLIMIT_NOFILE, 256),
    ];
    let parent = std::process::id() as i32;
    let prepare = move || {
        // Between fork and exec only system calls are allowed: no memory allocation, no locks.
        // SAFETY: plain system calls on values that were prepared before the fork
        unsafe {
            ok(libc::setpgid(0, 0).into())?;
            for (what, value) in limits {
                let l = libc::rlimit {
                    rlim_cur: value,
                    rlim_max: value,
                };
                ok(libc::setrlimit(what, &l).into())?;
            }
            // die with the parent, which may already be gone
            ok(libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL).into())?;
            if libc::getppid() != parent {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            // files that other libraries opened without the close-on-exec mark (4 sets the mark)
            ok(libc::syscall(libc::SYS_close_range, 3u32, u32::MAX, 4u32))?;
            ok(libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0).into())?;
            if let Some(r) = &rules {
                ok(libc::syscall(
                    libc::SYS_landlock_restrict_self,
                    r.as_raw_fd(),
                    0u32,
                ))?;
            }
            let f = libc::sock_fprog {
                len: program.len() as u16,
                filter: program.as_ptr() as *mut _,
            };
            // SECCOMP_SET_MODE_FILTER
            ok(libc::syscall(libc::SYS_seccomp, 1u32, 0u32, &f))
        }
    };
    // SAFETY: `prepare` keeps to system calls, see above
    unsafe { cmd.pre_exec(prepare) };
    let child = cmd
        .spawn()
        .map_err(|e| DsmlError::security(format!("cannot start the sandboxed program: {e}")))?;
    let guard = Guard(child.id() as i32);
    Ok((child, guard))
}
