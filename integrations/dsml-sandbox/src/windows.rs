//! Job Objects.

use super::Sandbox;
use dsml_core::{DsmlError, Result};
use std::io;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::process::{Child, Command};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::JobObjects::*;
use windows_sys::Win32::System::Threading::{CREATE_NO_WINDOW, CREATE_SUSPENDED};

#[link(name = "ntdll")]
extern "system" {
    /// Resumes all threads of a process. The documented way needs the handle of the first thread, which
    /// the standard library does not hand out.
    fn NtResumeProcess(process: HANDLE) -> i32;
}

pub fn check(s: &Sandbox) -> Result<()> {
    if !s.all_files || !s.network {
        return Err(DsmlError::security(
            "on Windows this sandbox cannot restrict files or the network. Run the program on Linux, or \
             use Sandbox::resources_only() if limiting resources is enough",
        ));
    }
    Ok(())
}

/// The job; closing it ends every process in it.
pub struct Guard(HANDLE);

impl Guard {
    pub fn kill(&self) {
        // SAFETY: the handle is open until `drop`
        unsafe { TerminateJobObject(self.0, 1) };
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        // SAFETY: closed only here
        unsafe { CloseHandle(self.0) };
    }
}

fn failed(what: &str) -> DsmlError {
    DsmlError::security(format!("{what}: {}", io::Error::last_os_error()))
}

fn job(s: &Sandbox) -> Result<Guard> {
    // SAFETY: a new, unnamed job
    let h = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if h.is_null() {
        return Err(failed("cannot create a job object"));
    }
    let job = Guard(h);
    let mut l = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    let b = &mut l.BasicLimitInformation;
    b.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
        | JOB_OBJECT_LIMIT_JOB_MEMORY
        | JOB_OBJECT_LIMIT_JOB_TIME;
    if !s.subprocesses {
        b.LimitFlags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
        b.ActiveProcessLimit = 1;
    }
    // in units of 100 ns
    b.PerJobUserTimeLimit = i64::try_from(s.cpu_seconds)
        .unwrap_or(i64::MAX)
        .saturating_mul(10_000_000);
    l.JobMemoryLimit = usize::try_from(s.memory).unwrap_or(usize::MAX);
    // no clipboard, no messages to other programs' windows, no logging off
    let ui = JOBOBJECT_BASIC_UI_RESTRICTIONS {
        UIRestrictionsClass: 0xff,
    };
    // SAFETY: each pointer is valid for the size that is passed with it
    let done = unsafe {
        SetInformationJobObject(
            h,
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&l).cast(),
            std::mem::size_of_val(&l) as u32,
        ) != 0
            && SetInformationJobObject(
                h,
                JobObjectBasicUIRestrictions,
                std::ptr::from_ref(&ui).cast(),
                std::mem::size_of_val(&ui) as u32,
            ) != 0
    };
    if done {
        Ok(job)
    } else {
        Err(failed("cannot limit the job object"))
    }
}

pub fn spawn(mut cmd: Command, s: &Sandbox) -> Result<(Child, Guard)> {
    let job = job(s)?;
    // it must not run before it is in the job
    let mut child = cmd
        .creation_flags(CREATE_SUSPENDED | CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| DsmlError::security(format!("cannot start the sandboxed program: {e}")))?;
    let process: HANDLE = child.as_raw_handle();
    // SAFETY: both handles are open
    let started =
        unsafe { AssignProcessToJobObject(job.0, process) != 0 && NtResumeProcess(process) >= 0 };
    if !started {
        let e = failed("cannot put the program into its job object");
        let _ = child.kill();
        let _ = child.wait();
        return Err(e);
    }
    Ok((child, job))
}
