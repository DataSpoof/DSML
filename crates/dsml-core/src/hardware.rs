//! Hardware detection used by the adaptive execution planner.

use std::fmt;

/// Detected CPU capabilities.
#[derive(Clone, Debug, PartialEq)]
pub struct HardwareInfo {
    pub logical_cores: usize,
    pub arch: &'static str,
    pub os: &'static str,
    pub sse42: bool,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub neon: bool,
    /// GPU backends compiled into this build. DSML 0.1 is CPU-only.
    pub gpu_backends: Vec<&'static str>,
}

impl HardwareInfo {
    pub fn detect() -> Self {
        #[allow(unused_mut)]
        let mut h = HardwareInfo {
            logical_cores: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            arch: std::env::consts::ARCH,
            os: std::env::consts::OS,
            sse42: false,
            avx2: false,
            fma: false,
            avx512f: false,
            neon: cfg!(target_arch = "aarch64"),
            gpu_backends: Vec::new(),
        };
        #[cfg(target_arch = "x86_64")]
        {
            h.sse42 = is_x86_feature_detected!("sse4.2");
            h.avx2 = is_x86_feature_detected!("avx2");
            h.fma = is_x86_feature_detected!("fma");
            h.avx512f = is_x86_feature_detected!("avx512f");
        }
        h
    }
    /// Widest SIMD instruction set available.
    pub fn best_simd(&self) -> &'static str {
        if self.avx512f {
            "AVX-512"
        } else if self.avx2 {
            "AVX2"
        } else if self.neon {
            "NEON"
        } else if self.sse42 {
            "SSE4.2"
        } else {
            "scalar"
        }
    }
}

impl fmt::Display for HardwareInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} / {} — {} logical cores, SIMD: {}, GPU backends: {}",
            self.os,
            self.arch,
            self.logical_cores,
            self.best_simd(),
            if self.gpu_backends.is_empty() {
                "none (CPU build)".to_string()
            } else {
                self.gpu_backends.join(", ")
            }
        )
    }
}
