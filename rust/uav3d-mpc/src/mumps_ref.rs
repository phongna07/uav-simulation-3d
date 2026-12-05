//! The real MUMPS 5.8.2 (libcoinmumps from the CasADi wheel) behind ripopt's MUMPS
//! interface, through the small C harness in `rust/tools/mumps_ref.c`. Validation only.
use ripopt::MumpsBackend;
use std::os::raw::{c_int, c_void};

extern "C" {
    fn mref_new(n: c_int, nz: c_int, irn: *const c_int, jcn: *const c_int, pivtol: f64, perm_scaling: c_int, pivot_order: c_int, scaling: c_int) -> *mut c_void;
    fn mref_set_pivtol(h: *mut c_void, pivtol: f64);
    fn mref_analyze(h: *mut c_void, a: *const f64) -> c_int;
    fn mref_factor(h: *mut c_void, a: *const f64) -> c_int;
    fn mref_solve(h: *mut c_void, rhs: *mut f64) -> c_int;
    fn mref_infog(h: *mut c_void, info: *mut c_int, infog: *mut c_int, rinfog: *mut f64);
    fn mref_free(h: *mut c_void);
    fn mref_keep(h: *mut c_void, keep: *mut c_int);
    fn mref_sym_perm(h: *mut c_void, out: *mut c_int) -> c_int;
    fn mref_scaling(h: *mut c_void, row: *mut f64, col: *mut f64) -> c_int;
}

/// Raw access for the validation tools (`rmumps_check`).
pub struct RawRef {
    pub h: *mut c_void,
    pub n: usize,
}

impl RawRef {
    pub fn new(n: usize, irn: &[i32], jcn: &[i32]) -> Self {
        let h = unsafe { mref_new(n as c_int, irn.len() as c_int, irn.as_ptr(), jcn.as_ptr(), 1e-6, 7, 7, 77) };
        RawRef { h, n }
    }
    pub fn analyze(&mut self, a: &[f64], pivtol: f64) -> i32 {
        unsafe {
            mref_set_pivtol(self.h, pivtol);
            mref_analyze(self.h, a.as_ptr())
        }
    }
    pub fn factor(&mut self, a: &[f64]) -> i32 {
        unsafe { mref_factor(self.h, a.as_ptr()) }
    }
    pub fn solve(&mut self, rhs: &mut [f64]) -> i32 {
        unsafe { mref_solve(self.h, rhs.as_mut_ptr()) }
    }
    pub fn infos(&self) -> ([i32; 80], [i32; 80], [f64; 40]) {
        let (mut i, mut g, mut r) = ([0; 80], [0; 80], [0.0; 40]);
        unsafe { mref_infog(self.h, i.as_mut_ptr(), g.as_mut_ptr(), r.as_mut_ptr()) };
        (i, g, r)
    }
    pub fn keep(&self) -> Vec<i32> {
        let mut k = vec![0; 500];
        unsafe { mref_keep(self.h, k.as_mut_ptr()) };
        k
    }
    pub fn sym_perm(&self) -> Vec<i32> {
        let mut o = vec![0; self.n];
        unsafe { mref_sym_perm(self.h, o.as_mut_ptr()) };
        o
    }
    pub fn scaling(&self) -> (Vec<f64>, Vec<f64>, i32) {
        let (mut r, mut c) = (vec![0.0; self.n], vec![0.0; self.n]);
        let got = unsafe { mref_scaling(self.h, r.as_mut_ptr(), c.as_mut_ptr()) };
        (r, c, got)
    }
}

impl Drop for RawRef {
    fn drop(&mut self) {
        unsafe { mref_free(self.h) };
    }
}

/// Optional recorder of every MUMPS call (env `RMUMPS_DUMP=<dir>`), used to build the
/// matrix corpus that `rmumps_check` replays against both implementations.
struct Dump(std::io::BufWriter<std::fs::File>);

impl Dump {
    fn open() -> Option<Dump> {
        let dir = std::env::var_os("RMUMPS_DUMP")?;
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let k = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::path::Path::new(&dir).join(format!("seq-{}-{k:05}.bin", std::process::id()));
        std::fs::File::create(path).ok().map(|f| Dump(std::io::BufWriter::new(f)))
    }
    fn w(&mut self, b: &[u8]) {
        use std::io::Write;
        let _ = self.0.write_all(b);
    }
    fn i32s(&mut self, v: &[i32]) {
        for x in v {
            self.w(&x.to_le_bytes());
        }
    }
    fn f64s(&mut self, v: &[f64]) {
        for x in v {
            self.w(&x.to_le_bytes());
        }
    }
}

pub struct RefMumps {
    h: *mut c_void,
    dump: Option<Dump>,
}

impl RefMumps {
    pub fn new() -> Self {
        RefMumps { h: std::ptr::null_mut(), dump: None }
    }
}

impl Default for RefMumps {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RefMumps {
    fn drop(&mut self) {
        if !self.h.is_null() {
            unsafe { mref_free(self.h) };
        }
    }
}

impl MumpsBackend for RefMumps {
    fn set_structure(&mut self, n: usize, irn: &[i32], jcn: &[i32]) {
        unsafe {
            if !self.h.is_null() {
                mref_free(self.h);
            }
            // IPOPT defaults: mumps_permuting_scaling 7, mumps_pivot_order 7, mumps_scaling 77
            self.h = mref_new(n as c_int, irn.len() as c_int, irn.as_ptr(), jcn.as_ptr(), 1e-6, 7, 7, 77);
        }
        self.dump = Dump::open();
        if let Some(d) = self.dump.as_mut() {
            d.w(b"S");
            d.i32s(&[n as i32, irn.len() as i32]);
            d.i32s(irn);
            d.i32s(jcn);
        }
    }
    fn analyze(&mut self, a: &[f64], pivtol: f64) -> i32 {
        unsafe {
            mref_set_pivtol(self.h, pivtol);
            let info = mref_analyze(self.h, a.as_ptr());
            if let Some(d) = self.dump.as_mut() {
                d.w(b"A");
                d.f64s(&[pivtol]);
                d.f64s(a);
                d.i32s(&[info]);
            }
            info
        }
    }
    fn factor(&mut self, a: &[f64]) -> (i32, i32) {
        unsafe {
            let info = mref_factor(self.h, a.as_ptr());
            let (mut i, mut g, mut r) = ([0; 80], [0; 80], [0.0; 40]);
            mref_infog(self.h, i.as_mut_ptr(), g.as_mut_ptr(), r.as_mut_ptr());
            if let Some(d) = self.dump.as_mut() {
                d.w(b"F");
                d.f64s(a);
                d.i32s(&[info, g[11]]);
            }
            (info, g[11])
        }
    }
    fn solve(&mut self, rhs: &mut [f64]) -> i32 {
        let rin = if self.dump.is_some() { rhs.to_vec() } else { Vec::new() };
        let info = unsafe { mref_solve(self.h, rhs.as_mut_ptr()) };
        if let Some(d) = self.dump.as_mut() {
            d.w(b"X");
            d.f64s(&rin);
            d.f64s(rhs);
            d.i32s(&[info]);
        }
        info
    }
}
