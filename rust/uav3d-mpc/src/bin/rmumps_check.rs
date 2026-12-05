//! Replays MUMPS call sequences recorded with `RMUMPS_DUMP` against the real MUMPS 5.8.2
//! and against `rmumps`, and reports where the two differ. Validation tool only.
use std::io::Read;
use uav3d_mpc::mumps_ref::RawRef;

struct Rd<'a>(&'a [u8], usize);
impl Rd<'_> {
    fn tag(&mut self) -> Option<u8> {
        let t = *self.0.get(self.1)?;
        self.1 += 1;
        Some(t)
    }
    fn i32s(&mut self, n: usize) -> Vec<i32> {
        let v = (0..n).map(|k| i32::from_le_bytes(self.0[self.1 + 4 * k..self.1 + 4 * k + 4].try_into().unwrap())).collect();
        self.1 += 4 * n;
        v
    }
    fn f64s(&mut self, n: usize) -> Vec<f64> {
        let v = (0..n).map(|k| f64::from_le_bytes(self.0[self.1 + 8 * k..self.1 + 8 * k + 8].try_into().unwrap())).collect();
        self.1 += 8 * n;
        v
    }
}

#[derive(Default)]
struct Stats {
    analyses: usize,
    ana_ok: usize,
    perm_eq: usize,
    scal_maxrel: f64,
    nsteps_eq: usize,
    factors: usize,
    info_eq: usize,
    inertia_eq: usize,
    solves: usize,
    sol_maxrel: f64,
    berr_ref: f64,
    berr_rs: f64,
    t_fac_ref: f64,
    t_fac_rs: f64,
    t_sol_ref: f64,
    t_sol_rs: f64,
    t_ref: f64,
    t_rs: f64,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let verbose = std::env::var_os("V").is_some();
    let mut st = Stats::default();
    let mut files: Vec<_> = args[1..].to_vec();
    files.sort();
    for path in &files {
        let mut buf = Vec::new();
        std::fs::File::open(path).unwrap().read_to_end(&mut buf).unwrap();
        let mut r = Rd(&buf, 0);
        let (mut n, mut nz) = (0usize, 0usize);
        let mut rf: Option<RawRef> = None;
        let mut rs = rmumps::Mumps::new();
        let mut rs_ok = false;
        let (mut sirn, mut sjcn, mut alast): (Vec<i32>, Vec<i32>, Vec<f64>) = (vec![], vec![], vec![]);
        while let Some(t) = r.tag() {
            match t {
                b'S' => {
                    let h = r.i32s(2);
                    n = h[0] as usize;
                    nz = h[1] as usize;
                    let irn = r.i32s(nz);
                    let jcn = r.i32s(nz);
                    rf = Some(RawRef::new(n, &irn, &jcn));
                    sirn = irn.clone();
                    sjcn = jcn.clone();
                    rs.set_structure(n, &irn, &jcn);
                }
                b'A' => {
                    let piv = r.f64s(1)[0];
                    let a = r.f64s(nz);
                    let _info = r.i32s(1);
                    let rfm = rf.as_mut().unwrap();
                    let t0 = std::time::Instant::now();
                    let i_ref = rfm.analyze(&a, piv);
                    st.t_ref += t0.elapsed().as_secs_f64();
                    let t0 = std::time::Instant::now();
                    let i_rs = rs.analyze(&a, piv);
                    st.t_rs += t0.elapsed().as_secs_f64();
                    st.analyses += 1;
                    rs_ok = i_rs == 0;
                    if i_rs != 0 || i_ref != 0 {
                        println!("{path}: analyze info ref {i_ref} rs {i_rs}");
                        continue;
                    }
                    st.ana_ok += 1;
                    let an = rs.analysis.as_ref().unwrap();
                    let sp = rfm.sym_perm();
                    let same = (0..n).all(|i| sp[i] == an.tree.sym_perm[i + 1]);
                    if same {
                        st.perm_eq += 1;
                    } else if verbose {
                        let nd = (0..n).filter(|&i| sp[i] != an.tree.sym_perm[i + 1]).count();
                        println!("{path}: SYM_PERM differs in {nd}/{n}");
                    }
                    let (row, _col, _) = rfm.scaling();
                    for i in 0..n {
                        let d = (row[i] - an.scaling[i + 1]).abs() / row[i].abs().max(1e-300);
                        st.scal_maxrel = st.scal_maxrel.max(d);
                    }
                    let keep = rfm.keep();
                    if keep[27] as usize == an.tree.nsteps {
                        st.nsteps_eq += 1;
                    } else if verbose {
                        println!("{path}: NSTEPS ref {} rs {} K93 {} {} K94 {} {}", keep[27], an.tree.nsteps, keep[92], an.keep93, keep[93], an.keep94);
                    }
                }
                b'F' => {
                    let a = r.f64s(nz);
                    let _x = r.i32s(2);
                    let rfm = rf.as_mut().unwrap();
                    let t0 = std::time::Instant::now();
                    let i_ref = rfm.factor(&a);
                    st.t_ref += t0.elapsed().as_secs_f64();
                    st.t_fac_ref += t0.elapsed().as_secs_f64();
                    alast = a.clone();
                    let (_, g, _) = rfm.infos();
                    st.factors += 1;
                    if !rs_ok {
                        continue;
                    }
                    let t0 = std::time::Instant::now();
                    let (i_rs, neg_rs) = rs.factor(&a);
                    st.t_rs += t0.elapsed().as_secs_f64();
                    st.t_fac_rs += t0.elapsed().as_secs_f64();
                    if i_rs == i_ref {
                        st.info_eq += 1;
                    } else if verbose {
                        println!("{path}: factor info ref {i_ref} rs {i_rs}");
                    }
                    if neg_rs == g[11] {
                        st.inertia_eq += 1;
                    } else if verbose {
                        println!("{path}: inertia ref {} rs {neg_rs}", g[11]);
                    }
                }
                b'X' => {
                    let rin = r.f64s(n);
                    let _rout = r.f64s(n);
                    let _info = r.i32s(1);
                    let rfm = rf.as_mut().unwrap();
                    let mut x1 = rin.clone();
                    let t0 = std::time::Instant::now();
                    rfm.solve(&mut x1);
                    st.t_ref += t0.elapsed().as_secs_f64();
                    st.t_sol_ref += t0.elapsed().as_secs_f64();
                    if !rs_ok {
                        continue;
                    }
                    let mut x2 = rin.clone();
                    let t0 = std::time::Instant::now();
                    let i2 = rs.solve(&mut x2);
                    st.t_rs += t0.elapsed().as_secs_f64();
                    st.t_sol_rs += t0.elapsed().as_secs_f64();
                    if i2 != 0 {
                        continue;
                    }
                    st.solves += 1;
                    let nrm = x1.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
                    let d = x1.iter().zip(&x2).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                    st.sol_maxrel = st.sol_maxrel.max(d / nrm);
                    st.berr_ref = st.berr_ref.max(berr(&sirn, &sjcn, &alast, &x1, &rin));
                    st.berr_rs = st.berr_rs.max(berr(&sirn, &sjcn, &alast, &x2, &rin));
                }
                _ => panic!("bad record"),
            }
        }
    }
    println!(
        "analyses {} ok {} sym_perm equal {} nsteps equal {} max rel scaling diff {:.3e}",
        st.analyses, st.ana_ok, st.perm_eq, st.nsteps_eq, st.scal_maxrel
    );
    println!("factorizations {} INFO equal {} inertia equal {}", st.factors, st.info_eq, st.inertia_eq);
    println!("solves compared {} max rel solution diff {:.3e}", st.solves, st.sol_maxrel);
    println!("max normwise backward error ref {:.3e} rmumps {:.3e}", st.berr_ref, st.berr_rs);
    println!("time ref {:.3}s rmumps {:.3}s", st.t_ref, st.t_rs);
    println!("  factor ref {:.3}s rmumps {:.3}s; solve ref {:.3}s rmumps {:.3}s", st.t_fac_ref, st.t_fac_rs, st.t_sol_ref, st.t_sol_rs);
}

/// ||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf) for a symmetric triplet matrix.
fn berr(irn: &[i32], jcn: &[i32], a: &[f64], x: &[f64], b: &[f64]) -> f64 {
    let n = x.len();
    let mut r = b.to_vec();
    let mut rowsum = vec![0.0f64; n];
    for k in 0..a.len() {
        let (i, j) = (irn[k] as usize - 1, jcn[k] as usize - 1);
        r[i] -= a[k] * x[j];
        rowsum[i] += a[k].abs();
        if i != j {
            r[j] -= a[k] * x[i];
            rowsum[j] += a[k].abs();
        }
    }
    let inf = |v: &[f64]| v.iter().fold(0.0f64, |m, z| m.max(z.abs()));
    inf(&r) / (inf(&rowsum) * inf(x) + inf(b)).max(1e-300)
}
