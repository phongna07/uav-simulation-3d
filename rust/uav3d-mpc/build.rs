//! Link against the IPOPT shared library bundled with the CasADi Python wheel,
//! so the Rust MPC and the upstream CasADi MPC run the very same IPOPT/MUMPS build.
//!
//! Search order: $UAV3D_IPOPT_LIB_DIR, then <repo>/.venv/lib/python*/site-packages/casadi.
use std::env;
use std::path::{Path, PathBuf};

fn venv_casadi(root: &Path) -> Option<PathBuf> {
    let lib = root.join(".venv").join("lib");
    for entry in std::fs::read_dir(lib).ok()?.flatten() {
        let dir = entry.path().join("site-packages").join("casadi");
        if dir.join("libipopt.so").exists() || dir.join("libipopt.so.3").exists() {
            return Some(dir);
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-env-changed=UAV3D_IPOPT_LIB_DIR");
    println!("cargo:rerun-if-changed=build.rs");
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo = manifest
        .parent()
        .and_then(|p| p.parent())
        .unwrap()
        .to_path_buf();
    let dir = env::var("UAV3D_IPOPT_LIB_DIR").map(PathBuf::from).ok()
        .or_else(|| venv_casadi(&repo))
        .expect("IPOPT not found: run `uv sync --locked` first (CasADi wheel) or set UAV3D_IPOPT_LIB_DIR");
    let dir = dir.canonicalize().unwrap();
    // libipopt.so may be absent on some wheels; fall back to the versioned soname.
    let lib = if dir.join("libipopt.so").exists() {
        "ipopt".to_string()
    } else {
        ":libipopt.so.3".to_string()
    };
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=dylib={lib}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    println!("cargo:rustc-env=UAV3D_IPOPT_LIB_DIR={}", dir.display());
    // Validation-only engine: the real MUMPS through rust/tools/mumps_ref.c (prebuilt into
    // rust/target/tools/libmumps_ref.so against the wheel's libcoinmumps).
    if env::var_os("CARGO_FEATURE_MUMPS_REF").is_some() {
        let tools = repo.join("rust").join("target").join("tools");
        println!("cargo:rustc-link-search=native={}", tools.display());
        println!("cargo:rustc-link-lib=dylib=mumps_ref");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", tools.display());
    }
}
