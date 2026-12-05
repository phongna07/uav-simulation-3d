"""MPC solver backend of the ``ours`` controller (compatibility layer, opt-in).

* ``python`` (default): upstream ``mpc_problem.MPCProblem`` (CasADi Opti + IPOPT), untouched.
* ``rust``: ``uav3d.mpc_rust.RustMPCProblem``. The same NLP is built and differentiated in Rust,
  then solved by the same IPOPT/MUMPS build with the same options.
* ``rust-native``: ``uav3d.mpc_rust.RustNativeMPCProblem``. The same Rust NLP, solved by
  ``ripopt`` and ``rmumps``, line-by-line Rust ports of IPOPT 3.14.19 and MUMPS 5.8.2 restricted
  to the code paths these options reach (``rust/ripopt``, ``rust/rmumps``). No C/Fortran solver.
* ``compare``: upstream's MPC drives the mission exactly as with ``python``. After each timed
  planner call, outside the measured time, the Rust MPC re-solves the identical problem
  from the identical warm start. Both results and timings go to ``mpc_compare.jsonl``.
* ``compare-native``: as ``compare``, with the ``rust-native`` solver as the shadow.

Every non-``python`` backend rebinds one name, ``robot_jps.MPCProblem``, which upstream uses to
build each UAV's MPC. No upstream file or function body changes; sensing, corridors,
formation, mode logic and the fallback stay upstream. Other controllers never use
``MPCProblem``, so the option is rejected for them.
"""
import numpy as np

BACKENDS = ("python","rust","rust-native","compare","compare-native")
COMPARE_FILE = "mpc_compare.jsonl"


def install(backend, controller):
    """Select the MPC class upstream's Robot builds; returns the config.json record."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown MPC backend {backend!r}")
    if backend == "python":
        return dict(name="python",applies_to="ours",implementation="upstream mpc_problem.MPCProblem")
    if controller != "ours":
        raise ValueError(f"--mpc-backend {backend} applies to the 'ours' controller only "
                         f"(got {controller!r})")
    from . import mpc_rust
    mpc_rust.load_library()
    import robot_jps
    import mpc_problem
    if robot_jps.MPCProblem is not mpc_problem.MPCProblem:
        raise RuntimeError("robot_jps.MPCProblem was already replaced in this process")
    native = backend.endswith("native")
    rust_class = mpc_rust.RustNativeMPCProblem if native else mpc_rust.RustMPCProblem
    if backend.startswith("rust"):
        robot_jps.MPCProblem = rust_class
        implementation = f"rust/uav3d-mpc via uav3d.mpc_rust.{rust_class.__name__}"
    else:
        robot_jps.MPCProblem = shadow_class(rust_class)
        implementation = (f"upstream MPCProblem drives; {rust_class.__name__} re-solves each "
                          "problem untimed")
    solver = (NATIVE_SOLVER if native else
              "IPOPT 3.14 from the CasADi wheel, upstream IPOPT_OPTIONS, linear_solver=mumps")
    return dict(name=backend,applies_to="ours",implementation=implementation,
                rebinding="robot_jps.MPCProblem",
                same_nlp="variables, constraint rows/bounds, cost, exact derivatives, sparsity",
                solver=solver,**mpc_rust.provenance())


NATIVE_SOLVER = ("ripopt (Rust port of IPOPT 3.14.19: filter line search, monotone mu, "
                 "inertia correction, restoration) + rmumps (Rust port of MUMPS 5.8.2: MC64 "
                 "scaling, constrained AMF, multifrontal LDL^T with 1x1/2x2 threshold pivoting); "
                 "upstream IPOPT_OPTIONS; no C/Fortran solver code")


def is_shadow(backend):
    """True for the backends where python drives and a Rust MPC re-solves untimed."""
    return backend.startswith("compare")


def shadow_class(rust_class=None):
    from mpc_problem import MPCProblem
    from .mpc_rust import RustMPCProblem
    RustClass = rust_class or RustMPCProblem

    class ShadowMPCProblem(MPCProblem):
        """Upstream MPCProblem that remembers each solve for an untimed Rust re-solve."""
        backend = "compare-native" if RustClass.backend == "rust-native" else "compare"

        def __init__(self, n_others, n_faces, cfg):
            super().__init__(n_others,n_faces,cfg)
            self.rust = RustClass(n_others,n_faces,cfg)
            self.pending = None

        def _solve(self, *args, **kwargs):
            warm = self._bk_init
            ok,X,U = super()._solve(*args,**kwargs)
            self.pending = (args,kwargs,warm,ok,X,U,self.last_backup)
            return ok,X,U

    return ShadowMPCProblem


def clear_pending(robot):
    mpc = getattr(robot,"mpc",None)
    if mpc is not None and hasattr(mpc,"pending"):
        mpc.pending = None


def solve_time(robot, mpc_before, count_before):
    """Wall time of the MPC solve(s) inside the planner call just made (upstream solve_times)."""
    mpc = getattr(robot,"mpc",None)
    if mpc is None:
        return None
    start = count_before if mpc is mpc_before else 0
    times = mpc.solve_times[start:]
    return float(sum(times)) if times else None


def _python_stats(mpc):
    try:
        st = mpc.opti.stats()
    except Exception:
        return {}
    return dict(return_status=st.get("return_status"),iter_count=st.get("iter_count"),
                t_wall_eval=float(sum(v for k,v in st.items() if k.startswith("t_wall_nlp"))))


def shadow_solve(robot):
    """Re-solve the robot's last upstream MPC problem in Rust; returns a comparison record."""
    mpc = getattr(robot,"mpc",None)
    pending = getattr(mpc,"pending",None)
    if pending is None:
        return None
    mpc.pending = None
    args,kwargs,warm,ok,X,U,backup = pending
    python = dict(ok=bool(ok),solve_s=float(mpc.solve_times[-1]),**_python_stats(mpc))
    rust = mpc.rust
    rust._bk_init = warm
    rok,RX,RU = rust.solve(*args,**kwargs)
    stats = rust.last_stats or {}
    record = dict(python=python,
                  rust=dict(engine=rust.backend,ok=bool(rok),solve_s=float(rust.solve_times[-1]),
                            return_status=stats.get("return_status"),iter_count=stats.get("iter_count"),
                            t_wall_eval=stats.get("t_wall_eval"),t_wall_ipopt=stats.get("t_wall_ipopt")))
    if ok and rok:
        record.update(max_abs_du0=float(np.abs(U[0]-RU[0]).max()),max_abs_du=float(np.abs(U-RU).max()),
                      max_abs_dx=float(np.abs(X-RX).max()))
        if backup is not None and rust.last_backup is not None:
            record["max_abs_dxb"] = float(np.abs(backup[0]-rust.last_backup[0]).max())
    return record


def summarize(records):
    """Aggregate mpc_compare.jsonl records: agreement of the two solvers and their solve times."""
    records = list(records)
    if not records:
        raise ValueError("no comparison records")
    py = np.array([r["python"]["solve_s"] for r in records])
    rs = np.array([r["rust"]["solve_s"] for r in records])

    def dist(values, scale=1e3):
        values = np.asarray(values,float)*scale
        return dict(mean=float(values.mean()),median=float(np.median(values)),
                    p95=float(np.percentile(values,95)),max=float(values.max()))

    both = [r for r in records if r["python"]["ok"] and r["rust"]["ok"]]
    out = dict(solves=len(records),
               python_ok=sum(r["python"]["ok"] for r in records),
               rust_ok=sum(r["rust"]["ok"] for r in records),
               success_agrees=sum(r["python"]["ok"] == r["rust"]["ok"] for r in records),
               status_agrees=sum(r["python"].get("return_status") == r["rust"].get("return_status")
                                 for r in records),
               iterations_agree=sum(r["python"].get("iter_count") == r["rust"].get("iter_count")
                                    for r in records),
               python_solve_ms=dist(py),rust_solve_ms=dist(rs),
               speedup_of_mean=float(py.mean()/rs.mean()),
               speedup_median_per_solve=float(np.median(py/rs)),
               rust_faster_share=float(np.mean(rs < py)))
    evals = [(r["python"].get("t_wall_eval"),r["rust"].get("t_wall_eval")) for r in records]
    evals = [(a,b) for a,b in evals if a is not None and b is not None]
    if evals:
        a,b = np.array(evals).T
        out.update(python_eval_ms=dist(a),rust_eval_ms=dist(b))
    ipopt = [r["rust"].get("t_wall_ipopt") for r in records if r["rust"].get("t_wall_ipopt") is not None]
    if ipopt:
        out["rust_inside_ipopt_ms"] = dist(ipopt)
    for key in ("max_abs_du0","max_abs_du","max_abs_dx","max_abs_dxb"):
        values = [r[key] for r in both if key in r]
        if values:
            out[key] = dict(max=float(np.max(values)),median=float(np.median(values)),
                            p99=float(np.percentile(values,99)))
    return out


def summary_line(s):
    return (f"{s['solves']} solves: success agrees {s['success_agrees']}, status {s['status_agrees']}, "
            f"iterations {s['iterations_agree']}; max|dU0| {s.get('max_abs_du0',{}).get('max',float('nan')):.2e}; "
            f"solve mean python {s['python_solve_ms']['mean']:.2f} ms vs rust {s['rust_solve_ms']['mean']:.2f} ms "
            f"({s['speedup_of_mean']:.2f}x)")
