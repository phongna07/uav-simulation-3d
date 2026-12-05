"""Rust MPC backend: plumbing, and equivalence with upstream's CasADi MPCProblem."""
import os
import subprocess
import sys
from types import SimpleNamespace
import pytest
from uav3d import mpc_backend, mpc_rust
from uav3d.cli import parser, worker_command

needs_library = pytest.mark.skipif(not mpc_rust.library_path().exists(),
                                   reason=f"Rust MPC not built ({mpc_rust.BUILD_HINT})")


def test_backend_flag_defaults_and_forwarding():
    args = parser().parse_args(["run"])
    assert args.mpc_backend == "python"
    args = parser().parse_args(["benchmark","--mpc-backend","rust","--out","x"])
    ours = worker_command(args,"ours","x/ours")
    apf = worker_command(args,"apf","x/apf")
    assert ours[ours.index("--mpc-backend")+1] == "rust"
    assert apf[apf.index("--mpc-backend")+1] == "python"      # only 'ours' has this MPC
    with pytest.raises(SystemExit):
        parser().parse_args(["run","--mpc-backend","cpp"])


def test_backend_rejected_for_other_controllers():
    assert mpc_backend.install("python","apf")["name"] == "python"
    for backend in mpc_backend.BACKENDS[1:]:
        with pytest.raises(ValueError,match="'ours' controller only"):
            mpc_backend.install(backend,"pure_mpc")


def test_stale_library_is_detected(tmp_path):
    lib = tmp_path/"libuav3d_mpc.so"
    lib.write_bytes(b"")
    os.utime(lib,(0,0))
    assert "rust/uav3d-mpc/src/problem.rs" in mpc_rust.stale_sources(lib)


@needs_library
def test_rust_mpc_matches_upstream_casadi_on_real_inputs():
    """Inputs captured from upstream's own planner (two warm-up rounds of scen1): the NLP
    must be the same (sparsity, order, bounds, values) and the solves must agree, both with
    the IPOPT library and with the Rust ports of IPOPT and MUMPS (ripopt + rmumps)."""
    source = r'''
import copy, numpy as np
from uav3d import upstream
from uav3d.mpc_rust import RustMPCProblem, RustNativeMPCProblem
cfg, world, starts = upstream.load()
import mpc_problem
from target_manual import create_target
captured = []
real = mpc_problem.MPCProblem._solve
def record(self, *args, **kwargs):
    captured.append((self.n_others, self.n_faces, copy.deepcopy(self._bk_init),
                     copy.deepcopy(args), copy.deepcopy(kwargs)))
    return real(self, *args, **kwargs)
mpc_problem.MPCProblem._solve = record
target = np.array(create_target(verbose=False).trajectory)[0]
robots = upstream.make_robots(cfg, starts)
for tick in range(3):
    for robot in robots:
        robot.time_stamp = tick * cfg.TIMESTEP
        robot.goal = target.copy()
        robot.computeControlSignal(robots)
    for robot in robots:
        upstream.age_robot(robot); robot.planned = True
mpc_problem.MPCProblem._solve = real
assert len(captured) == 3 * len(robots), len(captured)
from robot_jps import _MPC_CFG
conf = _MPC_CFG()
n_others, n_faces = captured[0][:2]
py = mpc_problem.MPCProblem(n_others, n_faces, conf)
rs = RustMPCProblem(n_others, n_faces, conf)
nat = RustNativeMPCProblem(n_others, n_faces, conf)
o = py.opti
rng = np.random.default_rng(1)
worst = 0.0
for k, (no, nf, bk, args, kwargs) in enumerate(captured):
    py._bk_init = rs._bk_init = nat._bk_init = bk
    ok, X, U = py._solve(*args, **kwargs)
    rok, RX, RU = rs._solve(*args, **kwargs)
    nok, NX, NU = nat._solve(*args, **kwargs)
    assert nok and nat.last_stats["return_status"] == rs.last_stats["return_status"], (k, nat.last_stats)
    assert abs(nat.last_stats["iter_count"] - rs.last_stats["iter_count"]) <= 2
    worst = max(worst, np.abs(NU - RU).max(), np.abs(NX - RX).max(),
                np.abs(nat.last_backup[0] - rs.last_backup[0]).max())
    status = o.stats()["return_status"]
    assert ok and rok and status == rs.last_stats["return_status"], (k, status, rs.last_stats)
    assert abs(o.stats()["iter_count"] - rs.last_stats["iter_count"]) <= 2
    worst = max(worst, np.abs(U - RU).max(), np.abs(X - RX).max(),
                np.abs(py.last_backup[0] - rs.last_backup[0]).max())
    if k == 0:   # NLP-level check against the functions CasADi's own nlpsol uses
        S = o.debug.casadi_solver
        jac, hess = S.get_function("nlp_jac_g"), S.get_function("nlp_hess_l")
        grad, fF, gF = S.get_function("nlp_grad_f"), S.get_function("nlp_f"), S.get_function("nlp_g")
        (jr, jc), (hr, hc) = rs.nlp_structure()
        cj, ch = jac.sparsity_out(1).get_triplet(), hess.sparsity_out(0).get_triplet()
        assert np.array_equal(cj[0], jr) and np.array_equal(cj[1], jc)
        assert np.array_equal(ch[0], hr) and np.array_equal(ch[1], hc)
    p = np.array(o.value(o.p)).ravel()
    x_start = np.array(o.value(o.x, o.initial())).ravel()
    rs._bk_init = bk
    xs, lbg, ubg = rs.nlp_set(*args, **kwargs)
    import casadi as ca
    lb, ub = (np.array(v).ravel() for v in ca.Function("b", [o.p], [o.lbg, o.ubg])(p))
    assert np.array_equal(xs, x_start) and np.array_equal(lbg, lb) and np.array_equal(ubg, ub)
    x = x_start + rng.normal(0, 1.0, o.nx); lam = rng.normal(0, 10, o.ng)
    f, g, gr, jv, hv = rs.nlp_eval(x, 1.3, lam)
    close = lambda a, b: np.allclose(a, np.asarray(b, float).ravel(), rtol=1e-12, atol=1e-9)
    assert close(f, fF(x, p)) and close(g, gF(x, p)) and close(gr, grad(x, p)[1])
    assert close(jv, jac(x, p)[1].nonzeros()) and close(hv, hess(x, p, 1.3, lam).nonzeros())
assert worst < 1e-6, worst
print("ok", len(captured), worst)
'''
    env = {**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
    done = subprocess.run([sys.executable,"-c",source],capture_output=True,text=True,env=env)
    assert done.returncode == 0, done.stdout[-2000:]+done.stderr[-4000:]
    assert done.stdout.strip().splitlines()[-1].startswith("ok 15")


def test_mpc_solve_time_is_read_from_upstream_solve_times():
    mpc = SimpleNamespace(solve_times=[.1,.2])
    robot = SimpleNamespace(mpc=mpc)
    mpc.solve_times.append(.05)
    assert mpc_backend.solve_time(robot,mpc,2) == pytest.approx(.05)
    robot.mpc = SimpleNamespace(solve_times=[.3])             # rebuilt during the call
    assert mpc_backend.solve_time(robot,mpc,2) == pytest.approx(.3)
    robot.mpc = None
    assert mpc_backend.solve_time(robot,mpc,2) is None


def test_compare_summary(tmp_path):
    rec = lambda pt,rt,ok=True,du=1e-12: dict(
        python=dict(ok=ok,solve_s=pt,return_status="Solve_Succeeded",iter_count=10,t_wall_eval=.004),
        rust=dict(ok=True,solve_s=rt,return_status="Solve_Succeeded",iter_count=10,t_wall_eval=.001,
                  t_wall_ipopt=rt-.0005),
        **({"max_abs_du0":du,"max_abs_du":du,"max_abs_dx":du} if ok else {}))
    s = mpc_backend.summarize([rec(.08,.07),rec(.06,.05,du=3e-10),rec(.1,.11,ok=False)])
    assert s["solves"] == 3 and s["success_agrees"] == 2 and s["python_ok"] == 2 and s["rust_ok"] == 3
    assert s["python_solve_ms"]["mean"] == pytest.approx(80)
    assert s["speedup_of_mean"] == pytest.approx(.08/.07666666666)
    assert s["max_abs_du0"]["max"] == pytest.approx(3e-10)
    run = tmp_path/"run"
    run.mkdir()
    import json
    (run/mpc_backend.COMPARE_FILE).write_text("".join(json.dumps(rec(.08,.07))+"\n" for _ in range(2)))
    from uav3d.cli import main
    assert main(["mpc-compare",str(run)]) == 0
    assert json.loads((run/"mpc_compare_summary.json").read_text())["solves"] == 2


def test_native_backend_selects_ripopt_engine():
    assert mpc_rust.RustNativeMPCProblem.ENGINE == 1 and mpc_rust.RustMPCProblem.ENGINE == 0
    assert mpc_rust.RustNativeMPCProblem.backend == "rust-native"
    names = {str(f.relative_to(mpc_rust.ROOT)) for f in mpc_rust._sources()}
    assert "rust/rmumps/src/fac.rs" in names and "rust/ripopt/src/alg.rs" in names
    assert [b for b in mpc_backend.BACKENDS if mpc_backend.is_shadow(b)] == ["compare","compare-native"]
