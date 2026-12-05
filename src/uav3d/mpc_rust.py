"""Rust MPC backend: a drop-in for upstream ``mpc_problem.MPCProblem`` (the ``ours`` NMPC).

The Rust crate ``rust/uav3d-mpc`` builds and evaluates the same NLP that CasADi's ``Opti``
hands to IPOPT for ``MPCProblem`` (variables, constraint rows and parameter-dependent
bounds, cost, exact gradient / Jacobian / Lagrangian Hessian, CasADi's sparsity order), and
solves it with the IPOPT library bundled in the CasADi wheel, using upstream's
``IPOPT_OPTIONS`` and CasADi's success rule. This module only marshals the arguments of
``MPCProblem._solve`` and mirrors the attributes upstream and the adapter read
(``n_faces``, ``last_backup``, ``_bk_init``, ``solve_times``, ``n_fail``, ``n_fallback``).

Build the library with ``cargo build --release --manifest-path rust/uav3d-mpc/Cargo.toml``.
"""
import ctypes
import hashlib
import os
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT/"rust"/"uav3d-mpc"
LIB_ENV = "UAV3D_MPC_RS_LIB"
ABI_VERSION = 1
BUILD_HINT = f"cargo build --release --manifest-path {CRATE.relative_to(ROOT)}/Cargo.toml"

# IPOPT ApplicationReturnStatus names (IpReturnCodes_inc.h), as CasADi reports them.
RETURN_STATUS = {0:"Solve_Succeeded",1:"Solved_To_Acceptable_Level",2:"Infeasible_Problem_Detected",
                 3:"Search_Direction_Becomes_Too_Small",4:"Diverging_Iterates",5:"User_Requested_Stop",
                 6:"Feasible_Point_Found",-1:"Maximum_Iterations_Exceeded",-2:"Restoration_Failed",
                 -3:"Error_In_Step_Computation",-4:"Maximum_CpuTime_Exceeded",
                 -5:"Maximum_WallTime_Exceeded",-10:"Not_Enough_Degrees_Of_Freedom",
                 -11:"Invalid_Problem_Definition",-12:"Invalid_Option",-13:"Invalid_Number_Detected",
                 -100:"Unrecoverable_Exception",-101:"NonIpopt_Exception_Thrown",
                 -102:"Insufficient_Memory",-199:"Internal_Error"}

_D = ctypes.c_double
_PD = ctypes.POINTER(ctypes.c_double)
_I = ctypes.c_int


class MpcConfig(ctypes.Structure):
    _fields_ = [("horizon",_I),("backup_horizon",_I),("n_others",_I),("n_faces",_I),
                ("terminal_stop",_I),("_reserved",_I),
                ("dt",_D),("robot_radius",_D),("corridor_margin",_D),("vmax",_D),("umax",_D),
                ("w_u",_D),("w_gui",_D),("w_corridor",_D),("standoff_distance",_D),
                ("corridor_barrier_eps",_D),("collision_avoid_distance",_D),
                ("w_collision_avoid",_D),("uav_safe_distance",_D),("w_uav_slack",_D),
                ("world_bounds",_D*4),("w_bounds_slack",_D),("corridor_recover_accel_ratio",_D),
                ("corridor_recover_hold",_D),("w_backup",_D),("w_leader_slack",_D),
                ("cbf_box_ratio",_D),("viewing_radius",_D),("dt_cbf_gamma",_D),
                ("cost_length_scale",_D),("cost_accel_scale",_D),("ad",_D*36),("bd",_D*12)]


class SolveInput(ctypes.Structure):
    _fields_ = [("x0",_PD),("a_hard",_PD),("b_hard",_PD),("n_hard",_I),
                ("a_cost",_PD),("b_cost",_PD),("n_cost",_I),("use_corr_cost",_I),
                ("others",_PD),("nb_flags",_PD),("n_flags",_I),("tgt_rows",_I),("tgt",_PD),
                ("slot",_PD),("slot_rows",_I),("has_backup_init",_I),
                ("w_search",_D),("w_slot",_D),("leader",_D),("s_ref",_D),("w_tra",_D),
                ("ref_",_PD),("trk_goal",_PD),("x_init",_PD),("u_init",_PD),
                ("xb_init",_PD),("ub_init",_PD)]


class SolveOutput(ctypes.Structure):
    _fields_ = [("x",_PD),("u",_PD),("xb",_PD),("ub",_PD),("status",_I),("success",_I),
                ("iter_count",_I),("_reserved",_I),("obj",_D),("ipopt_s",_D),("eval_s",_D)]


def library_path():
    """The built cdylib: $UAV3D_MPC_RS_LIB, else the crate's release build."""
    env = os.environ.get(LIB_ENV)
    return Path(env) if env else CRATE/"target"/"release"/"libuav3d_mpc.so"


def _sources():
    files = [CRATE/"Cargo.toml",CRATE/"build.rs"]
    # the library statically links the Rust ports of IPOPT and MUMPS
    return files+sorted(f for d in (CRATE,ROOT/"rust"/"ripopt",ROOT/"rust"/"rmumps")
                        for f in (d/"src").glob("*.rs"))


def stale_sources(path=None):
    """Rust sources newer than the library (a stale build would not be the code under test)."""
    path = Path(path or library_path())
    built = path.stat().st_mtime
    return [str(f.relative_to(ROOT)) for f in _sources() if f.exists() and f.stat().st_mtime > built]


_LIB = None


def load_library():
    global _LIB
    if _LIB is not None:
        return _LIB
    path = library_path()
    if not path.exists():
        raise FileNotFoundError(f"Rust MPC library not found at {path}; build it with: {BUILD_HINT}")
    if os.environ.get(LIB_ENV) is None and (stale := stale_sources(path)):
        raise RuntimeError(f"Rust MPC library {path} is older than {', '.join(stale)}; "
                           f"rebuild it with: {BUILD_HINT}")
    lib = ctypes.CDLL(str(path))
    lib.uav3d_mpc_abi_version.restype = _I
    lib.uav3d_mpc_config_size.restype = _I
    if lib.uav3d_mpc_abi_version() != ABI_VERSION:
        raise RuntimeError(f"{path}: ABI {lib.uav3d_mpc_abi_version()} != {ABI_VERSION}; {BUILD_HINT}")
    if lib.uav3d_mpc_config_size() != ctypes.sizeof(MpcConfig):
        raise RuntimeError(f"{path}: config layout mismatch; {BUILD_HINT}")
    lib.uav3d_mpc_new.restype = ctypes.c_void_p
    lib.uav3d_mpc_new.argtypes = [ctypes.POINTER(MpcConfig)]
    lib.uav3d_mpc_free.argtypes = [ctypes.c_void_p]
    lib.uav3d_mpc_last_error.restype = ctypes.c_char_p
    lib.uav3d_mpc_last_error.argtypes = [ctypes.c_void_p]
    lib.uav3d_mpc_dims.argtypes = [ctypes.c_void_p,ctypes.POINTER(ctypes.c_int64)]
    lib.uav3d_mpc_add_option.argtypes = [ctypes.c_void_p,ctypes.c_char_p,_I,_D,ctypes.c_char_p]
    lib.uav3d_mpc_add_option.restype = _I
    for name in ("uav3d_mpc_set_params",):
        getattr(lib,name).argtypes = [ctypes.c_void_p,ctypes.POINTER(SolveInput)]
        getattr(lib,name).restype = _I
    lib.uav3d_mpc_initial_point.argtypes = [ctypes.c_void_p,ctypes.POINTER(SolveInput),_PD]
    lib.uav3d_mpc_initial_point.restype = _I
    lib.uav3d_mpc_solve.argtypes = [ctypes.c_void_p,ctypes.POINTER(SolveInput),ctypes.POINTER(SolveOutput)]
    lib.uav3d_mpc_solve.restype = _I
    lib.uav3d_mpc_bounds.argtypes = [ctypes.c_void_p,_PD,_PD]
    _PI = ctypes.POINTER(ctypes.c_int32)
    lib.uav3d_mpc_structure.argtypes = [ctypes.c_void_p,_PI,_PI,_PI,_PI]
    lib.uav3d_mpc_eval.argtypes = [ctypes.c_void_p,_PD,_D,_PD,_PD,_PD,_PD,_PD,_PD]
    lib.uav3d_mpc_set_engine.argtypes = [ctypes.c_void_p,_I]
    lib.uav3d_mpc_set_engine.restype = _I
    _LIB = lib
    return lib


def provenance():
    path = library_path()
    data = path.read_bytes()
    return dict(library=str(path),library_sha256=hashlib.sha256(data).hexdigest(),
                crate=str(CRATE.relative_to(ROOT)))


def _ptr(a):
    return None if a is None else a.ctypes.data_as(_PD)


def _arr(value, shape=None):
    a = np.ascontiguousarray(value,dtype=float)
    return a if shape is None else a.reshape(shape)


def build_config(cfg, n_others, n_faces):
    """MpcConfig from upstream's _MPC_CFG() dict; dynamics from upstream dynamics.model."""
    import dynamics
    Ad,Bd = dynamics.model(cfg["TIMESTEP"],cfg["D_FRAC"],cfg["ACCEL_TAU"],2)
    c = MpcConfig()
    c.horizon = int(cfg["HORIZON_LENGTH"])
    c.backup_horizon = int(cfg["BACKUP_HORIZON"]) if cfg["CONTINGENCY"] else 0
    c.n_others,c.n_faces = int(n_others),int(n_faces)
    c.terminal_stop = int(bool(cfg["TERMINAL_STOP"]))
    for field,key in (("dt","TIMESTEP"),("robot_radius","ROBOT_RADIUS"),
                      ("corridor_margin","CORRIDOR_MARGIN"),("vmax","VMAX"),("umax","UMAX"),
                      ("w_u","W_u"),("w_gui","W_gui"),("w_corridor","W_corridor"),
                      ("standoff_distance","STANDOFF_DISTANCE"),
                      ("corridor_barrier_eps","CORRIDOR_BARRIER_EPS"),
                      ("collision_avoid_distance","COLLISION_AVOID_DISTANCE"),
                      ("w_collision_avoid","W_collision_avoid"),
                      ("uav_safe_distance","UAV_SAFE_DISTANCE"),("w_uav_slack","W_uav_slack"),
                      ("w_bounds_slack","W_bounds_slack"),
                      ("corridor_recover_accel_ratio","CORRIDOR_RECOVER_ACCEL_RATIO"),
                      ("corridor_recover_hold","CORRIDOR_RECOVER_HOLD"),("w_backup","W_backup"),
                      ("w_leader_slack","W_leader_slack"),("cbf_box_ratio","CBF_BOX_RATIO"),
                      ("viewing_radius","VIEWING_RADIUS"),("dt_cbf_gamma","DT_CBF_GAMMA"),
                      ("cost_length_scale","COST_LENGTH_SCALE"),
                      ("cost_accel_scale","COST_ACCEL_SCALE")):
        setattr(c,field,float(cfg[key]))
    c.world_bounds[:] = [float(v) for v in cfg["WORLD_BOUNDS"]]
    c.ad[:] = np.asarray(Ad,float).reshape(-1).tolist()
    c.bd[:] = np.asarray(Bd,float).reshape(-1).tolist()
    return c


class RustMPCProblem:
    """Same constructor, ``solve``/``_solve`` signature and state as upstream MPCProblem."""

    backend = "rust"
    # NLP engine inside the library: 0 = IPOPT C++ library (CasADi wheel), 1 = ripopt + rmumps
    ENGINE = 0

    def __init__(self, n_others, n_faces, cfg):
        solver = cfg.get("MPC_SOLVER","ipopt")
        if solver != "ipopt":
            raise NotImplementedError(f"Rust MPC implements the IPOPT path only (MPC_SOLVER={solver!r})")
        self.lib = load_library()
        self.cfg = cfg
        self.n_others = n_others
        self.n_faces = n_faces
        self.H = int(cfg["HORIZON_LENGTH"])
        self.Hb = int(cfg["BACKUP_HORIZON"]) if cfg["CONTINGENCY"] else 0
        self.last_backup = None
        self._bk_init = None
        self.solve_times = []
        self.n_fail = 0
        self.n_fallback = 0
        self.fallback = None
        self.last_stats = None
        self._conf = build_config(cfg,n_others,n_faces)
        self._h = self.lib.uav3d_mpc_new(ctypes.byref(self._conf))
        if not self._h:
            raise RuntimeError("uav3d_mpc_new failed")
        for key,value in cfg["IPOPT_OPTIONS"].items():
            if not key.startswith("ipopt."):
                continue            # CasADi-level options (print_time, expand, ...)
            name = key[len("ipopt."):].encode()
            if isinstance(value,str):
                kind,num,text = 2,0.,value.encode()
            elif isinstance(value,(bool,int,np.integer)):
                kind,num,text = 0,float(value),None
            else:
                kind,num,text = 1,float(value),None
            if self.lib.uav3d_mpc_add_option(self._h,name,kind,num,text) != 0:
                raise ValueError(self._error())
        if self.ENGINE and self.lib.uav3d_mpc_set_engine(self._h,self.ENGINE) != 0:
            raise RuntimeError(self._error())
        dims = (ctypes.c_int64*4)()
        self.lib.uav3d_mpc_dims(self._h,dims)
        self.nx,self.ng,self.nnz_jac,self.nnz_hess = (int(v) for v in dims)

    def __del__(self):
        h,self._h = getattr(self,"_h",None),None
        if h:
            self.lib.uav3d_mpc_free(h)

    def __deepcopy__(self, memo):
        raise TypeError("RustMPCProblem holds a native handle and cannot be deep-copied")

    def _error(self):
        return self.lib.uav3d_mpc_last_error(self._h).decode()

    def solve(self, *args, **kwargs):
        """Returns (ok, X, U) in the MPC layout of mpc_problem.py."""
        t0 = time.perf_counter()
        try:
            ok,X,U = self._solve(*args,**kwargs)
            self.n_fail += not ok
            return ok,X,U
        finally:
            self.solve_times.append(time.perf_counter()-t0)

    def _input(self, x0, A_hard, b_hard, A_cost, b_cost, use_corr_cost, others, nb_flags,
               tgt, w_search, slot, w_slot, leader, ref, trk_goal, s_ref,
               X_init, U_init, w_tra=None):
        """SolveInput for the arguments of MPCProblem._solve (keeps the arrays alive)."""
        H,cfg = self.H,self.cfg
        keep = {}

        def faces(A, b):
            A = np.zeros((0,2)) if A is None else _arr(A,(-1,2))
            b = np.zeros(0) if b is None else _arr(b,(-1,))
            if len(A) != len(b):
                raise ValueError(f"corridor A has {len(A)} faces but b has {len(b)}")
            return A,b

        keep["x0"] = _arr(x0,(-1,))[:6].copy()
        keep["ah"],keep["bh"] = faces(A_hard,b_hard)
        keep["ac"],keep["bc"] = faces(A_cost,b_cost)
        keep["others"] = (np.ascontiguousarray(np.stack([_arr(o)[:,:2] for o in others[:self.n_others]]))
                          if self.n_others else np.zeros(0))
        keep["flags"] = _arr(nb_flags,(-1,)) if len(nb_flags) else np.zeros(0)
        keep["tgt"] = np.ascontiguousarray(_arr(tgt)[...,:2]).reshape(-1,2)
        keep["slot"] = np.ascontiguousarray(_arr(slot)[...,:2]).reshape(-1,2)
        keep["ref"] = _arr(ref,(-1,))[:2].copy()
        keep["goal"] = _arr(trk_goal,(-1,))[:2].copy()
        keep["xi"] = _arr(X_init,(H+1,6))
        keep["ui"] = _arr(U_init,(H,2))
        bk = self._bk_init if self.Hb else None
        if bk is not None:
            keep["xb0"],keep["ub0"] = _arr(bk[0],(self.Hb+1,6)),_arr(bk[1],(self.Hb,2))
        s = SolveInput()
        s.x0 = _ptr(keep["x0"])
        s.a_hard,s.b_hard,s.n_hard = _ptr(keep["ah"]),_ptr(keep["bh"]),len(keep["bh"])
        s.a_cost,s.b_cost,s.n_cost = _ptr(keep["ac"]),_ptr(keep["bc"]),len(keep["bc"])
        s.use_corr_cost = int(bool(use_corr_cost))
        s.others = _ptr(keep["others"])
        s.nb_flags,s.n_flags = _ptr(keep["flags"]),len(keep["flags"])
        s.tgt,s.tgt_rows = _ptr(keep["tgt"]),len(keep["tgt"])
        s.slot,s.slot_rows = _ptr(keep["slot"]),len(keep["slot"])
        s.w_search,s.w_slot,s.leader = float(w_search),float(w_slot),float(leader)
        s.s_ref = float(s_ref)
        s.w_tra = float(cfg["W_tra"] if w_tra is None else w_tra)
        s.ref_,s.trk_goal = _ptr(keep["ref"]),_ptr(keep["goal"])
        s.x_init,s.u_init = _ptr(keep["xi"]),_ptr(keep["ui"])
        s.has_backup_init = int(bk is not None)
        if bk is not None:
            s.xb_init,s.ub_init = _ptr(keep["xb0"]),_ptr(keep["ub0"])
        return s,keep

    def _solve(self, *args, **kwargs):
        H,Hb = self.H,self.Hb
        s,keep = self._input(*args,**kwargs)
        X,U = np.empty((H+1,6)),np.empty((H,2))
        Xb,Ub = np.empty((Hb+1,6)),np.empty((max(Hb,0),2))
        out = SolveOutput(x=_ptr(X),u=_ptr(U),xb=_ptr(Xb),ub=_ptr(Ub))
        if self.lib.uav3d_mpc_solve(self._h,ctypes.byref(s),ctypes.byref(out)) != 0:
            raise ValueError(f"Rust MPC rejected its input: {self._error()}")
        self.last_stats = dict(return_status=RETURN_STATUS.get(out.status,str(out.status)),
                               success=bool(out.success),iter_count=int(out.iter_count),
                               obj=float(out.obj),t_wall_ipopt=float(out.ipopt_s),
                               t_wall_eval=float(out.eval_s))
        if not out.success:
            self.last_backup = None
            self._bk_init = None
            return False,None,None
        if Hb:
            self.last_backup = (Xb,Ub)
            self._bk_init = (np.vstack([Xb[1:],Xb[-1:]]),np.vstack([Ub[1:],np.zeros((1,2))]))
        return True,X,U

    # ── introspection (tests) ──
    def nlp_structure(self):
        jr,jc = np.empty(self.nnz_jac,np.int32),np.empty(self.nnz_jac,np.int32)
        hr,hc = np.empty(self.nnz_hess,np.int32),np.empty(self.nnz_hess,np.int32)
        P = ctypes.POINTER(ctypes.c_int32)
        self.lib.uav3d_mpc_structure(self._h,jr.ctypes.data_as(P),jc.ctypes.data_as(P),
                                     hr.ctypes.data_as(P),hc.ctypes.data_as(P))
        return (jr,jc),(hr,hc)

    def nlp_set(self, *args, **kwargs):
        """Set parameters as _solve would; returns (x_start, lbg, ubg)."""
        s,keep = self._input(*args,**kwargs)
        x = np.empty(self.nx)
        if self.lib.uav3d_mpc_initial_point(self._h,ctypes.byref(s),_ptr(x)) != 0:
            raise ValueError(self._error())
        lbg,ubg = np.empty(self.ng),np.empty(self.ng)
        self.lib.uav3d_mpc_bounds(self._h,_ptr(lbg),_ptr(ubg))
        return x,lbg,ubg

    def nlp_eval(self, x, sigma, lam):
        x,lam = _arr(x,(-1,)),_arr(lam,(-1,))
        f = ctypes.c_double()
        g,grad = np.empty(self.ng),np.empty(self.nx)
        jac,hess = np.empty(self.nnz_jac),np.empty(self.nnz_hess)
        self.lib.uav3d_mpc_eval(self._h,_ptr(x),float(sigma),_ptr(lam),ctypes.byref(f),
                                _ptr(g),_ptr(grad),_ptr(jac),_ptr(hess))
        return f.value,g,grad,jac,hess


class RustNativeMPCProblem(RustMPCProblem):
    """Same NLP, solved by ``ripopt`` + ``rmumps`` (Rust ports of IPOPT 3.14.19 and MUMPS
    5.8.2) inside the library instead of the IPOPT/MUMPS C/Fortran build of the CasADi wheel."""

    backend = "rust-native"
    ENGINE = 1

