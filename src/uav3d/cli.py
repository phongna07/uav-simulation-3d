"""Commands always start experiments in fresh, single-thread-limited processes."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from . import CONTROLLERS, progress
from .mpc_backend import BACKENDS as MPC_BACKENDS
from .scheduler import SPEED_GUARD_BAND


def add_progress_flag(q):
    q.add_argument("--progress-interval",default=progress.default_interval(),
                   help="seconds of wall time between progress lines on stderr (default: "
                        f"{progress.DEFAULT_INTERVAL_S:g}); 0 keeps only stage and event lines "
                        f"[env {progress.ENV_INTERVAL}]")


def speed_guard_band(text):
    """--speed-guard-band: a finite, non-negative band in m/s, or 'off' (None)."""
    if text.strip().lower() == "off":
        return None
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a band in m/s or 'off'") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative, or 'off'")
    return value


def parser():
    p = argparse.ArgumentParser(description="RotorPy adapter; default preset: upstream scen1")
    sub = p.add_subparsers(dest="command",required=True)
    for name in ("run","benchmark","_worker"):
        q = sub.add_parser(name,help="isolated experiment" if name=="run" else "all five methods" if name=="benchmark" else argparse.SUPPRESS)
        q.add_argument("--scenario",default="scen1")
        q.add_argument("--controller",choices=CONTROLLERS,default="ours")
        q.add_argument("--seed",type=int,default=0)
        q.add_argument("--duration",type=float,help="mission seconds; default: full target trajectory")
        q.add_argument("--physics-dt",type=float,default=.005)
        q.add_argument("--physics-workers",default=os.environ.get("UAV3D_PHYSICS_WORKERS","auto"),
                       help="processes that step the aircraft each physics step: 'auto' "
                            "(default; one per drone, capped by available CPUs) or N; 1 = serial "
                            "in-process stepping. Results are bit-identical for every value "
                            "[env UAV3D_PHYSICS_WORKERS]")
        q.add_argument("--speed-guard-band",type=speed_guard_band,default=SPEED_GUARD_BAND,
                       metavar="EPS|off",
                       help="every controller: stop speeding up at VMAX-EPS and brake above "
                            f"VMAX, while the planner keeps VMAX (default: {SPEED_GUARD_BAND:g} "
                            "m/s); 'off' disables the guard (ablation)")
        q.add_argument("--mpc-backend",choices=MPC_BACKENDS,default="python",
                       help="MPC solver layer of the 'ours' controller: 'python' (default; upstream "
                            "CasADi MPCProblem), 'rust' (same NLP and IPOPT build, Rust problem "
                            "layer; build rust/uav3d-mpc first), 'rust-native' (same Rust NLP "
                            "solved by ripopt+rmumps, the Rust ports of IPOPT and MUMPS), "
                            "'compare' / 'compare-native' (python drives, the rust / rust-native "
                            "MPC re-solves every problem untimed into mpc_compare.jsonl). "
                            "Benchmark applies it to 'ours' only")
        q.add_argument("--out",help="new output directory (must not already exist)")
        add_progress_flag(q)
        if name=="benchmark":
            q.add_argument("--controllers",nargs="+",choices=CONTROLLERS,default=list(CONTROLLERS))
    q = sub.add_parser("metrics",help="recompute timestamp-based metrics from recorded data")
    q.add_argument("directory")
    add_progress_flag(q)
    q = sub.add_parser("mpc-compare",help="summarize a --mpc-backend compare|compare-native run (python vs rust MPC)")
    q.add_argument("directory")
    q = sub.add_parser("collect",help="add recorded runs to the per-preset tables in metrics/")
    q.add_argument("runs",nargs="*",help="run directories, or names under runs/ (a benchmark "
                   "directory adds each method); default: choose interactively")
    q.add_argument("--latest",action="store_true",help="collect the most recently finished run")
    q.add_argument("--out-dir",default="metrics",help="table directory (default: metrics)")
    q.add_argument("--force",action="store_true",
                   help="replace an algorithm's row even if the stored run finished later")
    q = sub.add_parser("replay",help="offline 3D PNG/MP4 rendering; never runs planners")
    q.add_argument("directory")
    q.add_argument("--out",help=".png or .mp4 output path; default: run/replay.png")
    q.add_argument("--time",type=float,default=None,help="mission time for PNG; default: final recorded time")
    q.add_argument("--fps",type=int,default=24)
    q.add_argument("--speed",type=float,default=1.,help="mission seconds per video second")
    q.add_argument("--camera",choices=("follow","overview"),default="follow",
                   help="follow the target (default) or show the full map")
    q.add_argument("--zoom",type=float,default=6.,
                   help="follow camera magnification relative to the full map (default: 6)")
    q.add_argument("--trail-fade",type=float,default=60.,metavar="SECONDS",
                   help="trail opacity time constant in mission seconds; older trail "
                        "fades toward --trail-min-alpha (default: 60; 0 = no fading)")
    q.add_argument("--trail-min-alpha",type=float,default=.2,
                   help="opacity factor of the oldest trail, in [0, 1] (default: 0.2)")
    env = os.environ.get
    q.add_argument("--jobs",default=env("UAV3D_REPLAY_JOBS","auto"),
                   help="MP4 render worker processes: 'auto' (default; sized from available "
                        "CPUs, memory and frame count) or N; 1 = serial export "
                        "[env UAV3D_REPLAY_JOBS]")
    q.add_argument("--max-memory",default=env("UAV3D_REPLAY_MAX_MEMORY_GB","auto"),
                   help="memory budget in GiB used to cap '--jobs auto' (default: 80%% of "
                        "available memory) [env UAV3D_REPLAY_MAX_MEMORY_GB]")
    q.add_argument("--queue-frames",type=int,default=int(env("UAV3D_REPLAY_QUEUE_FRAMES","4")),
                   help="encoded-size frames each worker may buffer in memory ahead of the "
                        "encoder (default: 4) [env UAV3D_REPLAY_QUEUE_FRAMES]")
    q.add_argument("--encoder-threads",default=env("UAV3D_REPLAY_ENCODER_THREADS","auto"),
                   help="x264 threads: 'auto' (default, ffmpeg's choice) or N "
                        "[env UAV3D_REPLAY_ENCODER_THREADS]")
    add_progress_flag(q)
    return p


def worker_command(args, controller, output):
    command = [sys.executable,"-m","uav3d.cli","_worker","--scenario",args.scenario,
               "--controller",controller,"--seed",str(args.seed),"--physics-dt",str(args.physics_dt),
               "--physics-workers",str(args.physics_workers),
               "--progress-interval",repr(args.progress_interval),"--out",str(output)]
    if args.duration is not None:
        command += ["--duration",str(args.duration)]
    band = getattr(args,"speed_guard_band",SPEED_GUARD_BAND)
    command += ["--speed-guard-band","off" if band is None else repr(band)]
    # The MPC backend only exists for 'ours'; other controllers always run upstream as is.
    backend = getattr(args,"mpc_backend","python") if controller=="ours" else "python"
    command += ["--mpc-backend",backend]
    return command


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if hasattr(args,"progress_interval"):
        try:
            args.progress_interval = progress.parse_interval(args.progress_interval)
        except ValueError as error:
            p.error(str(error))
    if args.command in ("run","benchmark","_worker"):
        import math
        if not math.isfinite(args.physics_dt) or args.physics_dt<=0:
            p.error("--physics-dt must be finite and positive")
        if args.duration is not None and (not math.isfinite(args.duration) or args.duration<=0):
            p.error("--duration must be finite and positive")
        if args.physics_workers!="auto" and not (args.physics_workers.isdigit() and int(args.physics_workers)>=1):
            p.error("--physics-workers must be 'auto' or a positive integer")
        if args.command!="benchmark" and args.mpc_backend!="python" and args.controller!="ours":
            p.error(f"--mpc-backend {args.mpc_backend} applies to --controller ours only")
    if args.command=="_worker":
        from threadpoolctl import threadpool_limits
        from .experiment import run
        with threadpool_limits(limits=1):
            return run(args)
    if args.command in ("run","benchmark"):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path(args.out or f"runs/{args.scenario}_{stamp}")
        env = os.environ.copy()
        env.update({k:"1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
                                    "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS")})
        env.update(PYTHONHASHSEED=str(args.seed),MPLBACKEND="Agg",PYTHONUNBUFFERED="1")
        if args.command=="run":
            return subprocess.call(worker_command(args,args.controller,out),env=env)
        out.mkdir(parents=True,exist_ok=False)
        summary = []
        total = len(args.controllers)
        progress.log("benchmark",f"{total} controller(s) in sequence: "
                     f"{', '.join(args.controllers)}; output {out}")
        import time
        started = time.monotonic()
        for k,controller in enumerate(args.controllers,start=1):
            child = out/controller
            progress.log("benchmark",f"[{k}/{total}] {controller} -> {child}")
            began = time.monotonic()
            code = subprocess.call(worker_command(args,controller,child),env=env)
            record = dict(controller=controller,exit_code=code,directory=str(child))
            if (child/"metrics.json").exists():
                record.update(json.loads((child/"metrics.json").read_text()))
            summary.append(record)
            (out/"benchmark.json").write_text(json.dumps(summary,indent=2)+"\n")
            took = time.monotonic()-began
            elapsed = time.monotonic()-started
            remaining = progress.eta(k,total,elapsed) if k < total else 0.
            progress.log("benchmark",f"[{k}/{total}] {controller}: "
                         f"{record.get('termination','no result')} (exit {code}) in "
                         f"{progress.duration(took)}; benchmark ETA {progress.duration(remaining)}")
            if code==130:
                progress.log("benchmark","interrupted; remaining controllers not run")
                return code
        import csv
        keys = sorted({key for row in summary for key in row})
        with (out/"benchmark.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=keys)
            writer.writeheader()
            writer.writerows(summary)
        progress.log("benchmark",f"finished in {progress.duration(time.monotonic()-started)}:")
        for row in summary:
            visibility = row.get("mission_visibility")
            progress.log("benchmark",f"  {row['controller']:<12} {row.get('termination','no result'):<11} "
                         f"visibility {'n/a' if visibility is None else f'{visibility:.1f}%'}")
        progress.log("benchmark",f"wrote {out/'benchmark.json'} and {out/'benchmark.csv'}")
        return int(any(row["exit_code"] for row in summary))
    if args.command=="metrics":
        from .metrics import report
        from .metrics import summary as digest
        m = report(args.directory,interval=args.progress_interval)
        progress.log("metrics",digest(m))
        print(json.dumps(m,indent=2))
        return 0
    if args.command=="mpc-compare":
        from .mpc_backend import COMPARE_FILE, summarize, summary_line
        path = Path(args.directory)/COMPARE_FILE
        if not path.exists():
            p.error(f"{path} not found (record it with: uav3d run --mpc-backend compare or compare-native)")
        s = summarize(json.loads(line) for line in path.read_text().splitlines() if line.strip())
        (Path(args.directory)/"mpc_compare_summary.json").write_text(json.dumps(s,indent=2)+"\n")
        progress.log("mpc-compare",summary_line(s))
        print(json.dumps(s,indent=2))
        return 0
    if args.command=="collect":
        from .collect import main as collect
        return collect(args)
    if args.command=="replay":
        import math
        if args.fps<=0 or args.speed<=0:
            p.error("--fps and --speed must be positive")
        if args.trail_fade<0 or not 0<=args.trail_min_alpha<=1:
            p.error("--trail-fade must be >= 0 and --trail-min-alpha in [0, 1]")
        if not math.isfinite(args.zoom) or args.zoom<=0:
            p.error("--zoom must be finite and positive")
        from .video import plan_export
        try:
            plan_export(1, args.jobs, args.max_memory, args.queue_frames, args.encoder_threads,
                        cpus=1, memory=None)
        except ValueError as error:
            p.error(str(error))
        from .replay import render
        render(args)
        return 0


if __name__=="__main__":
    raise SystemExit(main())
