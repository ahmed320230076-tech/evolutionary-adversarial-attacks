"""Command line: evoattack run | figures | report."""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

from threadpoolctl import threadpool_limits

from .config import ExperimentConfig, quick_config
from .experiments import EXPERIMENTS, NEEDS, Context


def cpu_model() -> str:
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_environment(out: Path) -> None:
    """Library versions and CPU model only: no user name, host name or paths."""
    import matplotlib
    import numpy
    import pandas
    import sklearn

    info = {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__,
        "pandas": pandas.__version__,
        "matplotlib": matplotlib.__version__,
        "os": platform.system(),
        "cpu": cpu_model(),
        "blas_threads": 1,
    }
    _write_json(out / "environment.json", info)


def run(keys: list[str], cfg: ExperimentConfig, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ctx = Context(cfg, out)
    write_environment(out)
    for key in EXPERIMENTS:
        if key not in keys:
            continue
        if key == "reproduce" and cfg != ExperimentConfig():
            print("reproduce: skipped, it only makes sense with the full settings")
            continue
        missing = [f for f in NEEDS.get(key, ()) if not (out / f).exists()]
        if missing:
            raise SystemExit(f"'{key}' needs {missing} in {out}; run main and members first")
        start = time.time()
        for name, value in EXPERIMENTS[key](ctx).items():
            if name.endswith(".json"):
                _write_json(out / name, value)
            else:
                value.to_csv(out / name, index=False, float_format="%.10g", lineterminator="\n")
        print(f"{key}: done in {time.time() - start:.0f}s", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="evoattack", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="run experiments and save CSV files")
    p_run.add_argument("--only", help=f"comma-separated keys from: {', '.join(EXPERIMENTS)}")
    p_run.add_argument("--quick", action="store_true", help="tiny smoke-test settings")
    for name, text in (("figures", "draw figures"), ("report", "write summary tables")):
        p = sub.add_parser(name, help=f"{text} from the saved CSV files")
        p.add_argument("--quick", action="store_true", help="read results_quick")
        p.add_argument("--out", type=Path)
        if name == "report":
            p.add_argument("--readme", type=Path, help="refresh the tables inside this README")
    p_run.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out = args.out or Path("results_quick" if args.quick else "results")

    if args.command == "run":
        keys = args.only.split(",") if args.only else list(EXPERIMENTS)
        unknown = sorted(set(keys) - set(EXPERIMENTS))
        if unknown:
            parser.error(f"unknown experiment(s): {', '.join(unknown)}")
        with threadpool_limits(1):  # same numbers whatever the machine's core count
            run(keys, quick_config() if args.quick else ExperimentConfig(), out)
    else:
        if not (out / "main.csv").exists():  # checked first, so nothing is created
            parser.error(f"no results in {out}; run `evoattack run` first")
        try:
            if args.command == "figures":
                from .plots import make_figures

                make_figures(out)
            else:
                from .report import write_report

                write_report(out, args.readme)
        except FileNotFoundError as error:  # only some of the experiments have been run
            parser.error(f"file not found: {error.filename}; has `evoattack run` finished?")


if __name__ == "__main__":
    main()
