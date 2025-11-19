import argparse
import subprocess
import sys
import os


def run(cmd, cwd=None):
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=cwd)
    if res.returncode != 0:
        raise SystemExit(f"Command failed: {' '.join(cmd)}")


def main(args):
    data_dir = args.data_dir
    working = args.working_dir
    out_dir = args.out_dir or working
    os.makedirs(working, exist_ok=True)
    if args.steps in ("all", "data"):
        run([sys.executable, "scripts/data_loading.py", "--data-dir", data_dir, "--out-dir", working])
        if args.steps == "data":
            return
    if args.steps in ("all", "train"):
        run([sys.executable, "scripts/train_model.py", "--data-dir", working, "--out-dir", out_dir])
        if args.steps == "train":
            return
    if args.steps in ("all", "optimize"):
        cmd = [sys.executable, "scripts/optimize_squad.py", "--data-dir", out_dir, "--out-dir", out_dir, "--purse", str(args.purse), "--max_players", str(args.max_players), "--max_overseas", str(args.max_overseas)]
        run(cmd)
        if args.steps == "optimize":
            return
    if args.steps in ("all", "submit"):
        sel_fp = os.path.join(out_dir, "selected_players.csv")
        if not os.path.exists(sel_fp):
            raise SystemExit(f"Selection file not found: {sel_fp}. Run optimize step first.")
        cmd = [sys.executable, "scripts/make_submission.py", "--in", sel_fp, "--out", args.submission_dir, "--team-name", args.team_name]
        if args.team_rationale:
            cmd += ["--rationale", args.team_rationale]
        run(cmd)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Orchestrate the RR analytics pipeline steps")
    p.add_argument("--data-dir", default="./data", help="Folder containing raw CSVs")
    p.add_argument("--working-dir", default="./working", help="Working folder for cleaned data and outputs")
    p.add_argument("--out-dir", default=None, help="Explicit output folder (defaults to working-dir)")
    p.add_argument("--submission-dir", default="./submission", help="Folder to place submission PDF/CSV")
    p.add_argument("--steps", choices=["all","data","train","optimize","submit"], default="all", help="Which pipeline step(s) to run")
    p.add_argument("--purse", type=float, default=60.0)
    p.add_argument("--max_players", type=int, default=9)
    p.add_argument("--max_overseas", type=int, default=4)
    p.add_argument("--team-name", default="TeamName")
    p.add_argument("--team-rationale", default=None)
    args = p.parse_args()
    main(args)
