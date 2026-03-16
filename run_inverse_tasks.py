"""Convenience launcher for running one or multiple inverse-problem tasks.

Examples:
  python run_inverse_tasks.py --dataset hsi_mat --model ot --method pnp_flow --tasks denoising superresolution
  python run_inverse_tasks.py --dataset hsi_mat --model ot --method pnp_flow --tasks all --device cuda:0
"""

import argparse
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Run Flower inverse-problem tasks from one entrypoint.")
    parser.add_argument("--dataset", default="hsi_mat")
    parser.add_argument("--model", default="ot")
    parser.add_argument("--method", default="pnp_flow")
    parser.add_argument("--eval_split", default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--noise_type", default="gaussian")
    parser.add_argument("--batch_size_ip", type=int, default=1)
    parser.add_argument("--max_batch", type=int, default=1)
    parser.add_argument("--tasks", nargs="+", default=["all"],
                        help="Task list, e.g. denoising inpainting superresolution; or single value all.")
    parser.add_argument("--extra_opts", nargs=argparse.REMAINDER, default=[],
                        help="Extra key-value pairs passed to main.py --opts.")
    return parser.parse_args()


def run_task(task, args):
    cmd = [
        sys.executable,
        "main.py",
        "--opts",
        "dataset", args.dataset,
        "model", args.model,
        "method", args.method,
        "eval", "True",
        "train", "False",
        "eval_split", args.eval_split,
        "problem", task,
        "noise_type", args.noise_type,
        "batch_size_ip", str(args.batch_size_ip),
        "max_batch", str(args.max_batch),
        "device", args.device,
    ]
    if args.extra_opts:
        cmd.extend(args.extra_opts)

    print("[run_inverse_tasks] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    tasks = args.tasks
    if len(tasks) == 1 and tasks[0] == "all":
        tasks = ["all"]

    for task in tasks:
        run_task(task, args)


if __name__ == "__main__":
    main()
