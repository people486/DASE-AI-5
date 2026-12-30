"""从项目根目录执行本文件：审计 -> 提特征 -> 训练/消融/预测 -> 核验。"""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("project5"))
    parser.add_argument("--features", type=Path, default=Path("features/clip_features.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    code = Path(__file__).resolve().parent

    def run(name, *options):
        command = [sys.executable, str(code / name), *map(str, options)]
        print("Running:", subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, check=True)

    run("verify.py")
    run("audit_data.py", "--data-dir", args.data_dir, "--output", args.output_dir / "data_audit.json")
    feature_args = ["--data-dir", args.data_dir, "--output", args.features, "--cache-dir", args.cache_dir,
                    "--batch-size", args.batch_size]
    if args.device:
        feature_args += ["--device", args.device]
    run("features.py", *feature_args)
    train_args = ["--data-dir", args.data_dir, "--features", args.features, "--output-dir", args.output_dir]
    if args.device:
        train_args += ["--device", args.device]
    run("experiment.py", *train_args)
    run("analyze.py", "--results-dir", args.output_dir)
    run("verify.py", "--results-dir", args.output_dir, "--data-dir", args.data_dir)


if __name__ == "__main__":
    main()
