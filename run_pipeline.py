"""CLI entrypoint to run the full CausalLift benchmark, charts, and MLflow logging."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from causallift.pipeline import run_full_pipeline


if __name__ == "__main__":
    summary = run_full_pipeline(project_root=ROOT)
    print("CausalLift pipeline completed successfully:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
