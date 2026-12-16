"""Execute candidate-level recovery and ranking through the Python workflow API."""

from pathlib import Path

from canvas.workflow import WorkflowEngine


def main():
    """Run the same definition as canvas workflow.json."""
    base = Path(__file__).resolve().parent
    output = base.parents[1] / "benchmark/workflow_examples/workflow_candidates_Ar/python"
    result = WorkflowEngine(base / "workflow.json", output_directory=output).run()
    print(f"Success: {result.success}; state: {result.state_file}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
