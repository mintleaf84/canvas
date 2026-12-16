"""Execute the formal JSON workflow through the Python API."""

from pathlib import Path

from canvas.workflow import WorkflowEngine


def main():
    """Run the same workflow as canvas workflow.json."""
    base = Path(__file__).resolve().parent
    output = base.parents[1] / "benchmark/workflow_examples/workflow_Ar/python"
    result = WorkflowEngine(base / "workflow.json", output_directory=output).run()
    print(f"Workflow succeeded: {result.success}; state: {result.state_file}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
