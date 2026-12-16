"""Generate a small, local-potential workflow demonstrating structural branches."""

from pathlib import Path

from canvas.workflow.artifacts import atomic_write


def template():
    """Return a JSON-ready serial/parallel structure-and-dynamics example."""
    return {
        "workflow_version": "1.0",
        "workflow_name": "structure_and_dynamics",
        "output_directory": "./workflow_output",
        "max_workers": 2,
        "cpu_budget": 2,
        "failure_policy": "continue_independent",
        "defaults": {
            "potential": {
                "potential_type": "lj",
                "lj_epsilon": 0.01032,
                "lj_sigma": 3.405,
                "lj_cutoff": 5.5,
            }
        },
        "inputs": {"structure": {"file": "./POSCAR", "pbc_dimension": 3}},
        "nodes": [
            {
                "id": "relax",
                "node_type": "calculation",
                "task_type": "relax",
                "inputs": {"structure": "@inputs.structure"},
                "parameters": {
                    "relax_mode": "positions",
                    "force_tol": 0.001,
                    "relax_steps": 100,
                },
            },
            {
                "id": "nve",
                "node_type": "calculation",
                "task_type": "md",
                "inputs": {"structure": "@relax.structure"},
                "parameters": {
                    "ensemble_type": "nve",
                    "total_steps": 20,
                    "temperature_k": 30.0,
                    "timestep_fs": 0.5,
                    "random_seed": 42,
                    "traj_interval": 1,
                    "auto_plot": False,
                },
            },
            {
                "id": "supercell",
                "node_type": "transform",
                "operation_type": "make_supercell",
                "inputs": {"structure": "@relax.structure"},
                "parameters": {"supercell_matrix": [2, 2, 2]},
            },
            {
                "id": "vacancy",
                "node_type": "transform",
                "operation_type": "remove_atoms",
                "inputs": {"structure": "@supercell.structure"},
                "parameters": {"select_atoms": "1"},
            },
        ],
        "outputs": {
            "relaxed_structure": "@relax.structure",
            "final_structure": "@nve.final_structure",
            "defect_structure": "@vacancy.structure",
        },
    }


def generate_template(filename="workflow.json"):
    """Write JSON only; task.in keeps the native serial task-list syntax."""
    path = Path(filename).expanduser().resolve()
    if path.suffix.lower() != ".json":
        raise ValueError(
            "Formal workflows require a .json file; "
            "task.in retains task_type = relax, md"
        )
    atomic_write(path, template())
    print(f">>> [Workflow] Template saved: {path}")
    return path
