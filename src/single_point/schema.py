"""Single-point calculations use the shared system and potential schema."""

TASK_NAME = 'single_point'
TASK_ALIASES = ('sp', 'energy', 'forces')
TASK_DESCRIPTION = 'Single-point potential energy, forces and Cartesian stress'
SINGLE_POINT_SPECS = []


def resolve_single_point_params(params=None):
    """Return the common options; this task has no solver-specific controls."""
    return dict(params or {})


def generate_template(output_filename='task.in'):
    """Write a shared calculation parameter template."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)
