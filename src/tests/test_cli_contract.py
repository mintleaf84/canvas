"""Regression coverage for the canonical CLI, JSON and MCP contracts."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from canvas.cli import main
from canvas.cli.discovery import operations
from canvas.mcp import _Server


class OperationContractTests(unittest.TestCase):
    """Check public template parity and rejection at the shared boundary."""

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.server = _Server(self.directory, allow_execute=False, allowed=None,
                              vasp_executable=None)

    def invoke(self, *arguments):
        """Capture the CLI output without launching a scientific process."""
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            status = main(arguments)
        return status, output.getvalue()

    def test_all_operations_publish_the_same_template(self):
        entries = self.server.call("list_operations", {})["operations"]
        self.assertEqual(set(operations()), {entry["operation"] for entry in entries})
        for entry in entries:
            name = entry["operation"]
            with self.subTest(operation=name):
                status, output = self.invoke("--template", name)
                self.assertEqual(status, 0)
                description = self.server.call("describe_operation", {
                    "operation": name, "include_schema": True,
                })
                template = self.server.call("generate_call_template", {
                    "operation": name, "format": "mcp",
                })
                self.assertEqual(json.loads(output), description["template"])
                self.assertEqual(template["request"], description["template"])
                self.assertEqual("call" in template, entry["standalone"])
                if entry["standalone"]:
                    self.assertEqual(template["call"]["arguments"]["request"],
                                     description["template"])
                status, output = self.invoke("--schema", name)
                self.assertEqual(status, 0)
                self.assertEqual(json.loads(output), description["schema"])

    def test_mc_trajectory_default_is_independent_of_print_interval(self):
        from canvas.io.config import read_calculation_input
        from canvas.io.json_config import parse_json_config
        from canvas.mc.schema import resolve_mc_params

        deck = self.directory / "task.in"
        for task in ("mc", "monte_carlo"):
            with self.subTest(task=task):
                deck.write_text(f"task_type = {task}\nprint_interval = 4\n")
                ini_params = read_calculation_input(deck)
                json_params = parse_json_config(
                    {"system": {"task_type": "mc"}, "mc": {"print_interval": 4}},
                    base_dir=self.directory,
                )
                self.assertEqual(ini_params["traj_interval"],
                                 resolve_mc_params(json_params).traj_interval)
        deck.write_text("task_type = md, mc\nprint_interval = 4\n")
        params = read_calculation_input(deck)
        self.assertEqual(params["traj_interval"], 4)
        self.assertEqual(params["__task_parameters__"]["mc"]["traj_interval"], 100)
        deck.write_text("task_type = mc\nprint_interval = 4\nntraj = 7\n")
        self.assertEqual(read_calculation_input(deck)["traj_interval"], 7)

    def test_train_uses_output_directory_with_a_filename_prefix(self):
        from canvas.io.config import read_calculation_input
        from canvas.io.json_config import parse_json_config

        deck = self.directory / "task.in"
        deck.write_text("task_type = train\noutput_prefix = dimer\noutput_dir = models\n")
        ini_params = read_calculation_input(deck)
        for section in ("system", "train"):
            with self.subTest(section=section):
                request = {"system": {"task_type": "train"},
                           "train": {"output_dir": "models"}}
                request[section]["output_prefix"] = "dimer"
                json_params = parse_json_config(request, base_dir=self.directory,
                                               validate=False)
                self.assertEqual(ini_params["output_prefix"], "dimer")
                self.assertEqual(ini_params["output_prefix"], json_params["output_prefix"])
                self.assertEqual(ini_params["output_dir"], json_params["output_dir"])

    def test_old_invocations_and_invalid_request_versions_are_rejected(self):
        path = self.directory / "request.json"
        requests = (
            {"active_learning_version": 1, "command": "select",
             "parameters": {"configuration": "settings.json"}},
            {"active_learning_version": 2, "command": "select",
             "parameters": {"configuration": "settings.json"}},
            {"system": {"task_type": "single_point"}},
            {"schema_version": "1.0", "md_analysis_version": 1},
        )
        for request in requests:
            path.write_text(json.dumps(request), encoding="utf-8")
            self.assertEqual(self.invoke("--run", str(path), "--validate-only")[0], 2)
        for arguments in (
            ("template", "--task", "eos"),
            ("--template", "--task", "md"),
            (str(path),),
            ("--run", str(path), "--check"),
            ("--run", str(path), "--run", str(path)),
            ("--describe", "eos", "--output", "out"),
        ):
            self.assertEqual(self.invoke(*arguments)[0], 2)
        self.assertEqual(list(self.directory.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
