"""Recipe execution boundaries and real workflow checkpoint transitions."""
from copy import deepcopy
import argparse
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import signal
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from house2mesh import cli, recipes, workflow


class SetupTests(unittest.TestCase):
    def test_default_and_preloaded_setup_select_the_same_runtimes(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(cli.subprocess, "run") as run:
            run.return_value.returncode = 0
            self.assertEqual(cli.main(["setup"]), 0)
            run.assert_called_once_with(["sh", "scripts/setup.sh", "none"], cwd=cli.ROOT, env={})
            run.return_value.returncode = 7
            self.assertEqual(cli.main(["setup", "--preloaded"]), 7)
            run.assert_called_with(["sh", "scripts/setup.sh", "none"], cwd=cli.ROOT,
                                   env={"HOUSE2MESH_WEIGHTS_OFFLINE": "1"})
            self.assertNotIn("HOUSE2MESH_WEIGHTS_OFFLINE", os.environ)

    def test_adding_gluemap_respects_existing_offline_setting(self):
        with patch.dict(os.environ, {"HOUSE2MESH_WEIGHTS_OFFLINE": "1"}), patch.object(subprocess, "run") as run:
            cli.main(["setup", "--gluemap", "pi3x"])
            self.assertEqual(run.call_args.args[0][-1], "pi3x")
            self.assertEqual(run.call_args.kwargs["env"]["HOUSE2MESH_WEIGHTS_OFFLINE"], "1")


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.photos = self.root / "original photos"
        self.photos.mkdir()
        self.out = self.root / "output" / "test"
        runtime = self.root / recipes.RUNTIMES["reconstruct-vidmap"]
        runtime.parent.mkdir(parents=True)
        runtime.write_text("test runtime")
        (self.root / "scripts").mkdir()
        (self.root / recipes.STAGE_SCRIPT).write_text("test launcher")
        self.recipe = {"schema_version": 1, "id": "test", "steps": [
            {"id": name, "launcher": "reconstruct-vidmap", "args": [
                "--photos", "{photos}", "--out", "{out}/" + name, "--device", "{device}"]}
            for name in ("first", "second")]}

    def plan(self, recipe=None, device="cpu"):
        return recipes.render(recipe or self.recipe, self.photos, self.out, device, {}, self.root)

    def stage(self, command, log, root):
        output = Path(command[command.index("--out") + 1])
        output.mkdir(parents=True, exist_ok=True)
        record = output / "run.json"
        if "--resume" in command:
            self.assertEqual(json.loads(record.read_text())["status"], "completed")
        else:
            record.write_text(json.dumps({"status": "completed"}))
        return 0

    def test_shipped_recipes_are_renderable_without_models_or_old_outputs(self):
        for path in recipes.CONFIGS.rglob("*.json"):
            with self.subTest(path=path.name):
                recipe = recipes.load_recipe(path)
                inputs = {name: self.root / name for name in recipe.get("inputs", {})}
                plan = recipes.render(recipe, self.photos, self.out, "cpu", inputs)
                self.assertTrue(plan)
                self.assertEqual(recipes.resolve_recipe(recipe["id"]), path)
                for step in plan:
                    launcher, method = step["command"][:2]
                    self.assertEqual(Path(launcher), cli.ROOT / recipes.STAGE_SCRIPT)
                    self.assertTrue(os.access(launcher, os.X_OK))
                    self.assertEqual(method, {"reconstruct": "classical"}.get(
                        step["launcher"], step["launcher"].removeprefix("reconstruct-")))
        self.assertFalse(self.out.exists())

    def test_recommended_list_is_short_and_full_catalog_is_discoverable(self):
        primary = [r["id"] for r in recipes.recipes()]
        self.assertEqual(primary, ["preferred-house", "vidmap-omega-dense", "vidmap-omega-w5-pr70"])
        available = {p.stem for p in recipes.CONFIGS.rglob("*.json")}
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(["list", "--all"]), 0)
        names = [line.split()[0] for line in output.getvalue().splitlines()]
        self.assertEqual(names[:3], primary)
        self.assertCountEqual(names, available)
        self.assertIn("[inputs: seed]", output.getvalue())

    def test_default_name_and_previous_path_render_the_same_preferred_run(self):
        cmd = ["run", "--photos", str(self.photos), "--out", str(self.out), "--device", "cuda", "--dry-run"]
        plans = []
        for option in ([], ["--config", "preferred-house"],
                       ["--config", str(recipes.CONFIGS / "experiments/preferred-house.json")]):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main(cmd + option), 0)
            plans.append(output.getvalue())
        self.assertEqual(len(set(plans)), 1)
        self.assertEqual([line.split(":")[0] for line in plans[0].splitlines()], ["vidmap", "keystone", "mesh"])
        self.assertFalse(self.out.exists())

    def test_unknown_recipe_never_falls_back_to_default(self):
        with self.assertRaisesRegex(ValueError, "list --all"):
            recipes.resolve_recipe("typo")
        other = self.root / "preferred-house.json"
        self.assertEqual(recipes.resolve_recipe(str(other)), other)

    def test_dry_run_creates_no_output_and_preserves_paths_with_spaces(self):
        recipe = self.root / "recipe.json"
        recipe.write_text(json.dumps(self.recipe))
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(["run", "--config", str(recipe), "--photos", str(self.photos),
                             "--out", str(self.out), "--device", "cpu", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertFalse(self.out.exists())
        self.assertIn(str(self.photos), self.plan()[0]["command"])

    def test_recipe_arguments_match_native_parsers_without_importing_models(self):
        modules = {"reconstruct": "pipeline", "continue-omega": "omega_continue", **{
            "reconstruct-" + name: name for name in ("da3", "vidmap", "keystone", "gluemap", "imloc")}}
        parsers = {}
        for launcher, module in modules.items():
            tree = ast.parse((cli.ROOT / "house2mesh" / (module + ".py")).read_text())
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                            and n.name == ("parser" if module == "pipeline" else "main"))
            prefix = []
            for statement in function.body:
                if isinstance(statement, ast.Return) or any(
                    isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "parse_args" for n in ast.walk(statement)):
                    break
                prefix.append(statement)
            namespace = {"argparse": argparse, "Path": Path, "__doc__": "native CLI check"}
            exec(compile(ast.Module(body=prefix, type_ignores=[]), module, "exec"), namespace)
            parsers[launcher] = namespace["cli"]
        for path in recipes.CONFIGS.rglob("*.json"):
            recipe = recipes.load_recipe(path)
            inputs = {key: self.root / key for key in recipe.get("inputs", {})}
            for stage in recipes.render(recipe, self.photos, self.out, "cpu", inputs):
                with self.subTest(recipe=path.name, stage=stage["id"]):
                    parsers[stage["launcher"]].parse_args(stage["command"][2:])

    def test_classical_resume_is_rejected_before_touching_saved_work(self):
        self.out.mkdir(parents=True)
        saved = self.out / "workflow.json"
        saved.write_text("saved classical result")
        plan = [{"launcher": "reconstruct"}]
        with self.assertRaisesRegex(ValueError, "no resume mode"):
            workflow.execute(self.recipe, plan, self.photos, self.out, {}, resume=True, root=self.root)
        self.assertEqual(saved.read_text(), "saved classical result")

    def test_interrupt_drains_checkpoint_log_from_real_subprocess(self):
        timers = []
        class InterruptLog(io.StringIO):
            def write(stream, value):
                result = super().write(value)
                if value == "READY\n":
                    timer = threading.Timer(.05, os.kill, args=(os.getpid(), signal.SIGINT))
                    timers.append(timer)
                    timer.start()
                return result
        program = ("import signal,sys,time\n"
                   "def stop(*args):\n"
                   " sys.stdout.write('x' * 262144 + '\\nCHECKPOINT SAVED\\n'); sys.stdout.flush(); sys.exit(0)\n"
                   "signal.signal(signal.SIGINT, stop)\n"
                   "print('READY', flush=True)\n"
                   "while True: time.sleep(1)\n")
        log = InterruptLog()
        try:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
                workflow.stream_command([sys.executable, "-u", "-c", program], log, self.root)
        finally:
            for timer in timers:
                timer.cancel()
                timer.join()
        self.assertTrue(log.getvalue().endswith("CHECKPOINT SAVED\n"))

    def test_rejects_missing_inputs_and_output_escape(self):
        changed = deepcopy(self.recipe)
        changed["inputs"] = {"seed": "camera source"}
        with self.assertRaisesRegex(ValueError, "missing"):
            self.plan(changed)
        changed = deepcopy(self.recipe)
        changed["steps"][0]["args"][3] = "{out}/../../escape"
        with self.assertRaisesRegex(ValueError, "inside"):
            self.plan(changed)
        changed["steps"][0]["args"][3] = "{out.__class__}"
        with self.assertRaisesRegex(ValueError, "placeholder"):
            self.plan(changed)

    def test_failure_and_manual_resume_preserve_native_checkpoint(self):
        calls = []
        def fail_second(command, log, root):
            calls.append(command)
            return 9 if command[command.index("--out") + 1].endswith("/second") else self.stage(command, log, root)
        with patch.object(workflow, "stream_command", side_effect=fail_second), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "exited 9"):
                workflow.execute(self.recipe, self.plan(), self.photos, self.out, {}, root=self.root)
        before = (self.out / "first/run.json").read_bytes()
        self.assertEqual(json.loads((self.out / "workflow.json").read_text())["status"], "failed")
        with patch.object(workflow, "stream_command", side_effect=self.stage) as run, contextlib.redirect_stdout(io.StringIO()):
            workflow.execute(self.recipe, self.plan(), self.photos, self.out, {}, resume=True, root=self.root)
            self.assertIn("--resume", run.call_args_list[0].args[0])
            self.assertNotIn("--resume", run.call_args_list[1].args[0])
        self.assertEqual(before, (self.out / "first/run.json").read_bytes())
        self.assertEqual(json.loads((self.out / "workflow.json").read_text())["status"], "completed")

    def test_changed_source_or_backend_cannot_resume(self):
        with patch.object(workflow, "stream_command", side_effect=self.stage), contextlib.redirect_stdout(io.StringIO()):
            workflow.execute(self.recipe, self.plan(), self.photos, self.out, {}, root=self.root)
        before = (self.out / "workflow.json").read_bytes()
        with patch.object(workflow, "stream_command") as run:
            with self.assertRaisesRegex(ValueError, "changed"):
                workflow.execute(self.recipe, self.plan(device="cuda"), self.photos, self.out, {}, resume=True, root=self.root)
            (self.root / recipes.STAGE_SCRIPT).write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                workflow.execute(self.recipe, self.plan(), self.photos, self.out, {}, resume=True, root=self.root)
            run.assert_not_called()
        self.assertEqual(before, (self.out / "workflow.json").read_bytes())

    def test_changed_external_model_root_cannot_resume(self):
        with patch.object(workflow, "stream_command", side_effect=self.stage), contextlib.redirect_stdout(io.StringIO()):
            workflow.execute(self.recipe, self.plan(), self.photos, self.out, {}, root=self.root)
        before = (self.out / "workflow.json").read_bytes()
        with patch.dict(os.environ, {"HOUSE2MESH_MODELS_DIR": str(self.root / "different models")}), \
             patch.object(workflow, "stream_command") as run:
            with self.assertRaisesRegex(ValueError, "changed"):
                workflow.execute(self.recipe, self.plan(), self.photos, self.out, {}, resume=True, root=self.root)
            run.assert_not_called()
        self.assertEqual(before, (self.out / "workflow.json").read_bytes())

    def test_interruption_is_recorded_without_starting_another_stage(self):
        with patch.object(workflow, "stream_command", side_effect=KeyboardInterrupt) as run, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                workflow.execute(self.recipe, self.plan(), self.photos, self.out, {}, root=self.root)
            self.assertEqual(run.call_count, 1)
        record = json.loads((self.out / "workflow.json").read_text())
        self.assertEqual(record["status"], "stopped")
        self.assertEqual([step["status"] for step in record["steps"]], ["stopped", "pending"])


if __name__ == "__main__":
    unittest.main()
