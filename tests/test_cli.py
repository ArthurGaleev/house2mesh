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

from house2mesh import cli, legacy, pipelines, recipes, workflow


class SetupTests(unittest.TestCase):
    def test_vidmap_linux_libraries_are_scoped_to_its_runtime(self):
        root = cli.ROOT
        libs = f"{root}/.local/vidmap/lib:{root}/.pixi/envs/default/lib"
        script = r"""
            uname() { echo "$PLATFORM"; }
            . ./scripts/env_vidmap.sh
            . ./scripts/env_imloc.sh
            sh -eu -c '
                printf "%s\n" "${LD_LIBRARY_PATH-unset}"
                . ./scripts/env_da3.sh
                printf "%s\n" "${LD_LIBRARY_PATH-unset}"
            '
        """
        cuda = "/cuda/lib64:/user libs"
        for platform, original, expected in (
            ("Linux", None, libs),
            ("Linux", cuda, f"{libs}:{cuda}"),
            ("Darwin", None, "unset"),
            ("Darwin", cuda, cuda),
        ):
            with self.subTest(platform=platform, original=original):
                env = {"PATH": os.defpath, "PLATFORM": platform}
                if original:
                    env["LD_LIBRARY_PATH"] = original
                result = subprocess.check_output(["sh", "-eu", "-c", script], cwd=root, env=env, text=True)
                self.assertEqual(result.splitlines(), [expected, original or "unset"])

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

    def stage(self, command, log, root, *, display=None):
        output = Path(command[command.index("--out") + 1])
        output.mkdir(parents=True, exist_ok=True)
        record = output / "run.json"
        if "--resume" in command:
            self.assertEqual(json.loads(record.read_text())["status"], "completed")
        else:
            record.write_text(json.dumps({"status": "completed"}))
        return 0

    def all_configs(self):
        yield from pipelines.PIPELINES
        yield from legacy.PRESETS
        yield from (str(path) for path in recipes.CONFIGS.rglob("*.json"))

    def test_every_pipeline_and_preset_round_trips_through_portable_json(self):
        for name in self.all_configs():
            with self.subTest(name=name):
                recipe, settings = cli.resolve_config(None, name, {})
                saved = self.root / "saved.json"
                saved.write_text(json.dumps(settings))
                self.assertEqual(cli.resolve_config(None, str(saved), {}), (recipe, settings))
                inputs = {key: self.root / key for key in recipe.get("inputs", {})}
                plan = recipes.render(recipe, self.photos, self.out, "cpu", inputs)
                self.assertTrue(plan)
                for step in plan:
                    launcher, method = step["command"][:2]
                    self.assertEqual(Path(launcher), cli.ROOT / recipes.STAGE_SCRIPT)
                    self.assertTrue(os.access(launcher, os.X_OK))
                    self.assertEqual(method, {"reconstruct": "classical"}.get(
                        step["launcher"], step["launcher"].removeprefix("reconstruct-")))
        self.assertFalse(self.out.exists())

    def test_list_distinguishes_fresh_and_saved_input_pipelines(self):
        for more in ([], ["--all"]):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main(["list", *more]), 0)
            catalog = output.getvalue()
            names = [line.split()[0] for line in catalog.splitlines() if line and not line.startswith("Use ")]
            self.assertEqual(names, [k for k, v in pipelines.PIPELINES.items() if more or not v.inputs])
            self.assertEqual(names[0], "vidmap-keystone-omega")
            self.assertNotIn("preferred-house", catalog)
            self.assertNotIn("pr70", catalog.lower())
            self.assertEqual("[inputs: seed]" in catalog, bool(more))

    def test_default_and_compatible_paths_preserve_stages_and_explicit_scale(self):
        default, settings = cli.resolve_config(None, None, {})
        self.assertEqual(settings["voxel"], 0.04)
        self.assertEqual(default, pipelines.build_pipeline(pipelines.DEFAULT, {})[0])
        self.assertEqual([s["id"] for s in default["steps"]], ["vidmap", "keystone", "mesh"])
        options = [s["args"] for s in default["steps"]]
        self.assertIn("unpatched", options[0])
        self.assertIn("--camera-only", options[0])
        self.assertNotIn("--depth-source", options[0])
        direct, _ = pipelines.build_pipeline("vidmap-omega", {})
        self.assertEqual(direct["steps"][0], default["steps"][0])
        self.assertIn("loma-b", options[1])
        self.assertIn("conditioned", options[1])
        self.assertIn("--camera-only", options[1])
        self.assertEqual(options[2][options[2].index("--depth-workers") + 1], "4")
        serial, _ = pipelines.build_pipeline(pipelines.DEFAULT, {"depth_workers": 1})
        self.assertEqual(serial["steps"][:2], default["steps"][:2])
        args = serial["steps"][2]["args"]
        self.assertEqual(args[args.index("--depth-workers") + 1], "1")
        for alias in ("preferred-house", "configs/preferred-house.json", "configs/experiments/preferred-house.json"):
            with self.subTest(alias=alias):
                old, config = cli.resolve_config(None, alias, {})
                self.assertEqual(config["voxel"], 0.039843355946482105)
                self.assertEqual(old, pipelines.build_pipeline(pipelines.DEFAULT, {"voxel": config["voxel"]})[0])
                self.assertEqual(old["steps"][:-1], default["steps"][:-1])

    def test_optional_output_and_native_depth_window(self):
        args = ["run", "--photos", str(self.photos), "--device", "cuda", "--pipeline", "vidmap",
                "--matcher", "romaomega", "--depth-window", "7", "--depth-scale-filtering", "pr70", "--dry-run"]
        with contextlib.redirect_stdout(io.StringIO()) as result:
            self.assertEqual(cli.main(args), 0)
        command = result.getvalue()
        self.assertIn("output/vidmap/vidmap", command)
        self.assertIn("--native-depth-window 7", command)
        self.assertIn("--depth-window 12", command)
        self.assertNotIn("--camera-only", command)
        self.assertIn("--depth-scale-filtering pr70", command)

    def test_optional_depth_filter_only_changes_the_vidmap_masks(self):
        base, _ = pipelines.build_pipeline("vidmap", {})
        variant, _ = pipelines.build_pipeline("vidmap", {"depth_scale_filtering": "pr70"})
        self.assertEqual(variant, cli.resolve_config(None, "vidmap-omega-w5-pr70", {})[0])
        args = base["steps"][0]["args"]
        args[args.index("--depth-scale-filtering") + 1] = "pr70"
        self.assertEqual(base, variant)

    def test_cli_overrides_saved_config_without_changing_the_input_file(self):
        path = self.root / "sample config.json"
        original = '{"pipeline":"vidmap-keystone-omega", "depth_window":3, "refinement_rounds":9}'
        path.write_text(original)
        with contextlib.redirect_stdout(io.StringIO()) as result:
            self.assertEqual(cli.main(["run", "--config", str(path), "--depth-window", "7",
                                       "--voxel", "0.07", "--show-config"]), 0)
        settings = json.loads(result.getvalue())
        self.assertEqual(settings["depth_window"], 7)
        self.assertEqual(settings["refinement_rounds"], 9)
        self.assertEqual(settings["voxel"], 0.07)
        self.assertEqual(path.read_text(), original)
        recipe, _ = cli.resolve_config(None, str(path), {"voxel": 0.07})
        steps = [row["args"] for row in recipe["steps"]]
        self.assertNotIn("--voxel", steps[0])
        self.assertEqual([args[args.index("--voxel") + 1] for args in steps[1:]], ["0.04", "0.07"])
        self.assertFalse(self.out.exists())

    def test_invalid_and_irrelevant_settings_fail_before_any_work(self):
        cases = [("unknown", {}), ("vidmap", {"depth_window": 2}), ("vidmap", {"depth_window": True}),
                 ("vidmap", {"voxel": float("nan")}), ("vidmap", {"voxel": float("inf")}),
                 ("vidmap", {"matcher": "other"}), ("vidmap", {"conditioned_window": 5}),
                 ("vidmap", {"refinement_rounds": 2}), ("vidmap", {"depth_widow": 5}),
                 ("keystone", {"gluemap_join_filter": "dg"}), ("gluemap", {"model": "invalid"}),
                 ("gluemap", {"depth_max_side": 13}), ("omega", {"neighbours": 13}),
                 ("omega", {"depth_workers": 0}), ("vidmap", {"depth_workers": 4}),
                 ("da3", {"overlap": 30}), ("classical", {"voxel": 0.04}),
                 ("vidmap-keystone-omega", {"refinement_rounds": 0})]
        for name, params in cases:
            with self.subTest(name=name, params=params), self.assertRaises(ValueError):
                pipelines.build_pipeline(name, params)
        with self.assertRaisesRegex(ValueError, "Unknown config"):
            cli.resolve_config(None, str(self.root / "preferred-house.json"), {})
        self.assertFalse(self.out.exists())

    def test_stage_specific_options_and_required_inputs(self):
        recipe, _ = pipelines.build_pipeline("keystone-omega", {"initializer": "gluemap", "gluemap_join_filter": "dg"})
        with self.assertRaisesRegex(ValueError, "seed"):
            recipes.render(recipe, self.photos, self.out, "cuda", {})
        steps = recipes.render(recipe, self.photos, self.out, "cuda", {"seed": self.root / "seed"})
        self.assertIn("dg", steps[0]["command"])
        self.assertNotIn("dg", steps[1]["command"])
        variant, _ = pipelines.build_pipeline("vidmap", {"depth_source": "conditioned", "conditioned_window": 8})
        self.assertIn("--depth-window 8", " ".join(variant["steps"][0]["args"]))
        with self.assertRaisesRegex(ValueError, "CPU"):
            recipes.render(pipelines.build_pipeline("classical", {})[0], self.photos, self.out, "cuda", {})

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
        for name in self.all_configs():
            recipe, _ = cli.resolve_config(None, name, {})
            inputs = {key: self.root / key for key in recipe.get("inputs", {})}
            for stage in recipes.render(recipe, self.photos, self.out, "cpu", inputs):
                with self.subTest(recipe=name, stage=stage["id"]):
                    parsers[stage["launcher"]].parse_args(stage["command"][2:])

    def test_classical_resume_is_rejected_before_touching_saved_work(self):
        self.out.mkdir(parents=True)
        saved = self.out / "workflow.json"
        saved.write_text("saved classical result")
        plan = [{"launcher": "reconstruct"}]
        with self.assertRaisesRegex(ValueError, "no resume mode"):
            workflow.execute(self.recipe, plan, self.photos, self.out, {}, resume=True, root=self.root)
        self.assertEqual(saved.read_text(), "saved classical result")

    def test_run_records_replayable_settings_pins_and_artifacts_and_checks_resume(self):
        runtime = self.root / "runtime/vidmap"
        runtime.mkdir(parents=True)
        (runtime / "sources.json").write_text('{"vidmap":{"revision":"pinned"}}')
        (runtime / "uv.lock").write_text("locked")
        recipe, settings = pipelines.build_pipeline("vidmap", {"depth_window": 3, "voxel": 0.08})
        plan = self.plan(recipe, "cuda")
        config = self.out / "config.json"
        def emulate(command, log, root, *, display=None):
            self.assertEqual(json.loads(config.read_text()), settings)
            status = self.stage(command, log, root)
            (self.out / "vidmap/primary.glb").write_bytes(b"fixture")
            return status
        with patch.object(workflow, "stream_command", side_effect=emulate), contextlib.redirect_stdout(io.StringIO()):
            workflow.execute(recipe, plan, self.photos, self.out, {}, root=self.root, settings=settings)
            saved = json.loads((self.out / "workflow.json").read_text())
            self.assertEqual(saved["pinned_revisions"]["runtime/vidmap/sources.json/vidmap/revision"], "pinned")
            self.assertIn("runtime/vidmap/uv.lock", saved["identity"]["source"])
            self.assertEqual(saved["steps"][0]["artifacts"], ["vidmap/run.json", "vidmap/primary.glb"])
            rerun, replay = cli.resolve_config(None, str(config), {})
            self.assertEqual(rerun, recipe)
            workflow.execute(rerun, plan, self.photos, self.out, {}, resume=True, root=self.root, settings=replay)
        config.write_text(json.dumps({**settings, "voxel": 0.03}))
        with patch.object(workflow, "stream_command") as run, self.assertRaisesRegex(ValueError, "changed"):
            workflow.execute(recipe, plan, self.photos, self.out, {}, resume=True, root=self.root, settings=settings)
        run.assert_not_called()

    def test_explicit_recipes_and_invalid_config_files(self):
        file = self.root / "recipe.json"
        file.write_text(json.dumps(self.recipe))
        with self.assertRaisesRegex(ValueError, "cannot take pipeline overrides"):
            cli.resolve_config(None, str(file), {"voxel": 0.04})
        for contents in ("[]", "{}", '{"pipeline":"vidmap","out":"../photos"}', '{"pipeline":"invalid"}'):
            file.write_text(contents)
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                cli.resolve_config(None, str(file), {})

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
        def fail_second(command, log, root, *, display=None):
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
        self.assertIn("finished_utc", record)
        self.assertIn("elapsed_seconds", record["steps"][0])
        self.assertNotIn("elapsed_seconds", record["steps"][1])
        self.assertIn("(stopped)", (self.out / "logs/live.log").read_text())


if __name__ == "__main__":
    unittest.main()
