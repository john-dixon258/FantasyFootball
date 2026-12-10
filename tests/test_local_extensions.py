"""The shared application must work without private local extensions."""

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LocalExtensionBoundaryTests(unittest.TestCase):
    def run_isolated(self, script: str) -> None:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cli_demo_and_api_work_without_local_extensions(self) -> None:
        self.run_isolated('''
            import builtins
            from contextlib import redirect_stdout
            from io import StringIO

            original_import = builtins.__import__
            def without_local(name, *args, **kwargs):
                if name == "fantasy_football_ai_analyst._local":
                    raise ModuleNotFoundError("No local extensions", name=name)
                return original_import(name, *args, **kwargs)
            builtins.__import__ = without_local

            from fantasy_football_ai_analyst.interfaces import cli
            assert cli.local_commands is None
            output = StringIO()
            with redirect_stdout(output):
                assert cli.main(["demo"]) == 0
            assert "fictional" in output.getvalue()
            assert "search" in cli._build_parser().format_help()

            from fastapi.testclient import TestClient
            from fantasy_football_ai_analyst.interfaces.api import app
            with TestClient(app) as client:
                assert client.get("/health").status_code == 200
        ''')

    def test_dependency_errors_inside_local_extensions_are_not_hidden(self) -> None:
        self.run_isolated('''
            import builtins

            original_import = builtins.__import__
            def broken_local(name, *args, **kwargs):
                if name == "fantasy_football_ai_analyst._local":
                    raise ModuleNotFoundError(
                        "A dependency inside the extension is missing",
                        name="fictional_local_dependency",
                    )
                return original_import(name, *args, **kwargs)
            builtins.__import__ = broken_local

            try:
                from fantasy_football_ai_analyst.interfaces import cli
            except ModuleNotFoundError as error:
                assert error.name == "fictional_local_dependency"
            else:
                raise AssertionError("The extension dependency failure was hidden")
        ''')
