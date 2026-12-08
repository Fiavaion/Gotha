import subprocess
import sys

BLOCK_PYSIDE6 = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'PySide6':
            raise ImportError('PySide6 is blocked')
sys.meta_path.insert(0, Block())
"""


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_the_solver_imports_without_pyside6():
    result = _run(BLOCK_PYSIDE6 + "import gotha.solver, gotha.solver.sam3d, gotha.solver.body_model\nprint('ok')")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_the_clean_up_and_placement_modules_do_not_import_torch():
    result = _run("import sys, gotha.solver, gotha.solver.temporal, gotha.solver.world\nprint('torch' in sys.modules)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
