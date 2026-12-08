import subprocess
import sys

BLOCKED = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("PySide6", "torch"):
            raise ImportError(f"{name} is blocked")
sys.meta_path.insert(0, Block())
import gotha.mhr, gotha.retarget, gotha.export, gotha.unreal
gotha.mhr.skeleton()
print("ok")
"""


def test_the_export_path_imports_without_pyside6_or_torch():
    result = subprocess.run([sys.executable, "-c", BLOCKED], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
