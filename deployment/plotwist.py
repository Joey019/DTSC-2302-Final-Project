from pathlib import Path
import os
import runpy
import sys

# Run the main Plotwist application from the repository root.
project_root = Path(__file__).resolve().parent.parent
os.chdir(project_root)
sys.path.insert(0, str(project_root))

runpy.run_path(str(project_root / "app.py"), run_name="__main__")