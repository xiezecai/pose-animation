"""Build the final paper from the repository root; no dataset is required."""
from pathlib import Path
import shutil
import subprocess
ROOT = Path(__file__).resolve().parents[1]
paper = ROOT / "paper"
out = ROOT / "output"
out.mkdir(exist_ok=True)
for cmd in [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], ["bibtex", "main"], ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]]:
    result = subprocess.run(cmd, cwd=paper, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout[-4000:] + result.stderr)
shutil.copy2(paper / "main.pdf", out / "pose_animation_paper.pdf")
print(out / "pose_animation_paper.pdf")
