"""
Main entry point wrapper that runs app/app.py.
Allows both `streamlit run app.py` and `streamlit run app/app.py` to work identically.
"""
import runpy
from pathlib import Path

app_path = Path(__file__).parent / "app" / "app.py"
runpy.run_path(str(app_path), run_name="__main__")
