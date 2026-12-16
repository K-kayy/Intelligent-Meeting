from pathlib import Path

_entrypoint = Path(__file__).resolve().parent / "streamlit_app.py"
exec(compile(_entrypoint.read_bytes(), str(_entrypoint), "exec"))