import os
from pathlib import Path

# --- Load backend/.env BEFORE any provider or config code runs ---
# We resolve the path relative to this file so it works regardless of
# which directory the process is launched from (project root, backend/, etc.)
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=_env_path, override=False)
        print(f"[env] Loaded {_env_path}")
    except ImportError:
        # dotenv not installed — parse manually
        with open(_env_path) as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _, _v = _line.partition("=")
                    os.environ.setdefault(_k.strip(), _v.strip())
        print(f"[env] Loaded {_env_path} (manual parser — install python-dotenv)")
else:
    print(f"[env] WARNING: {_env_path} not found")

from api.main import app
import uvicorn

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)