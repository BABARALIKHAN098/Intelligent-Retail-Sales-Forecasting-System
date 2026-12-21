"""Run a temporary loopback-only workspace for browser checks against Spec 11."""
import os
import tempfile
from pathlib import Path

import uvicorn

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(RETAIL_LOCAL="1", RETAIL_DATABASE=f"sqlite:///{Path(tmp)/'test.db'}",
                          RETAIL_ANALYTICS="1")
        from retail_setup import initialize
        initialize("planner@example.org", "planner", os.environ.pop("BROWSER_PASSWORD"),
                   [["CA_1", "HOBBIES_1_001"]])
        uvicorn.run("app:app", host="127.0.0.1", port=8765)
