from __future__ import annotations

from backend.app_factory import create_app
from backend.config import Config


app = create_app()


if __name__ == "__main__":
    cfg = Config()
    app.run(host=cfg.HOST, port=cfg.PORT, debug=cfg.DEBUG)
