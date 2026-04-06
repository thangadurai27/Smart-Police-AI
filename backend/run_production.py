from __future__ import annotations

from waitress import serve

try:
    from .app_factory import create_app
    from .config import Config
except ImportError:
    from app_factory import create_app
    from config import Config


app = create_app()
cfg = Config()


if __name__ == "__main__":
    serve(app, host=cfg.HOST, port=cfg.PORT)
