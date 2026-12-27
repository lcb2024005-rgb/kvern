import logging
import os
import sys

import uvicorn

from kvern.api.app import create_app
from kvern.api.logs import set_up_logging
from kvern.config import EngineConfig

API_KEY_VARIABLE = "KVERN_API_KEY"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

logger = logging.getLogger(__name__)


def serve(config: EngineConfig) -> None:
    """Run the HTTP server until it is told to stop."""
    set_up_logging(config.server.log_format)
    api_key = os.environ.get(API_KEY_VARIABLE)
    if not api_key and config.server.host not in LOCAL_HOSTS:
        logger.warning("anyone who can reach this server can use it: set %s", API_KEY_VARIABLE)

    failed = False

    def stop_server() -> None:
        # A server that can never answer should exit, so that whatever runs it can react.
        nonlocal failed
        failed = server.should_exit = True

    app = create_app(config, api_key=api_key, on_load_failure=stop_server)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=config.server.host,
            port=config.server.port,
            timeout_graceful_shutdown=config.server.shutdown_timeout_s,
            server_header=False,
            log_config=None,  # Use ours.
            access_log=False,  # Every request already gets a more useful line.
        )
    )
    server.run()
    if failed or not server.started:
        sys.exit(1)
