import argparse

from pydantic import ValidationError

from kvern.api.server import serve
from kvern.config import EngineConfig


def main() -> None:
    parser = argparse.ArgumentParser(prog="kvern-server", description="Serve a model over HTTP.")
    parser.add_argument("--config", help="YAML file, for example configs/cpu.yaml")
    parser.add_argument("--host", help="0.0.0.0 accepts connections from other machines")
    parser.add_argument("--port", type=int)
    parser.add_argument("--log-format", choices=["text", "json"])
    args = parser.parse_args()
    try:
        config = EngineConfig.from_yaml(args.config) if args.config else EngineConfig()
        given = {"host": args.host, "port": args.port, "log_format": args.log_format}
        given = {name: value for name, value in given.items() if value is not None}
        server = config.server.model_validate({**config.server.model_dump(), **given})
    except (ValidationError, OSError) as error:
        parser.error(str(error))
    serve(config.model_copy(update={"server": server}))


if __name__ == "__main__":
    main()
