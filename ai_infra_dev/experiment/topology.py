"""Role and client endpoint selection for resolved experiment deployments."""


def backend_roles(config: dict) -> tuple[str, ...]:
    return ("server",) if config.get("server") is not None else ("prefill", "decode")


def client_role(config: dict) -> str:
    """The container from which clients can reach the experiment's HTTP endpoint."""
    return backend_roles(config)[-1]


def endpoint_port(config: dict) -> int:
    return config["server" if client_role(config) == "server" else "proxy"]["port"]
