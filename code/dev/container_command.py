"""Build container commands without changing caller process or environment policy."""

from ssh_common.config import (
    NO_PROXY_ENV_KEYS,
    SESSION_PROXY_ENV_KEYS,
    USER_IN_CONTAINER,
)


def container_exec(
    container,
    arguments,
    *,
    interactive=False,
    attach_stdin=False,
    forward_proxy=False,
):
    flags = []
    if forward_proxy:
        for key in (*SESSION_PROXY_ENV_KEYS, *NO_PROXY_ENV_KEYS):
            flags += ["-e", key]
    if interactive:
        flags.append("-it")
    elif attach_stdin:
        flags.append("-i")
    return [
        "docker",
        "exec",
        "--user",
        USER_IN_CONTAINER,
        *flags,
        container,
        *arguments,
    ]
