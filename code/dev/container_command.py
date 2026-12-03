"""Build container commands without changing caller process or environment policy."""

from ssh_common.config import USER_IN_CONTAINER


def container_exec(container, arguments, *, interactive=False, attach_stdin=False):
    flags = []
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
