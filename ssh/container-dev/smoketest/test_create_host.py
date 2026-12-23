from containers.commands import create
from ssh_common.config import SESSION_PROXY_ENV_KEYS


def test_docker_command_uses_host_ipc():
    command = create.docker_command("example", "/home/user")

    assert "--ipc=host" in command
    assert "--shm-size" not in command


def test_docker_command_does_not_freeze_session_proxy_env(monkeypatch):
    for key in SESSION_PROXY_ENV_KEYS:
        monkeypatch.setenv(key, "http://proxy.example:8888")
    monkeypatch.setenv("SOC_VERSION", "ascend910_9382")
    monkeypatch.setenv("SSH_HOSTNAME_ALIAS", "xiaoqiaoling-a3-24")
    monkeypatch.setenv("GOPROXY", "http://mirrors.example/goproxy/")

    command = create.docker_command("example", "/home/user")
    env_args = [
        value for flag, value in zip(command, command[1:]) if flag == "--env"
    ]

    for key in SESSION_PROXY_ENV_KEYS:
        assert key not in env_args
        assert not any(arg.startswith(f"{key}=") for arg in env_args)
    assert "SOC_VERSION" in env_args
    assert "SSH_HOSTNAME_ALIAS" in env_args
    assert "GOPROXY" in env_args
