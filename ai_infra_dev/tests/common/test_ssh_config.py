"""Tests for stdlib SSH config parser replacing sshconf."""

import pytest

from ai_infra_dev.common.ssh_config import (
    host_passwords,
    parse_single_value,
    read_ssh_hosts,
)


def test_host_passwords_handles_equals_quotes_comments_wildcards_and_match(tmp_path):
    config = tmp_path / "config"
    config.write_text(
        "\n".join(
            [
                "IgnoreUnknown Password,BMCHost",
                "Host suzhou-1 suzhou-2 # trailing comment",
                '    Password = "p#1 with space" # comment',
                "Host suzhou-1",
                "    Password later-ignored",
                "Host suzhou-*",
                "    Password wildcard-ignored",
                "Host lianqiuhu-1",
                "    User root",
                "Match host lianqiuhu-1",
                "    Password match-ignored",
            ]
        ),
        encoding="utf-8-sig",
    )
    assert host_passwords(config) == {
        "suzhou-1": "p#1 with space",
        "suzhou-2": "p#1 with space",
        "lianqiuhu-1": None,
    }


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("Host a\n Password one\n Password two\n", "只能配置一个 Password"),
        ("Host a\n Password one two\n", "单个值"),
        ('Host a\n Password "unclosed\n', "引号格式无效"),
        ("Host -bad\n Password secret\n", "不支持的主机别名"),
    ],
)
def test_host_passwords_rejects_malformed_entries(tmp_path, content, match):
    config = tmp_path / "config"
    config.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        host_passwords(config)


def test_read_ssh_hosts_missing_ok_and_single_value_newline(tmp_path):
    assert read_ssh_hosts(tmp_path / "missing", missing_ok=True) == {}
    with pytest.raises(ValueError, match="换行符"):
        parse_single_value('"line1\nline2"', "Password")
