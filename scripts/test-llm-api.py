#!/usr/bin/env python3
"""Check an OpenAI-compatible vLLM or P/D endpoint with a short chat request."""

import argparse
import json
import shlex
import subprocess
import sys
import urllib.parse
import urllib.request


def request(base_url, path, payload=None, *, stream=False):
    # Connect directly from the client (or the selected SSH host).
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base_url + path, data=data, headers={"Content-Type": "application/json"}
    )
    with opener.open(req, timeout=120 if payload is not None else 10) as response:
        if stream:
            for line in response:
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
        else:
            return response.read().decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000",
        help="从请求发起端可访问的服务地址，例如 http://172.27.5.152:18300",
    )
    parser.add_argument("--model", help="直接请求指定的模型，跳过交互选择")
    parser.add_argument(
        "--ssh", help="例如 'ssh2 jiangyinzuo@suzhou-a3-129'；省略时本地执行"
    )
    parser.add_argument("--stream", action="store_true", help="流式输出；默认等待完整响应")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/").removesuffix("/v1")
    url = urllib.parse.urlsplit(base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.query or url.fragment:
        parser.error("--base-url 需要 HTTP(S) 服务地址")
    ssh = shlex.split(args.ssh) if args.ssh is not None else []
    if args.ssh is not None and not ssh:
        parser.error("--ssh 不能为空")

    def call(path, payload=None, *, stream=False):
        if not ssh:
            return request(base_url, path, payload, stream=stream)
        # Run this standard-library client remotely without installing repository code.
        import inspect

        source = "import json,sys,urllib.request\n" + inspect.getsource(request)
        source += "\nresult=request(**json.load(sys.stdin))\nif result is not None: print(result,end='')\n"
        command = shlex.join(["python3", "-c", source])
        body = json.dumps({
            "base_url": base_url, "path": path, "payload": payload, "stream": stream,
        }).encode("utf-8")
        result = subprocess.run(
            [*ssh, command],
            input=body,
            stdout=None if stream else subprocess.PIPE,
            check=True,
        )
        if not stream:
            return result.stdout.decode("utf-8")

    # vLLM、example-proxy、Motor 均支持模型列表，健康检查路径则各不相同。
    print(f"查询 {base_url}/v1/models …", flush=True)
    response = json.loads(call("/v1/models"))
    rows = response["data"]
    models = [row["id"] for row in rows]
    if not models or any(not isinstance(model, str) or not model for model in models):
        raise ValueError("模型列表无效或没有可用模型")
    for index, model in enumerate(models, 1):
        print(f"{index}) {model}")
    model = args.model
    if model is not None and model not in models:
        raise ValueError(f"服务未提供模型 {model}")
    while model is None:
        choice = input("选择模型编号 [1，q 取消]：").strip() or "1"
        if choice.lower() == "q":
            return 0
        if choice.isascii() and choice.isdigit() and 1 <= int(choice) <= len(models):
            model = models[int(choice) - 1]
            break
        print("请输入有效编号")
    selected = rows[models.index(model)]
    if "p_instances_num" in selected or "d_instances_num" in selected:
        p, d = selected.get("p_instances_num", 0), selected.get("d_instances_num", 0)
        if not (p > 0 and d > 0):
            raise ValueError(f"{model} 尚未就绪，Prefill={p}，Decode={d}")
        print(f"{model} 已就绪，Prefill={p}，Decode={d}", flush=True)
    print(f"向 {model} 提问：写一首关于人工智能的诗（{'流式' if args.stream else '非流式'}输出）…", flush=True)
    result = call(
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "写一首关于人工智能的诗"}],
            "max_tokens": 20,
            "stream": args.stream,
        },
        stream=args.stream,
    )
    if not args.stream:
        reply = json.loads(result)
        if not isinstance(reply, dict) or not reply.get("choices"):
            raise ValueError(f"响应缺少有效的 choices，收到 {result[:500]}")
        print(json.dumps(reply, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
        EOFError,
    ) as exc:
        print("error: " + str(exc), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
