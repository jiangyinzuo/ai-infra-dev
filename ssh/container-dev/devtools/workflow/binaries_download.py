#!/usr/bin/env python3
"""ARM64 tool downloads on Python 3.9+, with optional gh API and Rich progress."""

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tarfile

# Newer ARM64 releases require GLIBC_2.39; the target servers provide GLIBC_2.38.
TREE_SITTER_TAG = "v0.25.10"
_GITHUB_API = "https://api.github.com/"
_METADATA_TIMEOUT = 60


class Cancelled(Exception):
    pass


class Display:
    def __init__(self, names):
        self.progress = None
        self.lock = threading.Lock()
        self.states = {}
        if sys.stderr.isatty():
            try:
                from rich.console import Console
                from rich.table import Column
                from rich.progress import (
                    Progress,
                    TextColumn,
                    BarColumn,
                    DownloadColumn,
                    TransferSpeedColumn,
                    TimeRemainingColumn,
                )
            except ImportError:
                print("Rich not installed; using plain logs.", file=sys.stderr)
            else:
                self.progress = Progress(
                    TextColumn("{task.description}"),
                    TextColumn(
                        "{task.fields[state]}", table_column=Column(max_width=38)
                    ),
                    BarColumn(),
                    DownloadColumn(),
                    TransferSpeedColumn(),
                    TimeRemainingColumn(),
                    console=Console(stderr=True),
                )
        self.tasks = {}
        if self.progress:
            for name in names:
                self.tasks[name] = self.progress.add_task(
                    name, total=None, state="waiting"
                )

    def update(self, name, state, completed=None, total=None, reset=False):
        with self.lock:
            if self.progress:
                task = self.tasks[name]
                if reset:
                    self.progress.reset(task, total=total, start=True)
                fields = {"state": state}
                if completed is not None:
                    fields["completed"] = completed
                self.progress.update(task, **fields)
            elif self.states.get(name) != state:
                print("[{}] {}".format(name, state), file=sys.stderr, flush=True)
            self.states[name] = state

    def warning(self, message):
        message = "WARNING: " + message
        with self.lock:
            if self.progress:
                self.progress.console.print(message, markup=False, highlight=False)
            else:
                print(message, file=sys.stderr, flush=True)


class Downloader:
    def __init__(self, directory, display):
        self.directory = Path(directory)
        self.display = display
        self.cancel = threading.Event()
        self.gh = shutil.which("gh")

    def check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled()

    def _run_request(self, command, *, progress=None, timeout=None, **options):
        self.check_cancel()
        deadline = time.monotonic() + timeout if timeout is not None else None
        # 临时文件保存 stderr，避免子进程因管道写满而阻塞。
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stderr=errors, **options)
            try:
                while process.poll() is None:
                    self.check_cancel()
                    if deadline is not None and time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, timeout)
                    if progress is not None:
                        progress()
                    self.cancel.wait(0.1)
                self.check_cancel()
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            if process.returncode == 0:
                return 0, ""
            errors.seek(0)
            message = errors.read().decode("utf-8", errors="replace").strip()
            return process.returncode, message

    def transfer(self, name, url, output, size=None, metadata=False):
        """Keep curl's proxy/TLS behavior; own retries so the UI shows each attempt."""
        for attempt in range(3):
            self.check_cancel()
            state = ("query " if metadata else "download ") + url
            if attempt:
                state = "retry {}/2: {}".format(attempt, state)
            self.display.update(name, state, completed=0, total=size, reset=True)
            command = [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "10",
                "--max-time",
                str(_METADATA_TIMEOUT) if metadata else "1800",
            ]
            if not metadata:
                command += ["--speed-limit", "1024", "--speed-time", "60"]
            command += ["--output", str(output), url]

            def update_progress():
                self.display.update(name, state, completed=output.stat().st_size)

            status, message = self._run_request(
                command, progress=None if metadata else update_progress
            )
            if status == 0:
                return
            # Retry transient transport errors, not HTTP 4xx or invalid content.
            if attempt == 2 or status not in (5, 6, 7, 18, 28, 52, 55, 56):
                raise RuntimeError("{}: {}".format(url, message or status))
            self.display.update(name, "retry pending: " + message)
            if self.cancel.wait(2):
                raise Cancelled()

    def metadata(self, name, url, as_json=True):
        endpoint = url.removeprefix(_GITHUB_API)
        if as_json and self.gh and endpoint != url:
            self.display.update(name, "gh api " + url, completed=0, reset=True)
            command = [self.gh, "api", "--hostname", "github.com", endpoint]
            try:
                with tempfile.TemporaryFile() as response:
                    status, _ = self._run_request(
                        command,
                        timeout=_METADATA_TIMEOUT,
                        stdin=subprocess.DEVNULL,
                        stdout=response,
                        env={
                            **os.environ,
                            "GH_PROMPT_DISABLED": "1",
                            "GH_NO_UPDATE_NOTIFIER": "1",
                        },
                    )
                    if status == 0:
                        response.seek(0)
                        return json.load(response)
            except subprocess.TimeoutExpired:
                reason = "请求超时"
            except OSError:
                reason = "无法执行 gh 或读取响应"
            except ValueError:
                reason = "JSON 响应解析失败"
            else:
                reason = f"退出码 {status}"
            self.display.warning(f"[{name}] gh api 查询失败（{reason}），回退到 curl")
        with tempfile.TemporaryDirectory(prefix="tool-metadata-") as directory:
            path = Path(directory) / "response"
            self.transfer(name, url, path, metadata=True)
            text = path.read_text()
        return json.loads(text) if as_json else text

    def digest(self, path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while True:
                self.check_cancel()
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    return digest.hexdigest()
                digest.update(chunk)

    def download(self, name, filename, url, expected, size=None):
        if not re.fullmatch("[0-9a-fA-F]{64}", expected):
            raise ValueError("missing or invalid SHA-256: " + filename)
        path = self.directory / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        self.display.update(name, "checking " + filename)
        if path.is_file() and self.digest(path) == expected.lower():
            self.display.update(
                name,
                "skip (sha256 matches)",
                completed=path.stat().st_size,
                total=path.stat().st_size,
                reset=True,
            )
            return filename
        fd, temporary = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=path.parent)
        os.close(fd)
        temporary = Path(temporary)
        try:
            self.transfer(name, url, temporary, size)
            self.display.update(
                name, "verifying " + filename, completed=temporary.stat().st_size
            )
            if self.digest(temporary) != expected.lower():
                raise ValueError("SHA-256 mismatch: " + filename)
            self.check_cancel()
            temporary.replace(path)
            self.display.update(
                name, "saved (sha256 verified)", completed=path.stat().st_size
            )
        finally:
            temporary.unlink(missing_ok=True)
        return filename

    def release(self, name, repo, tag="latest"):
        suffix = "latest" if tag == "latest" else "tags/" + tag
        return self.metadata(
            name, "https://api.github.com/repos/{}/releases/{}".format(repo, suffix)
        )

    def asset(self, name, release, pattern, filename=None):
        matches = [
            asset for asset in release["assets"] if re.fullmatch(pattern, asset["name"])
        ]
        if len(matches) != 1:
            raise ValueError("expected exactly one matching asset: " + pattern)
        asset = matches[0]
        digest = asset.get("digest") or ""
        if not digest.startswith("sha256:"):
            raise ValueError("asset lacks SHA-256: " + asset["name"])
        return self.download(
            name,
            filename or asset["name"],
            asset["browser_download_url"],
            digest[7:],
            asset.get("size"),
        )

    def github(self, name, repo, pattern, tag="latest", filename=None):
        filename = self.asset(name, self.release(name, repo, tag), pattern, filename)
        if name == "omp":
            (self.directory / "omp").chmod(0o755)
        return filename

    def _socat(self):
        # 该 release 未提供 digest，固定已核验的 ARM64 静态二进制的 SHA-256。
        url = "https://github.com/ernw/static-toolbox/releases/download/" + (
            "socat-v1.7.4.4/socat-1.7.4.4-aarch64"
        )
        filename = self.download(
            "socat",
            "socat",
            url,
            "758f023d9a27ae3b7f5f633ef41bed65b812af0dd86b4afede37925e405ddc3d",
            size=3114296,
        )
        (self.directory / filename).chmod(0o755)
        return filename

    def node(self):
        filename = "node-v24.21.0-linux-arm64.tar.xz"
        url = "https://nodejs.org/dist/v24.21.0/"
        text = self.metadata("node", url + "SHASUMS256.txt", as_json=False)
        matches = [
            line.split()[0]
            for line in text.splitlines()
            if len(line.split()) == 2 and line.split()[1] == filename
        ]
        if len(matches) != 1:
            raise ValueError("cannot obtain Node.js checksum")
        return self.download("node", filename, url + filename, matches[0])

    def fzf(self):
        release = self.release("fzf", "junegunn/fzf")
        tag = release["tag_name"]
        filename = self.asset(
            "fzf",
            release,
            re.escape("fzf-{}-linux_arm64.tar.gz".format(tag.lstrip("v"))),
        )
        for script in ("fzf-preview.sh", "fzf-tmux"):
            info = self.metadata(
                "fzf",
                "https://api.github.com/repos/junegunn/fzf/contents/bin/{}?ref={}".format(
                    script, tag
                ),
            )
            expected = hashlib.sha256(base64.b64decode(info["content"])).hexdigest()
            self.download(
                "fzf",
                "fzf-{}-support/{}".format(tag.lstrip("v"), script),
                "https://raw.githubusercontent.com/junegunn/fzf/{}/bin/{}".format(
                    tag, script
                ),
                expected,
            )
        return filename

    def bindfs(self):
        # Official releases are hosted here, not in GitHub release assets.
        base = "https://bindfs.org/downloads/"
        listing = self.metadata("bindfs", base, as_json=False)
        versions = re.findall(r"bindfs-([0-9]+\.[0-9]+\.[0-9]+)\.tar\.gz", listing)
        if not versions:
            raise ValueError("bindfs: no source releases found")
        version = max(versions, key=lambda value: tuple(map(int, value.split("."))))
        directory = "bindfs-" + version
        archive = self.directory / (directory + ".tar.gz")
        archive.parent.mkdir(parents=True, exist_ok=True)
        checksum = archive.with_name(archive.name + ".sha256")
        # Locally recorded digest detects cache changes, not upstream authenticity.
        if archive.is_file() and checksum.is_file():
            expected = checksum.read_text().strip()
            if (
                re.fullmatch(r"[0-9a-f]{64}", expected)
                and self.digest(archive) == expected
            ):
                size = archive.stat().st_size
                self.display.update(
                    "bindfs",
                    "skip (local sha256 matches)",
                    completed=size,
                    total=size,
                    reset=True,
                )
                return archive.name
        fd, temporary = tempfile.mkstemp(
            prefix=archive.name + ".tmp.", dir=archive.parent
        )
        os.close(fd)
        temporary = Path(temporary)
        try:
            # No upstream digest: validate the archive before recording its local hash.
            self.transfer("bindfs", base + archive.name, temporary)
            with tarfile.open(temporary, "r:gz") as source:
                members = source.getmembers()
                if directory + "/configure" not in [member.name for member in members]:
                    raise ValueError("bindfs: source archive lacks configure")
                # TarInfo strips the trailing slash from directory entries.
                if any(
                    not (
                        member.name.startswith(directory + "/")
                        or (member.name == directory and member.isdir())
                    )
                    or ".." in Path(member.name).parts
                    for member in members
                ):
                    raise ValueError("bindfs: unexpected archive paths")
            digest = self.digest(temporary)
            self.check_cancel()
            temporary.replace(archive)
            # Atomic sidecar publication; an interrupted/mismatched pair is downloaded again.
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=archive.parent,
                prefix=checksum.name + ".tmp.",
                delete=False,
            ) as stream:
                checksum_temp = Path(stream.name)
                try:
                    stream.write(digest + "\n")
                    stream.flush()
                    self.check_cancel()
                    checksum_temp.replace(checksum)
                finally:
                    checksum_temp.unlink(missing_ok=True)
            size = archive.stat().st_size
            self.display.update(
                "bindfs",
                "saved (local sha256 recorded)",
                completed=size,
                total=size,
                reset=True,
            )
        finally:
            temporary.unlink(missing_ok=True)
        return archive.name

    def tasks(self):
        specs = [
            ("neovim", "neovim/neovim", r"nvim-linux-arm64\.tar\.gz", "nightly", None),
            ("omp", "can1357/oh-my-pi", "omp-linux-arm64", "latest", "omp"),
            (
                "gh",
                "cli/cli",
                r"gh_[0-9]+\.[0-9]+\.[0-9]+_linux_arm64\.tar\.gz",
                "latest",
                "gh-linux-arm64.tar.gz",
            ),
            (
                "codex",
                "openai/codex",
                r"codex-package-aarch64-unknown-linux-musl\.tar\.gz",
                "latest",
                None,
            ),
            (
                "ripgrep",
                "BurntSushi/ripgrep",
                r"ripgrep-[0-9][^-]*-aarch64-unknown-linux-musl\.tar\.gz",
                "latest",
                None,
            ),
            (
                "fd",
                "sharkdp/fd",
                r"fd-v?[0-9][^-]*-aarch64-unknown-linux-musl\.tar\.gz",
                "latest",
                None,
            ),
            (
                "delta",
                "dandavison/delta",
                r"delta-[0-9][^-]*-aarch64-unknown-linux-gnu\.tar\.gz",
                "latest",
                None,
            ),
            (
                "tree-sitter",
                "tree-sitter/tree-sitter",
                r"tree-sitter-linux-arm64\.gz",
                TREE_SITTER_TAG,
                None,
            ),
            (
                "tmux",
                "tmux/tmux-builds",
                r"tmux-[0-9][^-]*-linux-arm64\.tar\.gz",
                "latest",
                None,
            ),
        ]
        tasks = {spec[0]: (lambda spec=spec: self.github(*spec)) for spec in specs}
        tasks["node"] = self.node
        tasks["fzf"] = self.fzf
        tasks["bindfs"] = self.bindfs
        tasks["socat"] = self._socat
        return tasks


def download(directory, jobs=8) -> tuple[int, list[str]]:
    """Return the exit status and the archive names resolved for this download."""
    if jobs < 1:
        raise ValueError("--jobs requires a positive integer")
    if not shutil.which("curl"):
        raise RuntimeError("curl is required")
    downloader = Downloader(directory, None)
    tasks = downloader.tasks()
    display = Display(tasks)
    downloader.display = display
    old_handlers = {}

    def interrupt(signum, frame):
        downloader.cancel.set()
        raise KeyboardInterrupt()

    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handlers[sig] = signal.signal(sig, interrupt)
    executor = ThreadPoolExecutor(max_workers=jobs)
    failed = False
    errors = []
    filenames = []
    interrupted = False
    futures = {}
    if display.progress:
        display.progress.start()
    try:
        if downloader.gh is None:
            display.warning("未找到 gh，GitHub API 查询回退到 curl")
        futures = {executor.submit(task): name for name, task in tasks.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                filenames.append(future.result())
            except Exception as exc:
                failed = True
                errors.append("[{}] {}".format(name, exc))
                display.update(name, "FAILED: " + str(exc))
    except KeyboardInterrupt:
        interrupted = True
        downloader.cancel.set()
        # Further interrupts must not interrupt child-process cleanup.
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        for future in futures:
            future.cancel()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        if display.progress:
            display.progress.stop()
            for message in errors:
                print(message, file=sys.stderr)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    return (130 if interrupted else int(failed)), filenames
