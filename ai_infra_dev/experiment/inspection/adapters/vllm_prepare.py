"""Describe native vLLM-Ascend preparation from deployment inputs and recorded commands."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...orchestration.freeze_sources import WORKSPACE
from ...remote_process import checkout_path, expand_home
from ..context import Context
from ..report import Command, Report, ScriptReference

_EXPERIMENT = Path('ai_infra_dev/experiment')
_RUNTIME = _EXPERIMENT / 'vllm_ascend/runtime_prepare.py'
_CHECK = _RUNTIME.with_name('runtime_check.py')
_FREEZE = _EXPERIMENT / 'orchestration/freeze_sources.py'
_WORKTREE = '''src=$1; dst=$2; rev=$3
if [[ $4 == vllm ]] && [[ $(git -c "safe.directory=$src" -C "$src" rev-parse HEAD 2>/dev/null || :) != "$rev" ]]; then
    src="$(dirname -- "$src")/vllm-$rev"
fi
if [[ -e "$dst/.git" ]]; then
    test "$(git -c "safe.directory=$dst" -C "$dst" rev-parse HEAD)" = "$rev"
else
    mkdir -p -- "$(dirname -- "$dst")"
    export GIT_LFS_SKIP_SMUDGE=1 GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=
    git -c "safe.directory=$src" -C "$src" -c core.hooksPath=/dev/null -c submodule.recurse=false -c worktree.useRelativePaths=false worktree add --detach -- "$dst" "$rev"
fi'''
_INSTALL = '''python=$1; shift
export XDG_CONFIG_HOME=$(mktemp -d) PIP_NO_INDEX=1 VLLM_TARGET_DEVICE=empty COMPILE_CUSTOM_KERNELS=0
trap 'rm -rf -- "$XDG_CONFIG_HOME"' EXIT
mkdir -p -- "$XDG_CONFIG_HOME/git"
args=()
for project do
    git config --file "$XDG_CONFIG_HOME/git/config" --add safe.directory "$project"
    args+=(-e "$project")
done
"$python" -m pip install --no-deps --no-build-isolation "${args[@]}"'''


@dataclass
class _Preparation:
    ctx: Context
    report: Report
    group: str
    role: str
    host: str
    container: str
    environment: dict[str, str]

    def step(self, label: str, argv: Sequence[str] = (), *, reference: ScriptReference | None = None,
             status: str = '手动准备计划', cwd: str | None = None, facts: dict[str, Any] | None = None,
             recorded: bool = False, environment: dict[str, str] | None = None) -> None:
        details = dict(facts or {})
        setup = self.ctx.config.get('setup')
        if setup:
            if reference or recorded:
                details['容器准备命令'] = setup
            else:
                argv = ['bash', '-ec', setup + '\nexec "$@"', 'prepare', *argv]
        self.report.add_command(Command(phase='preparation', component=f'{self.role} · {label}', group=self.group,
                                        argv=argv, reference=reference, host=self.host, container=self.container,
                                        environment=self.environment if environment is None else environment,
                                        cwd=cwd, status=status, facts=details))

    def source_step(self, label: str, path: Path, arguments: list[str], *, symbol: str = '',
                    interpreter: str = 'python3', status: str = '手动准备计划', **facts: str) -> None:
        reference = self.ctx.script_reference(path, symbol, arguments)
        self.step(label, reference=reference, status=status, facts={'容器解释器': interpreter, **facts})

    def worktree(self, label: str, source: Path, target: Path, revision: str, package: str,
                 native_dir: str | None = None) -> None:
        self.step(f'固定 {label} 工作树', ['bash', '-ec', _WORKTREE, 'worktree', str(source), str(target),
                                    revision, package], facts={'提交': revision, '输入': str(source)})
        package_source = Path(native_dir) / revision / package if native_dir else source / package
        if package_source == target / package:
            return
        facts = {'提交': revision, '要求': '原生产物须与源码提交、Python ABI 和目标 NPU 匹配'}
        if native_dir:
            facts['预制库'] = '该提交目录须包含 libcust_opapi.so 和 vllm_ascend_C*.so'
        elif package == 'vllm':
            facts['来源选择'] = f'{source} 的 HEAD 与提交不符时，使用 {source.parent / ("vllm-" + revision) / package}'
        self.source_step(f'复制 {label} 原生产物', _FREEZE, [str(package_source), str(target / package)],
                         symbol='_copy_native', **facts)

    def native(self, checkout: Path, revision: str, python: str, commands: list[dict[str, Any]]) -> None:
        self.source_step('复用镜像 ACLNN 库', _RUNTIME, [str(checkout), revision, str(checkout / 'vllm_ascend')],
                         symbol='_reuse_image_vendor', status='冻结工作树缺少 libcust_opapi.so 时执行')
        if commands:
            for record in commands:
                self.step('构建 Ascend 扩展', record['argv'], cwd=record['cwd'], recorded=True,
                          environment=record.get('environment', record.get('env')),
                          status='prepare 日志已记录调用')
        else:
            self.source_step('构建 Ascend 扩展', _RUNTIME, [python, str(checkout)], symbol='_build_extension',
                             status='冻结工作树缺少 ACLNN 库或 Ascend 扩展时执行',
                             输入='SOC_VERSION、ASCEND_HOME_PATH、torch_npu、pybind11 和离线 CMake 依赖')


def add_preparation(ctx: Context, report: Report, group: str, role: str, entry: dict[str, Any],
                    sample: dict[str, Any], ascend: str | None, core: str | None,
                    revision: str | None, core_revision: str | None) -> None:
    node = ctx.config[role]
    prep = _Preparation(ctx, report, group, role, entry.get('host', node['host']),
                        entry.get('container', node['container']), {**(entry.get('env') or {}),
                                                                  'ASCEND_RT_VISIBLE_DEVICES': ''})
    model_args = ['--model-only']
    if ctx.config.get('tiny_random') is not None and ctx.config.get('tiny_random') is not False:
        model_args.append('--tiny-model')
    prep.source_step('检查模型配置与权重', _RUNTIME, [*model_args, entry['model']])
    worktree = entry.get('worktree') or entry.get('cwd')
    python = entry.get('python')
    if not worktree and not ascend and not python:
        prep.step('检查镜像中的 vLLM 与 Ascend 插件', ['bash', '-ec', 'command -v vllm && python3 -m pip show vllm vllm-ascend'])
        return
    if not worktree or not python:
        report.facts[f'{group}/{role} 源码准备'] = '缺少服务工作目录或解释器路径，需提供对应的源码快照与 runtime。'
        return

    checkout = Path(worktree)
    python = str(python)
    home = ctx.home(role)
    source = checkout_path(home) / WORKSPACE
    revision = entry.get('commit') or revision or '<vLLM-Ascend 提交>'
    native_dir = expand_home(node['native_artifacts_dir'], home) if node.get('native_artifacts_dir') else None
    prep.worktree('vLLM-Ascend', source / (ascend or checkout.name), checkout, revision, 'vllm_ascend', native_dir)
    core_path = Path(entry['core']) if entry.get('core') else None
    core_label = '复用容器镜像内安装'
    core_revision = entry.get('core_commit') or core_revision or '<vLLM Core 提交>'
    if core_path:
        prep.worktree('vLLM Core', source / (core or core_path.name), core_path, core_revision, 'vllm')
        core_label = str(core_path)
    elif core or entry.get('core_commit'):
        core_label = '归档缺少 Core 工作目录'
        report.facts[f'{group}/{role} Core 源码'] = '归档引用独立 Core 提交，但缺少其工作目录。复现前需补充对应的 Core 可编辑安装。'

    prep.step('创建隔离 Python 环境', ['python3', '-m', 'venv', '--system-site-packages', str(Path(python).parent.parent)],
              facts={'解释器': python, 'vLLM Core': core_label})
    symbols = ctx.config.get('required_op_symbols') or []
    commands = sample.get('native_build_commands') or []
    if symbols or commands:
        prep.native(checkout, revision, python, commands)
    editable = [str(checkout), *([str(core_path)] if core_path else [])]
    prep.step('离线 editable 安装', ['bash', '-ec', _INSTALL, 'pip', python, *editable])
    check_args = [str(checkout), revision, str(core_path or ''), core_revision if core_path else '', *symbols]
    prep.source_step('核验提交、导入路径与算子符号', _CHECK, check_args, interpreter=python)
