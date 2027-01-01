"""Read native AISBench artifacts and prepare a GPQA resume snapshot."""

import csv
import hashlib
import io
import json
import math
import shlex
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ai_infra_dev.aisbench import integrity
from ai_infra_dev.aisbench.config_files import config_files
from ai_infra_dev.aisbench.plan import Stage
from ai_infra_dev.experiment.records import launch_services
from ai_infra_dev.experiment.yaml_compat import safe_load

_ARCHIVE = "aisbench-results.tar.gz"
_GPQA = "GPQA_diamond"
_CHOICES = "ABCD"


@dataclass
class Accuracy:
    model: str
    predictions: dict[int, dict] = field(default_factory=dict)
    score: dict | None = None
    max_out_len: int | None = None
    dropped_premature_ids: list[int] = field(default_factory=list)

    def report(self, expected: int, *, require_details: bool = True) -> dict:
        successful = {i for i, row in self.predictions.items() if row["success"] is True}
        failed = len(self.predictions) - len(successful)
        score = self.score or {}
        accuracy = score.get("accuracy")
        details = score.get("details")
        details_ok = (not require_details and details is None) or (isinstance(details, (list, dict)) and len(details) == expected)
        scored = (type(accuracy) in (int, float) and math.isfinite(accuracy) and 0 <= accuracy <= 100
                  and details_ok and not score.get("error"))
        complete = successful == set(range(expected)) and not failed and scored
        return {"expected": expected, "successful": len(successful), "failed": failed,
                "scored": scored, "complete": complete, "accuracy_percent": accuracy if complete else None}


def _prediction_rows(file, path: str, run: Accuracy) -> None:
    failure_file = PurePosixPath(path).name == f"{_GPQA}_failed.jsonl"
    for line in file:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if not line.endswith(b"\n"):
                # An interrupted inferencer can leave one unfinished last line.
                break
            raise
        if row.get("data_abbr") != _GPQA:
            continue
        # AISBench's final failure summaries omit the status stored in the temporary rows.
        if failure_file:
            row.setdefault("success", False)
        index, success = row.get("id"), row.get("success")
        if type(index) is not int or index < 0 or type(success) is not bool:
            raise ValueError(f"{path}: 无效的 GPQA 题号或请求状态")
        previous = run.predictions.get(index)
        if previous is None or (success and not previous["success"]):
            run.predictions[index] = row
        elif success and row != previous:
            raise ValueError(f"{path}: GPQA 题目 {index} 有不同的成功预测")


@dataclass
class _NativeScores:
    # None identifies a prediction file for which no evaluator result was found.
    datasets: dict[str, dict | None] = field(default_factory=dict)
    gpqa_expected: int | None = None

    @property
    def gpqa(self) -> bool:
        if len(self.datasets) != 1:
            return False
        key, metrics = next(iter(self.datasets.items()))
        return key.rsplit("/", 1)[1] == _GPQA and (not metrics or "accuracy" in metrics)

    def add_temporary(self, model: str, open_file) -> None:
        with open_file() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue  # A live shard may still be writing its first row.
                if isinstance(row, dict) and isinstance(dataset := row.get("data_abbr"), str) and dataset:
                    self.datasets.setdefault(f"{model}/{dataset}", None)
                    return  # Each shard belongs to one model/dataset task.

    def add(self, kind: str, model: str, filename: str, open_file, *, live=False) -> None:
        path = PurePosixPath(filename)
        if kind == "predictions" and path.suffix in {".json", ".jsonl"}:
            self.datasets.setdefault(f"{model}/{path.stem.removesuffix('_failed')}", None)
        elif kind == "results" and path.suffix == ".json":
            key = f"{model}/{path.stem}"
            if self.datasets.get(key) is not None:
                raise ValueError(f"{key} 有多份原生评分")
            with open_file() as stream:
                try:
                    result = json.load(stream)
                except json.JSONDecodeError:
                    if not live:
                        raise
                    self.datasets.setdefault(key, None)
                    return
            metrics = {}
            if isinstance(result, dict) and not result.get("error"):
                metrics = {metric: value for metric, value in result.items()
                           if metric != "details" and type(value) in (int, float) and math.isfinite(value)}
                if path.stem == _GPQA and "accuracy" in metrics and isinstance(details := result.get("details"), (list, dict)):
                    self.gpqa_expected = len(details) or None
            self.datasets[key] = metrics

    def report(self) -> dict:
        scored = bool(self.datasets) and all(self.datasets.values())
        return {"scores": {key: metrics or {} for key, metrics in self.datasets.items()}, "scored": scored, "complete": scored}


def native_accuracy(path: Path, *, stage: str | None = None, group: str | None = None) -> tuple[bool, dict]:
    """Identify GPQA and read native scores in one run directory or archived stage."""
    scores = _NativeScores()
    if path.is_dir():
        for kind in ("predictions", "results"):
            for file in path.glob(f"{kind}/*/*.json*"):
                if file.is_file():
                    scores.add(kind, file.parent.name, file.name, lambda path=file: path.open("rb"), live=True)
        for file in path.glob("predictions/*/tmp/tmp_*.jsonl"):
            scores.add_temporary(file.parent.parent.name, lambda path=file: path.open("rb"))
    else:
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if (not member.isfile() or len(parts) not in (7, 8) or parts[2] != stage
                        or (group is not None and parts[1] != group)):
                    continue
                kind, model, *files = parts[4:]
                if len(files) == 1:
                    scores.add(kind, model, files[0], lambda: archive.extractfile(member))
                elif kind == "predictions" and files[0] == "tmp" and files[1].endswith(".jsonl"):
                    scores.add_temporary(model, lambda: archive.extractfile(member))
    if not scores.datasets:
        return False, {}
    if scores.gpqa:
        metrics = next(iter(scores.datasets.values())) or {}
        return True, {"expected": scores.gpqa_expected, "accuracy_percent": metrics.get("accuracy")}
    return False, scores.report()


def read_artifacts(path: Path, selected: dict[str, Stage]) -> tuple[dict[str, Accuracy], dict[str, dict], dict[str, dict]]:
    """Read only the selected stages, keeping each model's native scores within its stage."""
    gpqa = {}
    gpqa_runs = {}
    gpqa_configs: dict[tuple[str, str], tuple[str, int]] = {}
    native_scores = {label: _NativeScores() for label, stage in selected.items() if stage.kind == "accuracy" and not stage.gpqa_dataset}
    perf_json = {}
    perf_csv = set()
    with tarfile.open(path, "r|*") as archive:
        for item in archive:
            parts = PurePosixPath(item.name).parts
            if not item.isfile() or len(parts) not in (6, 7, 8):
                continue
            label, run_id, kind = parts[2:5]
            if (stage := selected.get(label)) is None:
                continue
            if len(parts) == 6:
                if stage.kind == "accuracy" and stage.gpqa_dataset and kind == "configs" and parts[5].endswith(".py"):
                    prev = gpqa_configs.get((label, run_id))
                    if prev is None or parts[5] > prev[0]:
                        with archive.extractfile(item) as stream:
                            limit = integrity.extract_max_out_len(stream.read())
                        if limit is not None:
                            gpqa_configs[(label, run_id)] = (parts[5], limit)
                continue
            model, *filename = parts[5:]
            file = filename[-1]
            if stage.kind == "perf" and kind == "performances" and len(filename) == 1:
                if file.endswith(".csv"):
                    perf_csv.add(parts[:-1] + (file.removesuffix(".csv"),))
                elif file.endswith(".json"):
                    with archive.extractfile(item) as stream:
                        perf_json[parts[:-1] + (file.removesuffix(".json"),)] = json.load(stream)
            if stage.kind != "accuracy":
                continue
            if not stage.gpqa_dataset:
                if len(filename) == 1:
                    native_scores[label].add(kind, model, file, lambda member=item: archive.extractfile(member))
                continue
            predictions = kind == "predictions" and (filename in ([_GPQA + ".jsonl"], [_GPQA + "_failed.jsonl"])
                                                      or (filename[0] == "tmp" and file.endswith(".jsonl")))
            score = kind == "results" and filename == [_GPQA + ".json"]
            if predictions or score:
                if not (model and model not in {".", ".."} and "/" not in model):
                    raise ValueError(f"{path}: 无效的 AISBench 模型目录")
                if gpqa_runs.setdefault(label, (run_id, model)) != (run_id, model):
                    raise ValueError(f"{path}: {label} 有多个 GPQA 结果目录")
                run = gpqa.setdefault(label, Accuracy(model))
                with archive.extractfile(item) as stream:
                    if predictions:
                        _prediction_rows(stream, item.name, run)
                    else:
                        run.score = json.load(stream)
    for label, (run_id, _model) in gpqa_runs.items():
        if (config_entry := gpqa_configs.get((label, run_id))) is not None:
            gpqa[label].max_out_len = config_entry[1]
    performance = {}
    for member in perf_json.keys() & perf_csv:
        stage, metrics = member[2], perf_json[member]
        if stage in performance:
            raise ValueError(f"{path}: {stage} 有多份原生性能汇总")
        performance[stage] = metrics
    return gpqa, performance, {label: scores.report() for label, scores in native_scores.items()}


def _render_gpqa_prompt(question: str, options: list[str]) -> str:
    # AISBench's PromptTemplate replaces {question} and then {A}..{D} sequentially,
    # so literal tokens like \vec{A} in a question stem expand into the option text.
    rendered = "{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}".replace("{question}", question)
    for letter, value in zip(_CHOICES, options):
        rendered = rendered.replace(f"{{{letter}}}", value)
    return rendered


def gpqa_questions(content: bytes) -> list[tuple[str, str]]:
    questions = []
    for row in csv.reader(io.StringIO(content.decode("utf-8"), newline="")):
        if len(row) < 12:
            raise ValueError("GPQA CSV 列数不足")
        if row[7] == "Question":
            continue
        answers = row[8:12]
        # Follow the native GPQADataset rotation, which starts at row 1.
        offset = (len(questions) + 1) % 4
        options = answers[offset:] + answers[:offset]
        prompt = _render_gpqa_prompt(row[7], options)
        questions.append((prompt, _CHOICES[options.index(answers[0])]))
    if not questions:
        raise ValueError("GPQA CSV 没有题目")
    return questions


def _prediction_args(argv):
    # Full GPQA reuse already checks the model, Python config and dataset. Reporting options do not change predictions.
    tokens = iter(argv)
    result = []
    for token in tokens:
        if token in ("-m", "--mode"):
            mode = next(tokens, None)
            if mode != "all":
                result.extend(("--mode", mode))
        elif token not in {"--mode=all", "-m=all", "-mall", "--dump-eval-details"}:
            result.append(token)
    return result


def native_config_digest(config_file: Path) -> str:
    """Identify a native config and its recursive local bases across runtime directories."""
    digest = hashlib.sha256()
    for source in config_files(config_file):
        with source.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


def check_resume_config(previous: Path, stage: Stage, config_file: Path, scenarios: dict[str, Path | bytes],
                        model: dict[str, str]) -> str | None:
    checkpoint = previous / stage.input_file
    recorded = json.loads(checkpoint.read_bytes()) if checkpoint.is_file() else None
    if recorded is not None and (old_config := recorded.get("native_config_sha256")) is not None:
        if old_config != native_config_digest(config_file):
            raise ValueError("续跑要求 AISBench 精度配置及其 _base_ 一致")
    elif (previous / f"{stage.id}{config_file.suffix}").read_bytes() != config_file.read_bytes():
        raise ValueError("续跑要求 AISBench 精度配置一致")
    for role, scenario in scenarios.items():
        saved = (previous / f"{role}.yaml").read_bytes()
        current = scenario.read_bytes() if isinstance(scenario, Path) else scenario
        # 配置由 Pkl 生成后，格式和字段顺序可以不同，但值及其类型必须相同。
        if saved != current and json.dumps(safe_load(saved), sort_keys=True) != json.dumps(safe_load(current), sort_keys=True):
            raise ValueError(f"续跑要求部署配置一致：{role}.yaml")
    previous_args = ()  # Legacy runs used the fixed --mode all --dump-eval-details command.
    if recorded is not None:
        previous_args = recorded.get("aisbench_args", ())
        old_model, digest = recorded["model"], recorded["dataset_sha256"]
    else:
        # 旧归档从原始 AISBench 命令和服务启动参数恢复模型路径。
        with (previous / f"{stage.id}.log").open(encoding="utf-8") as log:
            command = shlex.split(log.readline())
        old_model = {key: command[command.index(flag) + 1]
                     for key, flag in (("served", "--model-name"), ("tokenizer", "--path"))}
        launch = launch_services(previous)
        for role in scenarios:
            command = launch[role]["command"]
            old_model[role] = command[command.index("serve") + 1]
        digest = None
    if _prediction_args(previous_args) != _prediction_args(stage.args):
        raise ValueError("续跑要求影响预测的 AISBench 命令行参数一致")
    for key, value in model.items():
        if value != old_model[key]:
            raise ValueError(f"续跑要求模型和 tokenizer 一致，{key}：归档 {old_model[key]}，当前 {value}")
    return digest


def resume_predictions(previous: Path, stage: Stage, config_file: Path, scenarios: dict[str, Path | bytes], model: dict[str, str],
                       commits: list[str | None], dataset_sha256: str, questions: list[tuple[str, str]], *,
                       core_commits: list[str | None]) -> Accuracy:
    digest = check_resume_config(previous, stage, config_file, scenarios, model)
    launch = launch_services(previous)
    old = [launch[role]["commit"] for role in scenarios]
    if not all(old) or old != commits:
        raise ValueError(f"续跑要求 P/D 工作树提交一致：归档 {old}，当前 {commits}")
    old_core = [launch[role].get("core_commit") for role in scenarios]
    if old_core != core_commits:
        raise ValueError(f"续跑要求 P/D 的 Core 工作树提交一致：归档 {old_core}，当前 {core_commits}")
    if digest is not None and digest != dataset_sha256:
        raise ValueError(f"续跑要求 GPQA 数据集一致：归档 SHA256 {digest}，当前 {dataset_sha256}")
    gpqa, _, _ = read_artifacts(previous / _ARCHIVE, {stage.id: stage})
    if (run := gpqa.get(stage.id)) is None:
        raise ValueError(f"{previous}: 未找到 GPQA 预测")
    was_complete = run.report(len(questions), require_details=False)["complete"]
    run.predictions = {i: row for i, row in run.predictions.items() if row["success"]}
    if not run.predictions:
        raise ValueError(f"{previous}: 未找到成功的 GPQA 预测")
    uuids = set()
    for index, row in run.predictions.items():
        uuid = row.get("uuid")
        prompt = row.get("origin_prompt")
        if (not isinstance(uuid, str) or not uuid or uuid in uuids or index >= len(questions)
                or not isinstance(row.get("prediction"), str)
                or not isinstance(prompt, list) or len(prompt) != 1 or not isinstance(prompt[0], dict)
                or not isinstance(prompt[0].get("prompt"), str)
                or not prompt[0]["prompt"].endswith(questions[index][0]) or row.get("gold") != questions[index][1]):
            raise ValueError(f"GPQA 已保存的题目 {index} 无法与当前数据匹配")
        uuids.add(uuid)
    if not was_complete and run.max_out_len is not None:
        summary = integrity.summarize(
            {i: row["prediction"] for i, row in run.predictions.items()},
            output_tokens={i: row["output_tokens"] for i, row in run.predictions.items()
                           if type(row.get("output_tokens")) is int},
            max_out_len=run.max_out_len,
        )
        dropped = [i for i in summary["anomalous_ids"].get("truncated_think_premature", ()) if i in run.predictions]
        if dropped:
            for index in dropped:
                run.predictions.pop(index)
            run.dropped_premature_ids = dropped
            if not run.predictions:
                raise ValueError(f"{previous}: 剔除提前截断的异常预测 {dropped} 后没有可复用的 GPQA 预测")
    return run
