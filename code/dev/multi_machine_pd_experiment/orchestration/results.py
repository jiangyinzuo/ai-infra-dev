"""Read native AISBench artifacts and prepare a GPQA resume snapshot."""

import csv
import io
import json
import math
import shlex
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import yaml

_ARCHIVE = "aisbench-results.tar.gz"
_GPQA = "GPQA_diamond"
_CHOICES = "ABCD"


@dataclass
class Accuracy:
    model: str
    predictions: dict[int, dict] = field(default_factory=dict)
    score: dict | None = None

    def report(self, expected: int) -> dict:
        successful = {i for i, row in self.predictions.items() if row["success"] is True}
        failed = len(self.predictions) - len(successful)
        score = self.score or {}
        accuracy = score.get("accuracy")
        details = score.get("details")
        scored = (type(accuracy) in (int, float) and math.isfinite(accuracy) and 0 <= accuracy <= 100
                  and isinstance(details, (list, dict)) and len(details) == expected and not score.get("error"))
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


def read_artifacts(path: Path) -> tuple[Accuracy | None, dict[str, dict]]:
    accuracy = {}
    perf_json = {}
    perf_csv = set()
    with tarfile.open(path, "r|*") as archive:
        for item in archive:
            parts = PurePosixPath(item.name).parts
            if not item.isfile() or len(parts) not in (7, 8):
                continue
            stage, run_id, kind, model, *filename = parts[2:]
            file = filename[-1]
            if stage.startswith("perf-c") and kind == "performances" and len(filename) == 1:
                if file.endswith(".csv"):
                    perf_csv.add(parts[:-1] + (file.removesuffix(".csv"),))
                elif file.endswith(".json"):
                    with archive.extractfile(item) as stream:
                        perf_json[parts[:-1] + (file.removesuffix(".json"),)] = json.load(stream)
            if stage != "accuracy":
                continue
            predictions = kind == "predictions" and (filename in ([_GPQA + ".jsonl"], [_GPQA + "_failed.jsonl"])
                                                      or (filename[0] == "tmp" and file.endswith(".jsonl")))
            score = kind == "results" and filename == [_GPQA + ".json"]
            if predictions or score:
                if not (model and model not in {".", ".."} and "/" not in model):
                    raise ValueError(f"{path}: 无效的 AISBench 模型目录")
                run = accuracy.setdefault((run_id, model), Accuracy(model))
                with archive.extractfile(item) as stream:
                    if predictions:
                        _prediction_rows(stream, item.name, run)
                    else:
                        run.score = json.load(stream)
    if len(accuracy) > 1:
        raise ValueError(f"{path}: 有多个 GPQA 结果目录")
    performance = {}
    for member in perf_json.keys() & perf_csv:
        stage, metrics = member[2], perf_json[member]
        if stage in performance:
            raise ValueError(f"{path}: {stage} 有多份原生性能汇总")
        performance[stage] = metrics
    return next(iter(accuracy.values()), None), performance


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
        prompt = row[7] + "\n\n" + "\n".join(f"{letter}) {value}" for letter, value in zip(_CHOICES, options))
        questions.append((prompt, _CHOICES[options.index(answers[0])]))
    if not questions:
        raise ValueError("GPQA CSV 没有题目")
    return questions


def check_resume_config(previous: Path, config_file: Path, scenarios: dict[str, Path | bytes], model: dict[str, str]) -> str | None:
    if (previous / "accuracy.py").read_bytes() != config_file.read_bytes():
        raise ValueError("续跑要求 AISBench 精度配置一致")
    for role, scenario in scenarios.items():
        saved = (previous / f"{role}.yaml").read_bytes()
        current = scenario.read_bytes() if isinstance(scenario, Path) else scenario
        # 配置由 Pkl 生成后，格式和字段顺序可以不同，但值及其类型必须相同。
        if saved != current and json.dumps(yaml.safe_load(saved), sort_keys=True) != json.dumps(yaml.safe_load(current), sort_keys=True):
            raise ValueError(f"续跑要求部署配置一致：{role}.yaml")
    checkpoint = previous / "gpqa-input.json"
    if checkpoint.is_file():
        recorded = json.loads(checkpoint.read_bytes())
        old_model, digest = recorded["model"], recorded["dataset_sha256"]
    else:
        # 旧归档从原始 AISBench 命令和服务启动参数恢复模型路径。
        with (previous / "accuracy.log").open(encoding="utf-8") as log:
            command = shlex.split(log.readline())
        old_model = {key: command[command.index(flag) + 1]
                     for key, flag in (("served", "--model-name"), ("tokenizer", "--path"))}
        launch = json.loads((previous / "launch.json").read_bytes())
        for role, entry in zip(("prefill", "decode"), launch):
            command = entry["command"]
            old_model[role] = command[command.index("serve") + 1]
        digest = None
    for key, value in model.items():
        if value != old_model[key]:
            raise ValueError(f"续跑要求模型和 tokenizer 一致，{key}：归档 {old_model[key]}，当前 {value}")
    return digest


def resume_predictions(previous: Path, config_file: Path, scenarios: dict[str, Path | bytes], model: dict[str, str],
                       commits: list[str | None], dataset_sha256: str, questions: list[tuple[str, str]], *,
                       core_commits: list[str | None]) -> Accuracy:
    digest = check_resume_config(previous, config_file, scenarios, model)
    launch = json.loads((previous / "launch.json").read_bytes())[:2]
    old = [entry["commit"] for entry in launch]
    if len(old) != 2 or not all(old) or old != commits:
        raise ValueError(f"续跑要求 P/D 工作树提交一致：归档 {old}，当前 {commits}")
    old_core = [entry.get("core_commit") for entry in launch]
    if old_core != core_commits:
        raise ValueError(f"续跑要求 P/D 的 Core 工作树提交一致：归档 {old_core}，当前 {core_commits}")
    if digest is not None and digest != dataset_sha256:
        raise ValueError(f"续跑要求 GPQA 数据集一致：归档 SHA256 {digest}，当前 {dataset_sha256}")
    run, _ = read_artifacts(previous / _ARCHIVE)
    if run is None:
        raise ValueError(f"{previous}: 未找到 GPQA 预测")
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
    return run
