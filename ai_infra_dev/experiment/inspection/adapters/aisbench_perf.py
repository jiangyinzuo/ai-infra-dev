"""Compact consecutive planned AISBench measurements into a container Bash loop."""

from collections.abc import Iterable, Iterator
from dataclasses import replace
from itertools import groupby

from ai_infra_dev.aisbench.plan import Stage, option_value

from ...command_display import format_invocation
from ..report import Command

Measurement = tuple[int, Stage, Command]


def _template(stage: Stage, command: Command, preview: bool) -> str | None:
    argv = command.argv
    if (stage.batch_size is None or option_value(stage.args, '--mode', '-m') != 'perf'
            or len(argv) < 4 or argv[-3] != '--work-dir' or argv[-2].rsplit('/', 1)[-1] != stage.id):
        return None
    # Identify variable slots in the native argv, then quote each literal word once. The
    # resulting shell text is used verbatim, never parsed back into arguments.
    words = [format_invocation(argv[:1], command.environment, preview=preview)]
    words.extend(format_invocation([word], preview=preview) for word in argv[1:])
    for flag, value, variable in (('--batch-size', stage.batch_size, 'batch_size'),
                                  ('--num-prompts', stage.num_prompts, 'num_prompts')):
        if value is None:
            continue
        positions = [i for i, arg in enumerate(argv[:-3]) if arg.partition('=')[0] == flag]
        if len(positions) != 1:
            return None
        i = positions[0]
        if argv[i] == flag:
            i += 1
            prefix = ''
        else:
            prefix = flag + '='
        if argv[i] != prefix + str(value):
            return None
        words[i] = f'{prefix}"${variable}"'
    suffix = f'{stage.batch_size:02}'
    if not stage.id.endswith('-c' + suffix):
        return None
    words[-2] = format_invocation([argv[-2][:-len(suffix)]], preview=preview) + '"$directory_batch"'
    return ' '.join(words)


def compact_perf(measurements: Iterable[Measurement], *, preview: bool) -> Iterator[Command]:
    """Fold only adjacent steps with identical static argv, target, and report metadata."""
    def signature(indexed: tuple[int, Measurement]) -> tuple[int, str, Command] | None:
        index, (step, stage, command) = indexed
        body = _template(stage, command, preview)
        if body is None:
            return None
        shared_facts = {k: v for k, v in command.facts.items() if k != '步骤'}
        # Compare the complete remaining Command, including environment and local config.
        return step - index, body, replace(command, argv=(), component='', facts=shared_facts)

    for signature_key, entries in groupby(enumerate(measurements), key=signature):
        rows = [row for _, row in entries]
        if signature_key is None or len(rows) == 1:
            yield from (command for _, _, command in rows)
            continue
        _, body, shared = signature_key
        label = f'step {rows[0][0]}–{rows[-1][0]}'
        first = rows[0][2]
        stages = [stage for _, stage, _ in rows]
        lines = [f'# {label}', '(', 'set -e']
        if any(s.num_prompts not in (None, s.batch_size) for s in stages):
            pairs = ' '.join(f'{s.batch_size}:{s.num_prompts}' for s in stages)
            lines.extend((f'for pair in {pairs}; do', '  batch_size=${pair%:*}', '  num_prompts=${pair#*:}'))
        else:
            batches = ' '.join(str(s.batch_size) for s in stages)
            lines.append(f'for batch_size in {batches}; do')
            if stages[0].num_prompts is not None:
                lines.append('  num_prompts=$batch_size')
        lines.extend(("  printf -v directory_batch '%02d' \"$batch_size\"", '  ' + body, 'done', ')'))
        family = stages[0].id.rsplit('-c', 1)[0]
        yield replace(first, component=f'AISBench {family} · {label}', bash='\n'.join(lines),
                      facts={'步骤': label, **shared.facts})
