from pathlib import Path

from .contracts import canonical, content_hash, require, validate_runtime

PROMPT_DIR = Path(__file__).resolve().parent.parent / 'prompts'


def prompt_text(name):
    return (PROMPT_DIR / (name + '.txt')).read_text(encoding='utf-8').rstrip('\n')


def prompt_lock():
    return {p.name: content_hash(p.read_text(encoding='utf-8')) for p in sorted(PROMPT_DIR.glob('*.txt'))}


def auditor_prompt(runtime):
    return prompt_text('auditor').replace('{runtime_input_json}', canonical(validate_runtime(runtime)))


def guard_prompt(runtime):
    return prompt_text('guard').replace('{runtime_input_json}', canonical(validate_runtime(runtime)))


def solver_prompt(runtime, condition, memo=None):
    require(condition in tuple('ABCDEF'), 'unknown experiment condition')
    chunks = [prompt_text('solver_start'), 'ORIGINAL INPUT:\n' + canonical(validate_runtime(runtime))]
    if condition in 'CDEF': chunks.append(prompt_text('checklist'))
    if condition in 'DF' and memo is not None:
        chunks.append('UNVERIFIED INSPECTION MEMO:\n' + canonical(memo))
    if condition in 'BCDEF': chunks.append(prompt_text('abstention'))
    chunks.append(prompt_text('output'))
    return '\n\n'.join(chunks)
