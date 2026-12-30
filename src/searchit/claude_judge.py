import re
import shutil
import subprocess

from searchit.judge import parse_label


def build_message(prompt, pairs):
    if "{pairs}" in prompt:
        return prompt.replace("{pairs}", pairs)
    rules, form = prompt.split("Now rate this pair.")[0], prompt.split("{description}")[1]
    return (rules + "Rate every pair below, each on its own. Print one line of JSON per pair and nothing else. "
            + 'Start each line with the id of the pair, as in {"id": "p00000", and then continue as described here.\n'
            + form + "\nThe pairs:\n" + pairs)


def read_answers(reply, ids):
    answers = {}
    for line in reply.splitlines():
        found = re.search(r'"id"\s*:\s*"(\w+)"', line)
        if found and found.group(1) in ids and parse_label(line) is not None:
            answers[found.group(1)] = line
    return answers


def ask_claude(message, model, effort, folder):
    command = [shutil.which("claude"), "-p", "--tools", "", "--strict-mcp-config", "--safe-mode",
               "--model", model, "--effort", effort]
    done = subprocess.run(
        command, input=message, cwd=folder, capture_output=True, text=True, encoding="utf-8", check=False
    )
    if done.returncode:
        raise SystemExit(f"claude stopped: {done.stdout[-500:]} {done.stderr[-500:]}\nSaved answers are kept; run again to continue.")
    return done.stdout
