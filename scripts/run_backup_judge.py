import json
import re
import shutil
import subprocess

from searchit.dense import ROOT
from searchit.judge import parse_label

MODEL = "claude-sonnet-5-6"
BACKUP = ROOT.parent / "searchit-judge-backup"
OUT = ROOT / "data" / "judge" / "answers_backup.jsonl"
MARKER = "Now rate this pair."


def backup_input(prompt, pairs):
    return (prompt.split(MARKER)[0]
            + "Rate every pair below, each on its own. Print one line of JSON per pair and nothing else. "
            + 'Start each line with the id of the pair, as in {"id": "p00000", and then continue as described here.\n'
            + prompt.split("{description}")[1] + "\nThe pairs:\n" + pairs)


def main():
    shutil.copy(ROOT / "configs" / "judge_prompt.txt", BACKUP / "guidelines.txt")
    prompt = (BACKUP / "guidelines.txt").read_text(encoding="utf-8")
    pairs = (BACKUP / "blind_practice.jsonl").read_text(encoding="utf-8")
    command = [shutil.which("claude"), "-p", "--tools", "", "--strict-mcp-config", "--safe-mode", "--model", MODEL]
    reply = subprocess.run(command, input=backup_input(prompt, pairs), cwd=BACKUP, capture_output=True,
                           text=True, encoding="utf-8", check=True).stdout
    answers = {}
    for line in reply.splitlines():
        found = re.search(r'"id"\s*:\s*"(p\d{5})"', line)
        if found and parse_label(line) is not None:
            answers[found.group(1)] = line
    ids = [json.loads(line)["id"] for line in pairs.splitlines()]
    OUT.write_text("".join(
        json.dumps({"id": i, "raw": answers.get(i, ""), "prompt_hash": "backup", "model": MODEL}) + "\n" for i in ids
    ), encoding="utf-8")
    print(f"{len(answers)} of {len(ids)} answers saved to {OUT}")


if __name__ == "__main__":
    main()
