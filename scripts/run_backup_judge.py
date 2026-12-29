import json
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
            + "Rate every pair below, each on its own. Print one line of JSON per pair and nothing else, "
            + 'in the form {"id": "p00000", "label": "Exact"}.\n\n' + pairs)


def main():
    shutil.copy(ROOT / "configs" / "judge_prompt.txt", BACKUP / "guidelines.txt")
    prompt = (BACKUP / "guidelines.txt").read_text(encoding="utf-8")
    pairs = (BACKUP / "blind_practice.jsonl").read_text(encoding="utf-8")
    command = [shutil.which("claude"), "-p", "--tools", "", "--strict-mcp-config", "--safe-mode", "--model", MODEL]
    reply = subprocess.run(command, input=backup_input(prompt, pairs), cwd=BACKUP, capture_output=True,
                           text=True, encoding="utf-8", check=True).stdout
    answers = {}
    for line in reply.splitlines():
        if parse_label(line) is not None:
            answers[json.loads(line[line.index("{"):line.rindex("}") + 1])["id"]] = line
    ids = [json.loads(line)["id"] for line in pairs.splitlines()]
    OUT.write_text("".join(
        json.dumps({"id": i, "raw": answers.get(i, ""), "prompt_hash": "backup", "model": MODEL}) + "\n" for i in ids
    ), encoding="utf-8")
    print(f"{len(answers)} of {len(ids)} answers saved to {OUT}")


if __name__ == "__main__":
    main()
