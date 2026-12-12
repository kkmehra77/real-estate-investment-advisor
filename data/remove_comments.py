import io
import os
import shutil
import tokenize

folder = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(folder, "src")):
    parent = os.path.dirname(folder)
    if parent == folder:
        raise SystemExit("src folder nahi mila")
    folder = parent

BASE_DIR = folder
SRC_DIR = os.path.join(BASE_DIR, "src")
BACKUP_DIR = os.path.join(BASE_DIR, "backup_src")
THIS_FILE = os.path.basename(__file__)


def remove_comments(code):
    lines = code.splitlines(keepends=True)
    comment_positions = {}
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            comment_positions[row] = col

    result = []
    for number, line in enumerate(lines, start=1):
        if number in comment_positions:
            before = line[:comment_positions[number]].rstrip()
            if before == "":
                continue
            line = before + "\n"
        result.append(line)
    return "".join(result)


os.makedirs(BACKUP_DIR, exist_ok=True)
for name in os.listdir(SRC_DIR):
    if name.endswith(".py") and name != THIS_FILE:
        shutil.copy(os.path.join(SRC_DIR, name), os.path.join(BACKUP_DIR, name))

for name in os.listdir(SRC_DIR):
    if name.endswith(".py") and name != THIS_FILE:
        path = os.path.join(SRC_DIR, name)
        with open(path, "r", encoding="utf-8") as f:
            code = f.read()
        with open(path, "w", encoding="utf-8") as f:
            f.write(remove_comments(code))
        print("Done:", name)

print("\nBackup yahan hai:", BACKUP_DIR)