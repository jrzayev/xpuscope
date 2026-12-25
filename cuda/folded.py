# Created by Javid Rzayev

import sys

frame = []

for line in sys.stdin:
    line = line.rstrip("\n")

    if line.startswith("@ns["):
        frame = []
        continue

    if line.startswith("    "):
        frame.append(line.lstrip())
        continue

    if line.startswith(", ") and line.endswith("]") is False:
        try:
            name, value = line[2:].rsplit("]: ", 1)
            value = int(value)

            output = ";".join(reversed(frame))
            print(f"{output};[GPU]{name} {value // 1000}")

        except ValueError:
            continue
