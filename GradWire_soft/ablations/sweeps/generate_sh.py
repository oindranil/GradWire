import re

LAMBDAS = [
    0.0,
    0.1,
    0.3,
    1.0,
    3.0,
    10.0,
    30.0
]

INPUT_FILE = "d:/tmp/best.sh"
OUTPUT_FILE = "d:/tmp/lambda_sweep.sh"

with open(INPUT_FILE, "r") as f:
    lines = f.readlines()

commands = []

for line in lines:

    line = line.strip()

    if not line.startswith("python main.py"):
        continue

    # remove existing lambda_fair argument
    line = re.sub(
        r"--lambda_fair\s+[-+]?[0-9]*\.?[0-9]+",
        "",
        line
    )

    line = re.sub(r"\s+", " ", line).strip()

    dataset = re.search(
        r"--dataset\s+(\w+)",
        line
    ).group(1)

    model = re.search(
        r"--model\s+(\w+)",
        line
    ).group(1)

    for lam in LAMBDAS:

        commands.append(
            f'echo "\\n=================================================="'
        )

        commands.append(
            f'echo "Dataset : {dataset}"'
        )

        commands.append(
            f'echo "Model   : {model}"'
        )

        commands.append(
            f'echo "lambda_fair : {lam}"'
        )

        commands.append(
            f'echo "==================================================\\n"'
        )

        commands.append(
            f"{line} --lambda_fair {lam}"
        )

with open(OUTPUT_FILE, "w") as f:

    f.write("#!/bin/bash\n\n")

    for cmd in commands:
        f.write(cmd + "\n")

print(
    f"Generated {OUTPUT_FILE} "
    f"with {len(commands)//6} runs."
)