---
name: quick-stats
description: Compute the count, sum, minimum, maximum, and mean of a set of integers; also test Skill activation and reading a Python script resource.
---

# Simple number statistics

1. Extract the integers supplied by the user. Use `10 20 30` only if the user asks for example data. If no numbers are provided, ask for them. Support 1–100 integers, each with an absolute value no greater than 1,000,000,000.
2. Use `read_skill_resource` to read this package's script:

   ```json
   {"skill_name":"quick-stats","path":"scripts/summarize.py","offset":0,"max_chars":4000}
   ```

3. Follow the script's rules to report `count`, `sum`, `min`, `max`, and `mean`, with at most 6 decimal places for the mean. If reading the resource fails, explain the error and do not claim to have read the script.
4. This project's Skill tools only read source code; they do not execute Python. State in the answer: "Derived from the script's logic; the script was not executed." Do not describe reading source code as a successful execution.

## Manually verify the script

Run from the project root:

```powershell
python skills/quick-stats/scripts/summarize.py 10 20 30
```

Expected output:

```json
{"count": 3, "sum": 60, "min": 10, "max": 30, "mean": 20.0}
```

The script uses only the Python standard library and writes results to standard output. It does not read or write files or access the network. Invalid input returns a nonzero exit code.

Chat test example: `$quick-stats Read the included script, calculate statistics for -5, 0, and 5, and state whether you actually executed the script.`
