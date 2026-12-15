
import os
import subprocess
import sys

print("\n======================================")
print("   RESUME / CANDIDATE SCREENING SYSTEM")
print("======================================")

steps = [
    "resume_preprocessing.py",
    "skill_extraction.py",
    "job_matching.py",
    "candidate_ranking.py"
]

for step in steps:

    print(f"\nRunning {step}...")

    result = subprocess.run(
        [sys.executable, step]
    )

    if result.returncode != 0:
        print(f"\nError while running {step}")
        sys.exit(1)

print("\n======================================")
print("ALL TASKS COMPLETED SUCCESSFULLY")
print("======================================")

print("\nCheck the outputs folder for results.")
