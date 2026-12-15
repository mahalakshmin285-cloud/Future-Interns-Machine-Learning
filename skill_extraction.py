
import pandas as pd
import re
import os

from config import CLEANED_DATA, SKILLS_OUTPUT

SKILLS = [
    "python",
    "java",
    "c++",
    "c#",
    "c",
    "sql",
    "machine learning",
    "deep learning",
    "data analysis",
    "data science",
    "data visualization",
    "pandas",
    "numpy",
    "scikit-learn",
    "sklearn",
    "tensorflow",
    "pytorch",
    "excel",
    "power bi",
    "tableau",
    "html",
    "css",
    "javascript",
    "react",
    "communication",
    "leadership",
    "management",
    "problem solving",
    "problem-solving",
    "teamwork",
    "database",
    "statistics",
    "artificial intelligence",
    "natural language processing",
    "nlp",
    "recruitment",
    "marketing",
    "sales"
]


def extract_skills(text):
    text = str(text).lower()
    found_skills = []

    for skill in SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found_skills.append(skill)

    return ", ".join(sorted(set(found_skills)))


def main():
    print("\n===== SKILL EXTRACTION STARTED =====")

    df = pd.read_csv(CLEANED_DATA)

    print("Total resumes processed:", len(df))

    df["Extracted_Skills"] = df["Resume_str"].apply(extract_skills)

    os.makedirs("outputs", exist_ok=True)

    df.to_csv(SKILLS_OUTPUT, index=False)

    print("\nSample skill extraction:")
    print(df[["Category", "Extracted_Skills"]].head())

    print("\nSkills extracted successfully!")
    print("Output saved:", SKILLS_OUTPUT)

    print("\n===== SKILL EXTRACTION COMPLETED =====")


if __name__ == "__main__":
    main()
