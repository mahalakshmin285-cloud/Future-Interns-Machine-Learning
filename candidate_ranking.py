
import pandas as pd
import re
import os

INPUT_FILE = "outputs/job_matching_results.csv"
OUTPUT_FILE = "outputs/final_candidate_ranking.csv"

SKILLS = [
    "python", "java", "c++", "javascript",
    "html", "css", "react", "angular",
    "sql", "mysql", "mongodb",
    "machine learning", "deep learning",
    "artificial intelligence", "data science",
    "data analysis", "pandas", "numpy",
    "scikit-learn", "tensorflow", "pytorch",
    "excel", "power bi", "tableau",
    "communication", "leadership",
    "management", "marketing", "sales",
    "recruitment", "customer service",
    "project management", "accounting",
    "finance", "autocad"
]


def extract_required_skills(job_description):

    text = job_description.lower()

    required = []

    for skill in SKILLS:
        pattern = r'(?<![a-z0-9])' + re.escape(skill) + r'(?![a-z0-9])'

        if re.search(pattern, text):
            required.append(skill)

    return required


def main():

    print("\n===== CANDIDATE RANKING SYSTEM =====")

    df = pd.read_csv(INPUT_FILE)

    print("\nEnter the same job description used in Step 10:")

    job_description = input("\nJob Description: ").strip()

    if not job_description:
        print("Job description cannot be empty.")
        return

    required_skills = extract_required_skills(job_description)

    if not required_skills:
        print("No recognized skills found in the job description.")
        return

    rankings = []

    for _, row in df.iterrows():

        resume_text = str(row["Cleaned_Resume"])
        candidate_skills = str(row["Extracted_Skills"]).split(", ")

        candidate_skills = [
            skill.strip()
            for skill in candidate_skills
            if skill.strip()
        ]

        matched_skills = [
            skill for skill in required_skills
            if skill in candidate_skills
        ]

        missing_skills = [
            skill for skill in required_skills
            if skill not in candidate_skills
        ]

        skill_score = (
            len(matched_skills) / len(required_skills)
        ) * 100

        similarity_score = float(row["Match_Score"])

        final_score = (
            0.60 * similarity_score
            + 0.40 * skill_score
        )

        rankings.append({
            "ID": row["ID"],
            "Category": row["Category"],
            "Similarity_Score": round(similarity_score, 2),
            "Skill_Score": round(skill_score, 2),
            "Final_Score": round(final_score, 2),
            "Matched_Skills": ", ".join(matched_skills),
            "Missing_Skills": ", ".join(missing_skills)
        })

    result = pd.DataFrame(rankings)

    result = result.sort_values(
        by="Final_Score",
        ascending=False
    )

    result["Rank"] = range(1, len(result) + 1)

    result = result[
        [
            "Rank", "ID", "Category",
            "Similarity_Score", "Skill_Score",
            "Final_Score", "Matched_Skills",
            "Missing_Skills"
        ]
    ]

    os.makedirs("outputs", exist_ok=True)

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nTOP 10 RANKED CANDIDATES")

    print(result.head(10).to_string(index=False))

    print("\nCandidate ranking completed!")
    print("Output saved:", OUTPUT_FILE)

    print("\n===== COMPLETED =====")


if __name__ == "__main__":
    main()
