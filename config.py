
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "Resume.csv")
RESUMES_FOLDER = os.path.join(BASE_DIR, "resumes")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")

CLEANED_DATA = os.path.join(OUTPUT_FOLDER, "cleaned_resumes.csv")
SKILLS_OUTPUT = os.path.join(OUTPUT_FOLDER, "resumes_with_skills.csv")
MATCHING_OUTPUT = os.path.join(OUTPUT_FOLDER, "job_matching_results.csv")
RANKING_OUTPUT = os.path.join(OUTPUT_FOLDER, "final_candidate_ranking.csv")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
