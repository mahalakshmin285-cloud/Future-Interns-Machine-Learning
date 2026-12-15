
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

INPUT_FILE = "outputs/resumes_with_skills.csv"
OUTPUT_FILE = "outputs/job_matching_results.csv"


def main():

    print("\n===== JOB DESCRIPTION MATCHING =====")

    df = pd.read_csv(INPUT_FILE)

    # Enter job description
    print("\nEnter the job description:")

    job_description = input("\nJob Description: ").strip()

    if not job_description:
        print("Job description cannot be empty.")
        return

    # Combine job description and candidate resumes
    documents = [job_description] + df["Cleaned_Resume"].fillna("").tolist()

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )

    tfidf_matrix = vectorizer.fit_transform(documents)

    # Calculate similarity
    similarity_scores = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:]
    ).flatten()

    # Add matching scores
    df["Match_Score"] = similarity_scores * 100

    # Sort candidates by matching score
    df = df.sort_values(
        by="Match_Score",
        ascending=False
    )

    # Save results
    os.makedirs("outputs", exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nTop 10 Matching Candidates:")

    print(
        df[["ID", "Category", "Match_Score"]]
        .head(10)
        .to_string(index=False)
    )

    print("\nMatching completed successfully!")
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
