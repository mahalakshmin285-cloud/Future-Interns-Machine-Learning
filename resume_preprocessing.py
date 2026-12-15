
import pandas as pd
import re
import os
from pathlib import Path
from pypdf import PdfReader
from docx import Document

DATASET_PATH = "dataset/Resume.csv"
RESUME_FOLDER = "resumes"
OUTPUT_FOLDER = "outputs"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def clean_resume(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'\b\d{10}\b', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def read_pdf(file_path):
    reader = PdfReader(file_path)
    pages = []

    for page in reader.pages:
        pages.append(page.extract_text() or "")

    return "\n".join(pages)


def read_docx(file_path):
    document = Document(file_path)
    return "\n".join(
        paragraph.text for paragraph in document.paragraphs
    )


def read_txt(file_path):
    try:
        return Path(file_path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return Path(file_path).read_text(
            encoding="latin-1",
            errors="ignore"
        )


def process_individual_resumes():

    individual_resumes = []

    if not os.path.exists(RESUME_FOLDER):
        return individual_resumes

    for file_name in os.listdir(RESUME_FOLDER):

        file_path = os.path.join(RESUME_FOLDER, file_name)
        extension = Path(file_name).suffix.lower()

        if not os.path.isfile(file_path):
            continue

        try:
            if extension == ".pdf":
                resume_text = read_pdf(file_path)

            elif extension == ".docx":
                resume_text = read_docx(file_path)

            elif extension == ".txt":
                resume_text = read_txt(file_path)

            else:
                print("Skipped unsupported file:", file_name)
                continue

            if not resume_text.strip():
                print("No readable text found:", file_name)
                continue

            individual_resumes.append({
                "ID": "FILE_" + Path(file_name).stem,
                "Resume_str": resume_text,
                "Category": "UPLOADED"
            })

            print("Processed:", file_name)

        except Exception as error:
            print("Could not process", file_name, ":", error)

    return individual_resumes


def preprocess_resumes():

    print("\n===== RESUME PREPROCESSING STARTED =====")

    # Load original Kaggle dataset
    df = pd.read_csv(DATASET_PATH)

    df = df[["ID", "Resume_str", "Category"]].copy()

    print("Original dataset resumes:", len(df))

    # Read individual resumes from resumes folder
    uploaded_data = process_individual_resumes()

    if uploaded_data:
        uploaded_df = pd.DataFrame(uploaded_data)

        # Add individual resumes to the dataset
        df = pd.concat(
            [df, uploaded_df],
            ignore_index=True
        )

    print("Total resumes before cleaning:", len(df))

    # Clean resume text
    df["Cleaned_Resume"] = df["Resume_str"].apply(clean_resume)

    # Remove empty resumes
    df = df[df["Cleaned_Resume"].str.strip() != ""]

    # Save final cleaned dataset
    output_path = os.path.join(
        OUTPUT_FOLDER,
        "cleaned_resumes.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nPreprocessing completed successfully!")
    print("Total cleaned resumes:", len(df))
    print("Individual resumes added:", len(uploaded_data))
    print("Saved file:", output_path)

    print("\n===== PREPROCESSING COMPLETED =====")


if __name__ == "__main__":
    preprocess_resumes()
