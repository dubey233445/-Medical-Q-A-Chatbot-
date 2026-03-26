# Medical Q&A Chatbot 🩺💊

A specialized medical question-answering assistant powered by the **MedQuAD Dataset**, semantic search using **SentenceTransformers**, and Named Entity Recognition (NER) using **HuggingFace Transformers**. The frontend is built with **Streamlit** for an intuitive, lightweight chat interface.

## Features ✨

* **Medical Q&A Retrieval:** Uses `faiss-cpu` and `sentence-transformers/all-MiniLM-L6-v2` to perform fast, semantic similarity searches against thousands of medical questions and provide relevant answers.
* **Biomedical Entity Recognition:** Integrates `d4data/biomedical-ner-all` from HuggingFace to identify and tag medical entities (Symptoms, Diseases, Treatments) in the user's queries to add richer context.
* **Modern Web UI:** A responsive Streamlit chat interface matching familiar LLM chat applications.

## Project Structure 📁

```text
.
├── app.py               # Streamlit application frontend
├── engine.py            # Backend engine handling FAISS, SentenceTransformers, and NER
├── data_prep.py         # Script to parse MedQuAD XML files into medquad.csv
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

## Setup & Installation 🚀

### 1. Clone the Dataset Repository
First, clone the MedQuAD dataset into a `data/MedQuAD` folder:
```bash
git clone https://github.com/abachaa/MedQuAD.git data/MedQuAD
```

### 2. Install Dependencies
Ensure you have Python 3.8+ installed. Install the required Python packages:
```bash
pip install -r requirements.txt
```

### 3. Prepare the Data
Run the preprocessing script to extract Question-Answer pairs from the MedQuAD XML files. This will generate a `medquad.csv` file.
```bash
python data_prep.py --max_pairs 15000
```
*(You can increase `--max_pairs` to parse the entire dataset)*

## Usage 💻

Start the Streamlit application:
```bash
streamlit run app.py
```

The application will launch in your default web browser (typically at `http://localhost:8501`). On the very first run, it will take a minute or two to download the required ML models (`SentenceTransformers` and HuggingFace `NER` pipeline) to your system.

### Example Queries
* *"What are the symptoms of Asthma?"*
* *"How is Hypertension treated?"*
* *"What is diabetes?"*

## Acknowledgments 🙌
* [MedQuAD (Medical Question Answering Dataset)](https://github.com/abachaa/MedQuAD) by Asma Ben Abacha and Dina Demner-Fushman.
* [SentenceTransformers](https://sbert.net/) for semantic embeddings.
* [d4data/biomedical-ner-all](https://huggingface.co/d4data/biomedical-ner-all) for medical entity extraction.
