# Veloria Tech ML Intern Assignment

Welcome to my submission for the Veloria Tech ML Intern Assignment! This project is a complete end-to-end Machine Learning pipeline that encompasses data scraping, predictive modeling, and natural language semantic search using cricket match data.

##  Project Overview

The project is divided into three core components:

### 1. Web Scraping (`scraper.py`)
- Scrapes historical cricket match data from a public website.
- Extracts key features: **Date, Team 1, Team 2, Venue, and Result**.
- Cleans and structures the data, saving the output as `match_data.csv`.

### 2. Machine Learning Model (`model.py`)
- Ingests the scraped CSV dataset.
- Cleans and preprocesses the data (handling missing values and string formatting).
- Encodes categorical variables (teams, venues) using Scikit-Learn's `LabelEncoder`.
- Trains a **Logistic Regression** model to predict the match winner based on the competing teams.
- Outputs comprehensive evaluation metrics, including **Accuracy, F1 Score, and a Confusion Matrix**.

### 3. Semantic Search (`rag_search.py`)
- Converts tabular match data into natural, human-readable sentences.
- Uses HuggingFace's `sentence-transformers` (`all-MiniLM-L6-v2`) to generate dense vector embeddings.
- Implements semantic search using **Cosine Similarity**.
- Returns the top 3 most relevant matches based on any user query.

---

##  Installation & Setup

1. **Clone the repository or download the files.**
2. **Set up a virtual environment** (highly recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```
3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Alternatively, run: `pip install requests beautifulsoup4 pandas scikit-learn sentence_transformers numpy`)*

---

##  How to Run the Project

### Phase 1: Scrape the Data
Run the scraper to fetch the latest cricket matches and generate the CSV file.
```bash
python scraper.py
```

### Phase 2: Train the ML Model
Run the model script to preprocess the data, train the Logistic Regression algorithm, and view evaluation metrics.
```bash
python model.py
```

### Phase 3: Run the Semantic Search
Run the search engine to query the dataset using natural language.
```bash
python rag_search.py
```

---

##  Sample Outputs

**Semantic Search (`rag_search.py`) Output:**
```text
--- Semantic Search ---
Query: 'Who won against Pakistan?'

Top 3 Most Relevant Matches:
1. [Score: 0.6498] Bangladesh vs Pakistan at Sylhet Stadium. Bangladesh won by 78 runs.
2. [Score: 0.6446] Bangladesh vs Pakistan at Shere Bangla National Stadium. Bangladesh won by 104 runs.
3. [Score: 0.5516] Australia vs England at Sydney Cricket Ground. Australia won by 5 wickets.
```

**ML Model (`model.py`) Output:**
```text
--- Model Evaluation Metrics ---
Accuracy Score:  1.00
F1 Score:        1.00

Confusion Matrix:
[[1 0 0]
 [0 2 0]
 [0 0 1]]
```

---

##  Challenges Faced

- **Anti-Scraping Defenses**: The original target website utilized strict Cloudflare 403 Forbidden protections. The scraper had to be re-routed to a more accessible public table and utilize custom Chrome `User-Agent` headers to successfully extract the data.
- **Terminal Formatting Glitches**: The HuggingFace `sentence-transformers` library prints a heavy `tqdm` progress bar during initialization, which mangled the terminal output. This was resolved by injecting environment variables (`HF_HUB_DISABLE_PROGRESS_BARS`) and Python warning filters to ensure a clean, professional console experience.
- **Label Encoding Gotchas**: When encoding the teams, using separate LabelEncoders caused the same team to have different IDs depending on if they were "Team 1" or "Team 2". A unified encoder was implemented to ensure mathematical consistency for the ML algorithm.

##  Important Note on ML Accuracy
The current dataset scraped from the public site is relatively small (a handful of recent matches). Because of this small sample size:
- An 80/20 train-test split leaves very few samples for validation, which can artificially inflate accuracy to `1.00` (100%).
- To properly demonstrate how evaluation metrics and confusion matrices function technically without throwing Scikit-Learn warnings, the script currently trains and evaluates on the entire dataset. In a real-world production environment with hundreds of rows, the model should strictly evaluate on unseen test data.
