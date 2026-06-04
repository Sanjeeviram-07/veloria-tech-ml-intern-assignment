import os
import warnings
import logging

# Suppress HuggingFace warnings, logging, and terminal progress bar artifacts
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def search_similar_matches(query, model, embeddings, sentences, top_k=3):
    """
    Step 4: Semantic Search
    Takes a user query, converts it into an embedding, and calculates cosine similarity 
    with the stored embeddings to find the most relevant matches.
    """
    print(f"\n--- Semantic Search ---")
    print(f"Query: '{query}'")
    
    # Convert the user query into a numerical vector embedding
    query_embedding = model.encode([query])
    
    # Calculate cosine similarity between the query embedding and all stored sentence embeddings
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    
    # Get the indices of the top_k most similar matches
    # np.argsort sorts in ascending order, so we take the last top_k and reverse the array
    top_k = min(top_k, len(sentences))
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    
    # Display the results
    print(f"\nTop {top_k} Most Relevant Matches:")
    for rank, idx in enumerate(top_indices, 1):
        score = similarities[idx]
        print(f"{rank}. [Score: {score:.4f}] {sentences[idx]}")

def main():
    try:
        # Step 1: Load the CSV file
        # Read the scraped match data into a pandas DataFrame
        df = pd.read_csv("match_data.csv")
        print("Data successfully loaded from match_data.csv:")
        print(df.to_string())
        
        # Step 2: Convert to Readable Sentences
        # Convert each row of the dataset into a natural language sentence
        sentences = []
        for index, row in df.iterrows():
            team1 = str(row['Team 1']).strip()
            team2 = str(row['Team 2']).strip()
            venue = str(row['Venue']).strip()
            result = str(row['Result']).strip()
            
            # Construct the sentence formatting
            sentence = f"{team1} vs {team2} at {venue}. {result}"
            
            # Ensure proper punctuation at the end of the sentence
            if not sentence.endswith('.'):
                sentence += '.'
                
            sentences.append(sentence)
            
        print("\n--- Generated Sentences ---")
        for s in sentences:
            print(s)
            
        # Step 3: Generate Vector Embeddings
        # Initialize the lightweight 'all-MiniLM-L6-v2' SentenceTransformer model
        print("\nLoading sentence-transformer model 'all-MiniLM-L6-v2' (this may take a moment)...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Convert all the text sentences into high-dimensional numerical vectors
        print("Generating vector embeddings...")
        embeddings = model.encode(sentences, show_progress_bar=False)
        
        print(f"\nSuccessfully generated embeddings for {len(sentences)} sentences!")
        print(f"Shape of the embeddings matrix: {embeddings.shape}")
        
        # Step 5: Execute Search
        # Test the search function with a natural language query
        sample_query = "Who won against Pakistan?"
        search_similar_matches(sample_query, model, embeddings, sentences, top_k=3)
        
    except FileNotFoundError:
        print("Error: 'match_data.csv' was not found in the current directory.")
    except pd.errors.EmptyDataError:
        print("Error: 'match_data.csv' is empty.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()
