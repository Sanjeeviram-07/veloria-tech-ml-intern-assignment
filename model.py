import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def main():
    """
    Loads match_data.csv into a pandas DataFrame and displays the first 5 rows.
    """
    try:
        # Using howstat_matches.csv because it successfully holds scraped data
        filename = "match_data.csv"
        df = pd.read_csv(filename)
        
        print(f"Original dataset shape: {df.shape}\n")
        
        # 1. Remove missing values (NaNs)
        df.dropna(inplace=True)
        
        # Clean text columns
        for col in df.columns:
            if df[col].dtype == 'object':
                # 2. Strip extra leading/trailing whitespace
                df[col] = df[col].str.strip()
                
                # 3. Ensure consistent text format (e.g., Title Case)
                df[col] = df[col].str.title()
                
        # 4. Extract winning team from the 'Result' column
        # Using regex to capture everything before the word "Won" (case-insensitive)
        df['Winner'] = df['Result'].str.extract(r'(?i)^(.*?)\s+won', expand=False)
        
        # Ensure 'Winner' column is also Title Cased just in case
        df['Winner'] = df['Winner'].str.title()
        
        # Fill NaN values for matches that are Tied or have No Result
        df['Winner'] = df['Winner'].fillna("No Winner / Draw")
                
        print("--- Cleaned Dataset ---")
        print(df.to_string(index=False))
        
        # 5. Convert categorical columns to numerical values using LabelEncoder
        
        # Fit a single encoder for all team-related columns so identical teams share the same ID
        team_encoder = LabelEncoder()
        
        # Combine unique teams from Team 1, Team 2, and Winner to capture all possible team names
        all_teams = pd.concat([df['Team 1'], df['Team 2'], df['Winner']]).unique()
        team_encoder.fit(all_teams)
        
        # Transform the team columns using this shared encoder
        df['Team 1'] = team_encoder.transform(df['Team 1'])
        df['Team 2'] = team_encoder.transform(df['Team 2'])
        df['Winner'] = team_encoder.transform(df['Winner'])
        
        # For the remaining columns, use a separate generic encoder
        generic_encoder = LabelEncoder()
        for col in ['Venue', 'Result']:
            if col in df.columns:
                df[col] = generic_encoder.fit_transform(df[col])
                
        print("\n--- Dataset after Label Encoding ---")
        print(df.to_string(index=False))
        
        # 6. Select input features and target variable
        X = df[['Team 1', 'Team 2']]
        y = df['Winner']
        
        # 7. Split dataset into training and testing sets (80-20 split)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("\n--- Data Split Completed ---")
        print(f"Train Size: {X_train.shape[0]} matches")
        print(f"Test Size:  {X_test.shape[0]} matches")
        
        # ---------------------------------------------------------
        # LIMITATIONS OF SMALL DATA:
        # Because our scraped dataset is currently extremely small (only 4 matches), 
        # an 80/20 split leaves the test set with only 1 sample. 
        # Evaluating accuracy or a confusion matrix on 1 sample is not statistically 
        # meaningful and often throws warnings. 
        # 
        # To better demonstrate how evaluation metrics and confusion matrices work, 
        # we will train and predict on the ENTIRE dataset (X, y) instead. 
        # 
        # (Note: In a real-world scenario with hundreds of rows, you should ALWAYS 
        # evaluate strictly on unseen test data like X_test).
        # ---------------------------------------------------------
        
        # 8. Train a Logistic Regression model on the entire dataset
        model = LogisticRegression(max_iter=1000)
        model.fit(X, y)
        
        print("\n--- Model Training Completed ---")
        print("Logistic Regression model trained on ALL available data for demonstration!")
        
        # 9. Use the trained model to predict on the entire dataset
        y_pred = model.predict(X)
        
        print("\n--- Predictions vs Actuals on Full Data ---")
        
        # Create a DataFrame to cleanly display the results
        # Inverse transform the numbers back to actual team names for readability
        results_df = pd.DataFrame({
            'Team 1': team_encoder.inverse_transform(X['Team 1']),
            'Team 2': team_encoder.inverse_transform(X['Team 2']),
            'Predicted Winner': team_encoder.inverse_transform(y_pred),
            'Actual Winner': team_encoder.inverse_transform(y)
        })
        
        print(results_df.to_string(index=False))
        
        # 10. Calculate and print evaluation metrics on full data
        accuracy = accuracy_score(y, y_pred)
        # Using average='weighted' to handle potential multi-class scenarios safely
        f1 = f1_score(y, y_pred, average='weighted')
        cm = confusion_matrix(y, y_pred)
        
        print("\n--- Model Evaluation Metrics ---")
        print(f"Accuracy Score:  {accuracy:.2f}")
        print(f"F1 Score:        {f1:.2f}")
        print("\nConfusion Matrix:")
        print(cm)
        
    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found in the current directory.")
    except pd.errors.EmptyDataError:
        print(f"Error: The file '{filename}' is empty.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()
