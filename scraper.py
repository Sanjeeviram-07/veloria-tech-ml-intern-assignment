"""
Web Scraper for howstat.com Match Results.

Since howstat.com is an older, traditional HTML site, its data is typically 
stored in standard HTML tables. This script targets those tables to extract match data.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd

def main():
    print("Starting Howstat scraper...")
    
    # Replace with the specific Howstat Match Results URL you want to scrape
    url = "http://www.howstat.com/cricket/Statistics/Matches/MatchList.asp?Group=ALL"
    
    # Standard headers to mimic a real Chrome browser
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    
    try:
        response = requests.get(url, headers=headers)
        print(f"Status Code: {response.status_code}")
        
        # Stop if we get blocked by 403 Forbidden
        if response.status_code == 403:
            print("Access Forbidden (403). Howstat is blocking the script. You may need advanced tools.")
            return

        # Parse the HTML
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Howstat typically uses basic HTML tables with a class like 'TableLined'
        table = soup.find('table', class_='TableLined')
        
        # Fallback if 'TableLined' isn't found: just grab the first large table
        if not table:
            table = soup.find('table')
            
        if not table:
            print("No data table found on the page.")
            return
            
        # Find all rows (<tr>) in the table
        rows = table.find_all('tr')
        
        # Skip the header row (index 0) to only process data rows
        data_rows = rows[1:] 
        
        extracted_data = []
        import re
        
        # Loop through all data rows
        for i, row in enumerate(data_rows, 1):
            # Find all columns (<td>) in the row
            cols = row.find_all('td')
            
            # Howstat MatchList columns typically are:
            # 0: Index, 1: Date, 2: Series (e.g., "2025-2026 Australia v. England"), 3: Match Number, 4: Venue, 5: Result
            if len(cols) >= 6:
                date = cols[1].text.strip()
                
                series_text = cols[2].text.strip()
                team1 = "Unknown"
                team2 = "Unknown"
                
                # Split "2025-2026 Australia v. England" into separate teams
                if ' v. ' in series_text:
                    parts = series_text.split(' v. ')
                elif ' v ' in series_text:
                    parts = series_text.split(' v ')
                else:
                    parts = [series_text]
                    
                if len(parts) >= 2:
                    # Use regex to strip the leading years/seasons (e.g. "2025-2026 ")
                    team1 = re.sub(r'^[\d\s-]+', '', parts[0]).strip()
                    team2 = parts[1].strip()
                else:
                    team1 = series_text
                
                venue = cols[4].text.strip()
                result = cols[5].text.strip()
                
                extracted_data.append({
                    "Date": date,
                    "Team 1": team1,
                    "Team 2": team2,
                    "Venue": venue,
                    "Result": result
                })
        
        # Convert to a Pandas DataFrame
        df = pd.DataFrame(extracted_data)
        
        # Get the top 10 matches as requested
        df = df.head(10)
        
        print("\nExtracted Data (Pandas DataFrame):")
        if not df.empty:
            print(df.to_string(index=False))
            # Save to a new CSV file
            df.to_csv("match_data.csv", index=False)
            print("\nData successfully saved to howstat_matches.csv")
        else:
            print("No match data could be extracted from the table.")
            
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")

if __name__ == "__main__":
    main()
