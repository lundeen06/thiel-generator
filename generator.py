import requests
from bs4 import BeautifulSoup
from openai import OpenAI
import re
from typing import List, Dict, Tuple
import time
from collections import defaultdict
import os
from dotenv import load_dotenv
import csv

class LOTRCompanyMatcher:
    def __init__(self):
        load_dotenv()
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        if not self.openai_api_key:
            raise ValueError("OpenAI API key not found in environment variables")
        self.client = OpenAI()
        self.base_url = "https://lotr.fandom.com"

    def get_linked_terms(self, page_url: str) -> List[str]:
        """Scrapes LOTR wiki page for all linked terms within the main content."""
        try:
            response = requests.get(page_url)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find the main content area (usually with class 'mw-parser-output')
            content = soup.find('div', class_='mw-parser-output')
            
            if not content:
                return []
            
            linked_terms = []
            seen_terms = set()  # Track seen terms to avoid duplicates
            
            # Find all links within paragraphs in the main content
            for paragraph in content.find_all('p'):
                for link in paragraph.find_all('a', href=True):
                    # Only include internal wiki links and exclude special pages
                    if (link['href'].startswith('/wiki/') and 
                        ':' not in link['href'] and 
                        'File:' not in link['href']):
                        term = link.text.strip()
                        # Only consider single word terms that start with capital letter
                        if term and len(term.split()) == 1 and term[0].isupper():
                            # Only add if we haven't seen this term before
                            if term not in seen_terms:
                                linked_terms.append({
                                    "term": term,
                                    "url": self.base_url + link['href']
                                })
                                seen_terms.add(term)
            
            return linked_terms
            
        except Exception as e:
            print(f"Error fetching page: {e}")
            return []

    def get_semantic_similarity(self, text1: str, text2: str) -> float:
        """Uses GPT to compare semantic similarity between two texts."""
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": """You are a company name vibe matcher. Your task is to:
                    1. Rate how cool and fitting a Norse mythology term would be as a company name, comparing it to a company description. ENSURE thematic similarity!
                    2. Return ONLY a number between 0.00 and 1.00 (e.g. '0.70' or '0.25') with two decimal places.
                    
                    Consider these factors when rating:
                    - How epic and memorable the Norse term sounds
                    - Whether the term's associations match the company's domain 
                    - The term's symbolic power (e.g., 'Yggdrasil' suggests interconnection and growth)
                    
                    Examples:
                    - 1.00: Perfect match (e.g., 'Mjolnir' for an energy/power company - the hammer channels immense power)
                    - 0.75: Strong match (e.g., 'Heimdall' for a security company - the all-seeing guardian)
                    - 0.50: Poor match (e.g., 'Bifrost' for a pet food company - rainbow bridge has little connection)
                    - 0.25: Bad match (e.g., 'Fenrir' for a children's toy company - destructive wolf is inappropriate)
                    
                    IMPORTANT: Response must be EXACTLY in format '0.XX'. Focus on the term's coolness as a company name more than literal meaning."""},
                    {"role": "user", "content": f"Company Description: {text1}\nNorse Term & Description: {text2}"}
                ],
                temperature=0.3,
                max_tokens=10
            )
            
            # Get the response content and clean it
            similarity_str = response.choices[0].message.content.strip()
            
            # Handle common response formats
            try:
                # Remove any non-numeric characters except decimal point
                similarity_str = ''.join(c for c in similarity_str if c.isdigit() or c == '.')
                similarity = float(similarity_str)
                # Ensure the value is between 0 and 1 and has exactly 2 decimal places
                similarity = max(0.0, min(1.0, similarity))
                return round(similarity, 2)
            except ValueError as ve:
                print(f"Error parsing similarity value '{similarity_str}': {ve}")
                return 0.00
            
        except Exception as e:
            print(f"Error in semantic comparison: {e}")
            return 0.00

    def get_page_description(self, url: str) -> str:
        """Fetches the first meaningful paragraph from a wiki page."""
        try:
            response = requests.get(url)
            soup = BeautifulSoup(response.content, 'html.parser')
            content = soup.find('div', class_='mw-parser-output')
            
            if not content:
                return ""
            
            # Find the first non-empty paragraph that's not a navigation note
            for paragraph in content.find_all('p', recursive=False):
                # Skip empty paragraphs or those with specific classes
                if (paragraph.text.strip() and 
                    not paragraph.get('class', []) and  # Skip paragraphs with classes (often metadata)
                    len(paragraph.text.strip()) > 50):   # Ensure it's a substantial paragraph
                    # Remove newlines and normalize whitespace
                    return ' '.join(paragraph.text.strip().split())
            
            return ""
        except Exception as e:
            print(f"Error fetching page description: {e}")
            return ""

    def find_matches(self, company_description: str, wiki_page_url: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """Finds LOTR terms from a specific wiki page that best match the company description."""
        matches = []
        results_data = []  # Store all results for CSV
        
        # Get all linked terms from the specified wiki page
        linked_terms = self.get_linked_terms(wiki_page_url)
        
        print(f"\nComparing company description: '{company_description}'")
        
        # Compare company description with each term
        for term_info in linked_terms:
            # Fetch the description from the term's page
            term_description = self.get_page_description(term_info['url'])
            
            if not term_description:
                term_description = term_info['term']
            
            print(f"\nComparing with term: '{term_info['term']}'")
            print(f"Term description: '{term_description[:100]}...'")
            
            similarity = self.get_semantic_similarity(
                company_description,
                f"{term_info['term']}: {term_description}"
            )
            print(f"Similarity score: {similarity:.2f}")
            matches.append((term_info['term'], similarity))
            
            # Store complete information for CSV
            results_data.append({
                'similarity': similarity,
                'term': term_info['term'],
                'webpage': term_info['url'],
                'description': term_description,
            })
        
        # Write results to CSV
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        csv_filename = f"lotr_matches_{timestamp}.csv"
        with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['term', 'webpage', 'description', 'similarity']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            # Sort by similarity before writing
            sorted_results = sorted(results_data, key=lambda x: x['similarity'], reverse=True)
            writer.writerows(sorted_results)
        
        print(f"\nResults saved to {csv_filename}")
        
        # Return top N matches as before
        return sorted(matches, key=lambda x: x[1], reverse=True)[:top_n]

def main():
    matcher = LOTRCompanyMatcher()
    
    # Get input from user
    company_description = input("Enter your company description (~ 10 words): ")
    # wiki_page = input("Enter the LOTR wiki page URL: ")
    wiki_page = 'https://lotr.fandom.com/wiki/The_Lord_of_the_Rings'          # use example page
    
    matches = matcher.find_matches(company_description, wiki_page)
    
    print("\nTop LOTR-inspired name suggestions from the page:")
    for term, score in matches:
        print(f"{term}: {score:.2f} similarity score")

if __name__ == "__main__":
    main()