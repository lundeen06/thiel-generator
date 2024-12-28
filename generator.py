import requests
from bs4 import BeautifulSoup
import openai
import re
from typing import List, Dict, Tuple
import time
from collections import defaultdict
import os
from dotenv import load_dotenv

class LOTRCompanyMatcher:
    def __init__(self):
        load_dotenv()
        self.openai_api_key = os.getenv('API_KEY')
        openai.api_key = self.openai_api_key
        self.base_url = "https://lotr.fandom.com/wiki/"
        self.categories = [
            "Weapons", "Places_in_Middle-earth", "Objects", "Artifacts",
            "Kingdoms", "Rivers", "Mountains"
        ]
        
    def get_term_descriptions(self, category: str) -> List[Dict]:
        """Scrapes LOTR wiki for terms and their descriptions."""
        terms = []
        response = requests.get(f"{self.base_url}/Category:{category}")
        soup = BeautifulSoup(response.content, 'html.parser')
        
        for link in soup.find_all('a', href=True):
            if "/wiki/" in link['href'] and ":" not in link['href']:
                term = link.text.strip()
                if term and not term.startswith("Category"):
                    try:
                        term_page = requests.get(f"{self.base_url}{term.replace(' ', '_')}")
                        term_soup = BeautifulSoup(term_page.content, 'html.parser')
                        description = term_soup.find('p').text.strip()
                        terms.append({
                            "term": term,
                            "description": description
                        })
                    except Exception as e:
                        print(f"Error fetching {term}: {e}")
                    time.sleep(1)  # Be nice to the wiki
        return terms

    def get_semantic_similarity(self, text1: str, text2: str) -> float:
        """Uses GPT to compare semantic similarity between two texts."""
        try:
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a semantic similarity analyzer. Rate the thematic similarity between two texts on a scale of 0-1, where 1 means perfectly similar themes and 0 means completely different. Return only the number."},
                    {"role": "user", "content": f"Text 1: {text1}\nText 2: {text2}"}
                ],
                temperature=0.3,
                max_tokens=10
            )
            return float(response.choices[0].message.content.strip())
        except Exception as e:
            print(f"Error in semantic comparison: {e}")
            return 0.0

    def find_matches(self, company_description: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """Finds LOTR terms that best match the company description."""
        matches = []
        all_terms = []
        
        # Gather terms from all categories
        for category in self.categories:
            all_terms.extend(self.get_term_descriptions(category))
        
        # Compare company description with each term
        for term_info in all_terms:
            similarity = self.get_semantic_similarity(
                company_description,
                f"{term_info['term']}: {term_info['description']}"
            )
            matches.append((term_info['term'], similarity))
        
        # Sort by similarity score and return top N
        return sorted(matches, key=lambda x: x[1], reverse=True)[:top_n]

def main():
    # Example usage
    matcher = LOTRCompanyMatcher()
    
    company_description = input("Enter your company description (~ 10 words): ")
    matches = matcher.find_matches(company_description)
    
    print("\nTop LOTR-inspired name suggestions:")
    for term, score in matches:
        print(f"{term}: {score:.2f} similarity score")

if __name__ == "__main__":
    main()