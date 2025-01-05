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
        self.results_data = []  # Initialize results_data as empty list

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
                                    "url": f"{self.base_url}/wiki/{term}"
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
                    1. Rate how cool and fitting a LOTR term would fit as a company name GIVEN THE COMPANY DESCRIPTION. MAKE SURE THE THEMES ARE SIMILAR!
                    2. Return ONLY a precise number between 0.00 and 1.00 with two decimal places. Use the FULL range - avoid round numbers!
                    
                    Consider these weighted factors when calculating the score:
                    - Thematic match (50%): How well the term's meaning aligns with the company's purpose
                    - Name appeal (30%): How epic and memorable the term sounds as a company name
                    - Market fit (20%): Whether the term would resonate with the company's target audience
                    
                    IMPORTANT: Give higher scores to names that match the company product type. For example, an item should match to items, while a virtual place could map to a place. They tend to make better company names.
                    
                    Example scores and why:
                    - 0.94: 'Brisingamen' for a jewelry company (perfect match - Freya's legendary necklace)
                    - 0.89: 'Mjolnir' for a cybersecurity firm (strong protection symbolism from Thor's hammer)
                    - 0.82: 'Odin's Eye' for a data analytics company (wisdom/sight/knowledge theme)
                    - 0.65: 'Valhalla' for an architecture firm (grand hall theme fits but place names less ideal)
                    - 0.42: 'Nidavellir' for a mining company (dwarf realm/forging theme fits but dark undertones)
                    - 0.23: 'Helheim' for a daycare center (inappropriate underworld themes)
                    
                    CRITICAL: Your response must be EXACTLY in format '0.XX' - use precise, non-rounded numbers like 0.73, 0.28, 0.91, 0.45, 0.87, etc."""},
                    {"role": "user", "content": f"Company Description: {text1}\nLOTR Term & Description: {text2}"}
                ],
                temperature=0.35,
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
        """Fetches the first meaningful paragraphs from a wiki page that start with the term name."""
        try:
            response = requests.get(url)
            soup = BeautifulSoup(response.content, 'html.parser')
            content = soup.find('main')
            
            if not content:
                return ""
            
            # Extract term name from URL
            term_name = url.split('/')[-1].replace('_', ' ')
            
            # Find paragraphs that start with the term name in bold
            relevant_paragraphs = []
            for paragraph in content.find_all('p'):
                if paragraph.find('b') and term_name.lower() in paragraph.find('b').text.lower():
                    # Remove newlines and normalize whitespace
                    clean_text = ' '.join(paragraph.text.strip().split())
                    if clean_text:  # Only add non-empty paragraphs
                        relevant_paragraphs.append(clean_text)
            
            # Return first few relevant paragraphs combined
            if relevant_paragraphs:
                return ' '.join(relevant_paragraphs[:2])  # Limit to first 2 paragraphs
            
            return ""
        except Exception as e:
            print(f"Error fetching page description: {e}")
            return ""

    def find_matches(self, company_description: str, wiki_page_url: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """Finds LOTR terms from a specific wiki page that best match the company description."""
        matches = []
        self.results_data = []  # Reset results data
        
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
            self.results_data.append({
                'similarity': similarity,
                'term': term_info['term'],
                'webpage': term_info['url'],
                'description': term_description,
            })
        
        # Write results to CSV
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        csv_filename = f"output/lotr_matches_{timestamp}.csv"
        txt_filename = f"output/lotr_report_{timestamp}.txt"
        os.makedirs('output', exist_ok=True)

        # Sort results by similarity
        sorted_results = sorted(self.results_data, key=lambda x: x['similarity'], reverse=True)

        # Get explanation for top match
        top_match = sorted_results[0]
        prompt = f"""Write a creative and compelling 2-3 sentence explanation for why '{top_match['term']}' would make 
        a good company name for: {company_description}

        Here is the description of {top_match['term']} from LOTR:
        {top_match['description']}
        
        Keep the tone professional but playful, and reference the LOTR description in your explanation."""
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}]
            )
            explanation = response.choices[0].message.content
        except Exception as e:
            explanation = f"Could not generate explanation: {str(e)}"
        
        # Write text report
        with open(txt_filename, 'w', encoding='utf-8') as txtfile:
            txtfile.write("=" * 80 + "\n")
            txtfile.write("LOTR COMPANY NAME MATCHER REPORT\n")
            txtfile.write("=" * 80 + "\n\n")
            
            txtfile.write(f"RECOMMENDED NAME: {top_match['term']}\n")
            txtfile.write("-" * 80 + "\n\n")
            
            txtfile.write("COMPANY DESCRIPTION:\n")
            txtfile.write(f"{company_description}\n\n")
            
            txtfile.write("WHY THIS NAME WORKS:\n")
            txtfile.write(f"{explanation}\n\n")
            
            txtfile.write("ALL MATCHES:\n")
            txtfile.write("-" * 80 + "\n")
            
            for result in sorted_results[:top_n]:
                txtfile.write(f"\n{result['term']} - Score: {result['similarity']:.2f}\n")
                txtfile.write(f"Source: {result['webpage']}\n")
                txtfile.write(f"Description: {result['description']}\n")
                txtfile.write("-" * 80 + "\n")
        
        # Write CSV as before
        with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['similarity', 'term', 'webpage', 'description']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sorted_results)
        
        print(f"\nDetailed report saved to {txt_filename}")
        
        return sorted(matches, key=lambda x: x[1], reverse=True)[:top_n]

def main():
    matcher = LOTRCompanyMatcher()
    
    # Get input from user
    company_description = input("Enter your company description (~ 10 words): ")
    # wiki_page = input("Enter the LOTR wiki page URL: ")
    wiki_page = 'https://lotr.fandom.com/wiki/The_Lord_of_the_Rings'          # use example page
    
    matches = matcher.find_matches(company_description, wiki_page)

    print('\n')
    print('-' * 80)
    print('\n')
    print(f"\n\n{matches[0][0]}: {company_description}")
    
    # Get the top match and generate a creative description
    if matches:
        top_term, top_score = matches[0]
        
        # Get the description for the top term from matcher's results
        top_term_data = next(r for r in matcher.results_data if r['term'] == top_term)
        term_description = top_term_data['description']
        
        prompt = f"""Write a creative and compelling 2-3 sentence explanation for why '{top_term}' would make 
        a good company name for: {company_description}

        Here is the description of {top_term} from LOTR:
        {term_description}
        
        Keep the tone professional but playful, and reference the LOTR description in your explanation."""
        
        try:
            response = matcher.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}]
            )
            explanation = response.choices[0].message.content
            print(f"\n{explanation}\n")
        except Exception as e:
            print(f"\nCouldn't generate explanation: {str(e)}")
    
    print("\nTop LOTR-inspired name suggestions from the page:")
    for term, score in matches:
        print(f"{term}: {score:.2f} similarity score")    

if __name__ == "__main__":
    main()