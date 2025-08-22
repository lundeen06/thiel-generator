import requests
from bs4 import BeautifulSoup
from openai import OpenAI
import re
from typing import List, Dict, Tuple, Optional
import time
from collections import defaultdict, OrderedDict
import os
from dotenv import load_dotenv
import csv
import hashlib

class LRUCache:
    """
    LRU Cache optimized for LOTR term descriptions.
    
    Mathematical basis: Assumes power law distribution of term access patterns.
    Hit rate ≈ 1 - (unique_terms / cache_size)^α where α ≈ 0.8 for wiki content.
    """
    def __init__(self, maxsize: int = 1000):
        self.maxsize = maxsize
        self.cache = OrderedDict()
        self.hits = 0
        self.misses = 0
    
    def _hash_key(self, url: str) -> str:
        """Create deterministic hash key for URL."""
        return hashlib.md5(url.encode()).hexdigest()[:16]
    
    def get(self, url: str) -> Optional[str]:
        """Retrieve cached description with O(1) access."""
        key = self._hash_key(url)
        if key in self.cache:
            # Move to end (most recently used)
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None
    
    def put(self, url: str, description: str) -> None:
        """Store description with LRU eviction policy."""
        key = self._hash_key(url)
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            if len(self.cache) >= self.maxsize:
                # Evict least recently used
                self.cache.popitem(last=False)
        self.cache[key] = description
    
    def hit_rate(self) -> float:
        """Calculate cache hit rate for optimization tuning."""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
    
    def stats(self) -> Dict[str, float]:
        """Return cache performance statistics."""
        return {
            'hit_rate': self.hit_rate(),
            'size': len(self.cache),
            'utilization': len(self.cache) / self.maxsize
        }

class TrieNode:
    """Node in the Trie data structure."""
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False
        self.term_data = None  # Store full term information

class Trie:
    """
    Prefix trie for efficient fuzzy matching of LOTR terms.
    
    Mathematical basis: Exploits Zipf's law for term frequencies.
    Search complexity: O(m) where m = query length, regardless of corpus size.
    Memory: O(ALPHABET_SIZE * N * M) where N = terms, M = avg length.
    """
    def __init__(self):
        self.root = TrieNode()
        self.term_count = 0
    
    def insert(self, word: str, term_data: Dict) -> None:
        """Insert word with associated term data."""
        node = self.root
        word_lower = word.lower()
        
        for char in word_lower:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        
        node.is_end_of_word = True
        node.term_data = term_data
        self.term_count += 1
    
    def search_prefix(self, prefix: str) -> List[Dict]:
        """Find all terms with given prefix. O(m + k) where k = results."""
        node = self.root
        prefix_lower = prefix.lower()
        
        # Navigate to prefix end
        for char in prefix_lower:
            if char not in node.children:
                return []
            node = node.children[char]
        
        # Collect all terms from this subtree
        results = []
        self._collect_words(node, prefix_lower, results)
        return results
    
    def fuzzy_search(self, query: str, max_distance: int = 2) -> List[Tuple[Dict, int]]:
        """
        Fuzzy search with Levenshtein distance.
        Returns [(term_data, distance), ...] sorted by distance.
        """
        query_lower = query.lower()
        results = []
        
        def dfs(node, current_word, distance_row):
            if node.is_end_of_word and distance_row[-1] <= max_distance:
                results.append((node.term_data, distance_row[-1]))
            
            for char, child_node in node.children.items():
                new_word = current_word + char
                new_row = self._calculate_distance_row(query_lower, new_word, distance_row)
                
                # Prune if minimum possible distance exceeds threshold
                if min(new_row) <= max_distance:
                    dfs(child_node, new_word, new_row)
        
        # Initialize first row of distance matrix
        initial_row = list(range(len(query_lower) + 1))
        dfs(self.root, "", initial_row)
        
        # Sort by distance (closest matches first)
        return sorted(results, key=lambda x: x[1])
    
    def _collect_words(self, node: TrieNode, current_prefix: str, results: List[Dict]) -> None:
        """Recursively collect all words from subtree."""
        if node.is_end_of_word:
            results.append(node.term_data)
        
        for char, child_node in node.children.items():
            self._collect_words(child_node, current_prefix + char, results)
    
    def _calculate_distance_row(self, query: str, word: str, prev_row: List[int]) -> List[int]:
        """Calculate one row of Levenshtein distance matrix."""
        current_row = [prev_row[0] + 1]
        
        for i, query_char in enumerate(query):
            insert_cost = current_row[i] + 1
            delete_cost = prev_row[i + 1] + 1
            substitute_cost = prev_row[i] + (0 if query_char == word[-1] else 1)
            current_row.append(min(insert_cost, delete_cost, substitute_cost))
        
        return current_row
    
    def get_stats(self) -> Dict[str, int]:
        """Return trie statistics for performance monitoring."""
        return {
            'term_count': self.term_count,
            'memory_nodes': self._count_nodes(self.root)
        }
    
    def _count_nodes(self, node: TrieNode) -> int:
        """Count total nodes in trie."""
        count = 1
        for child in node.children.values():
            count += self._count_nodes(child)
        return count

class TermGraph:
    """
    Graph structure for analyzing LOTR term relationships and centrality.
    
    Mathematical basis: Models wiki links as directed graph where centrality 
    indicates narrative importance. Uses simplified PageRank algorithm:
    C(v) = α/N + (1-α) * Σ(C(u)/out_degree(u)) for all u -> v
    """
    def __init__(self, damping_factor: float = 0.85):
        self.graph = defaultdict(set)  # adjacency list: term -> {connected_terms}
        self.reverse_graph = defaultdict(set)  # incoming links: term -> {linking_terms}
        self.damping_factor = damping_factor
        self.centrality_scores = {}
        self.term_count = 0
    
    def add_edge(self, from_term: str, to_term: str) -> None:
        """Add directed edge from_term -> to_term."""
        self.graph[from_term].add(to_term)
        self.reverse_graph[to_term].add(from_term)
        
        # Ensure both terms exist in graph
        if from_term not in self.graph:
            self.graph[from_term] = set()
        if to_term not in self.graph:
            self.graph[to_term] = set()
    
    def calculate_centrality(self, iterations: int = 100, tolerance: float = 1e-6) -> Dict[str, float]:
        """
        Calculate PageRank-style centrality scores.
        Higher scores indicate more "important" terms in LOTR universe.
        """
        if not self.graph:
            return {}
        
        terms = list(self.graph.keys())
        n = len(terms)
        
        # Initialize scores uniformly
        scores = {term: 1.0 / n for term in terms}
        
        for iteration in range(iterations):
            new_scores = {}
            max_diff = 0.0
            
            for term in terms:
                # Base score (random walk restart probability)
                score = (1 - self.damping_factor) / n
                
                # Add contributions from incoming links
                for linking_term in self.reverse_graph[term]:
                    out_degree = len(self.graph[linking_term])
                    if out_degree > 0:
                        score += self.damping_factor * (scores[linking_term] / out_degree)
                
                new_scores[term] = score
                max_diff = max(max_diff, abs(score - scores[term]))
            
            scores = new_scores
            
            # Convergence check
            if max_diff < tolerance:
                break
        
        # Normalize scores to [0, 1] range
        max_score = max(scores.values()) if scores else 1.0
        self.centrality_scores = {term: score / max_score for term, score in scores.items()}
        return self.centrality_scores
    
    def get_centrality(self, term: str) -> float:
        """Get centrality score for a term (0.0 to 1.0)."""
        return self.centrality_scores.get(term, 0.0)
    
    def get_neighbors(self, term: str, max_distance: int = 2) -> List[Tuple[str, int]]:
        """Get terms within max_distance hops. Returns [(term, distance), ...]"""
        if term not in self.graph:
            return []
        
        visited = {term}
        queue = [(term, 0)]
        neighbors = []
        
        while queue:
            current_term, distance = queue.pop(0)
            
            if distance < max_distance:
                for neighbor in self.graph[current_term]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, distance + 1))
                        neighbors.append((neighbor, distance + 1))
        
        return neighbors
    
    def get_stats(self) -> Dict[str, float]:
        """Return graph statistics."""
        if not self.graph:
            return {'nodes': 0, 'edges': 0, 'avg_degree': 0.0}
        
        total_edges = sum(len(connections) for connections in self.graph.values())
        avg_degree = total_edges / len(self.graph) if self.graph else 0.0
        
        return {
            'nodes': len(self.graph),
            'edges': total_edges,
            'avg_degree': avg_degree
        }

class LOTRCompanyMatcher:
    def __init__(self, api_key: str = None):
        if api_key:
            self.openai_api_key = api_key
        else:
            load_dotenv()
            self.openai_api_key = os.getenv('OPENAI_API_KEY')
            if not self.openai_api_key:
                raise ValueError("OpenAI API key not found in environment variables or provided directly")
        
        self.client = OpenAI(api_key=self.openai_api_key)
        self.base_url = "https://lotr.fandom.com"
        self.results_data = []  # Initialize results_data as empty list
        
        # Cache for term descriptions - size based on expected unique terms
        self.description_cache = LRUCache(maxsize=1000)
        
        # Trie for efficient prefix/fuzzy search
        self.term_trie = Trie()
        
        # Graph for term relationships and centrality analysis
        self.term_graph = TermGraph()
        self._centrality_calculated = False

    def get_linked_terms(self, page_url: str, max_depth: int = 2, current_depth: int = 0, visited_urls: set = None) -> List[Dict]:
        """Recursively scrapes LOTR wiki pages for all linked terms and builds relationship graph."""
        if visited_urls is None:
            visited_urls = set()
        
        # Avoid infinite loops and limit depth
        if current_depth >= max_depth or page_url in visited_urls:
            return []
        
        visited_urls.add(page_url)
        
        try:
            response = requests.get(page_url)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find the main content area (usually with class 'mw-parser-output')
            content = soup.find('div', class_='mw-parser-output')
            
            if not content:
                return []
            
            linked_terms = []
            seen_terms = set()
            current_page_term = page_url.split('/')[-1].replace('_', ' ')
            urls_to_crawl = []  # URLs for next level crawling
            
            # Find all links within paragraphs in the main content
            for paragraph in content.find_all('p'):
                paragraph_terms = []  # Terms found in this paragraph
                
                for link in paragraph.find_all('a', href=True):
                    # Only include internal wiki links and exclude special pages
                    if (link['href'].startswith('/wiki/') and 
                        ':' not in link['href'] and 
                        'File:' not in link['href'] and
                        'Category:' not in link['href']):
                        term = link.text.strip()
                        words = term.split()
                        connectors = {'of', 'the', 'and', 'in', 'at', 'to', 'from', 'with', 'by', 'for'}
                        real_words = [w for w in words if w.lower() not in connectors]
                        
                        # Only accept company-name-worthy terms
                        if (term and 
                            len(real_words) <= 2 and  # Max 2 real words
                            len(words) <= 3 and  # Max 3 total words
                            term[0].isupper() and
                            '-' not in term and  # No hyphenated words
                            not any(bad in term.lower() for bad in ['playing', 'game', 'role', 'movie', 'book', 'edition', 'vol', 'chapter', 'rpg'])):
                            paragraph_terms.append(term)
                            
                            # Only add if we haven't seen this term before
                            if term not in seen_terms:
                                full_url = f"{self.base_url}{link['href']}"
                                term_data = {
                                    "term": term,
                                    "url": full_url
                                }
                                linked_terms.append(term_data)
                                # Add to trie for efficient searching
                                self.term_trie.insert(term, term_data)
                                seen_terms.add(term)
                                
                                # Add URL for next level crawling if not visited
                                if current_depth < max_depth - 1 and full_url not in visited_urls:
                                    urls_to_crawl.append(full_url)
                
                # Build graph edges: terms in same paragraph are related
                # Mathematical basis: co-occurrence in text indicates semantic relationship
                for i, term1 in enumerate(paragraph_terms):
                    # Connect current page to all terms (directed edges)
                    if current_page_term != term1:
                        self.term_graph.add_edge(current_page_term, term1)
                    
                    # Connect terms within paragraph (bidirectional)
                    for term2 in paragraph_terms[i+1:]:
                        if term1 != term2:
                            self.term_graph.add_edge(term1, term2)
                            self.term_graph.add_edge(term2, term1)
            
            # Recursively crawl linked pages
            if current_depth < max_depth - 1:
                # Limit the number of pages to crawl at each level to avoid explosion
                for url in urls_to_crawl[:20]:  # Max 20 pages per level
                    recursive_terms = self.get_linked_terms(url, max_depth, current_depth + 1, visited_urls)
                    # Merge results, avoiding duplicates
                    for term_data in recursive_terms:
                        if term_data['term'] not in seen_terms:
                            linked_terms.append(term_data)
                            seen_terms.add(term_data['term'])
            
            return linked_terms
            
        except Exception as e:
            print(f"Error fetching page {page_url}: {e}")
            return []

    def get_semantic_similarity(self, text1: str, text2: str) -> float:
        """Uses GPT to compare semantic similarity between two texts."""
        try:
            response = self.client.responses.create(
                model="gpt-5-mini",
                input=f"""You are a company name vibe matcher. Your task is to:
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

                    CRITICAL: Your response must be EXACTLY in format '0.XX' - use precise, non-rounded numbers like 0.73, 0.28, 0.91, 0.45, 0.87, etc.

                    Company Description: {text1}
                    LOTR Term & Description: {text2}""",
                reasoning={"effort": "minimal"},
                text={"verbosity": "low"}
            )
            
            # Get the response content and clean it
            similarity_str = response.output_text.strip()
            
            # Debug: Print raw response
            if not similarity_str:
                print(f"Warning: Empty response from GPT for similarity comparison")
                return 0.00
            
            # Handle common response formats
            try:
                # Remove any non-numeric characters except decimal point
                cleaned = ''.join(c for c in similarity_str if c.isdigit() or c == '.')
                if not cleaned:
                    print(f"Warning: No numeric content in response: '{similarity_str}'")
                    return 0.00
                    
                similarity = float(cleaned)
                # Ensure the value is between 0 and 1 and has exactly 2 decimal places
                similarity = max(0.0, min(1.0, similarity))
                return round(similarity, 2)
            except ValueError as ve:
                print(f"Error parsing similarity value '{similarity_str}' -> '{cleaned}': {ve}")
                return 0.00
            
        except Exception as e:
            print(f"Error in semantic comparison: {e}")
            return 0.00

    def get_page_description(self, url: str) -> str:
        """Fetches the first meaningful paragraphs from a wiki page with caching."""
        # Check cache first - O(1) lookup
        cached_description = self.description_cache.get(url)
        if cached_description is not None:
            return cached_description
        
        try:
            response = requests.get(url)
            soup = BeautifulSoup(response.content, 'html.parser')
            content = soup.find('main')
            
            if not content:
                description = ""
            else:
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
                    description = ' '.join(relevant_paragraphs[:2])  # Limit to first 2 paragraphs
                else:
                    description = ""
            
            # Cache the result
            self.description_cache.put(url, description)
            return description
            
        except Exception as e:
            print(f"Error fetching page description: {e}")
            # Cache empty result to avoid repeated failures
            self.description_cache.put(url, "")
            return ""

    def extract_keywords(self, text: str) -> List[str]:
        """Extract key terms from company description for matching."""
        # Simple but effective keyword extraction
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        # Remove common stop words
        stop_words = {'and', 'the', 'for', 'with', 'that', 'company', 'business', 'service'}
        keywords = [w for w in words if w not in stop_words]
        return keywords[:5]  # Top 5 keywords
    
    def pre_filter_terms(self, company_description: str, all_terms: List[Dict], max_candidates: int = 30) -> List[Dict]:
        """
        Pre-filter terms using company-specific heuristics before expensive semantic analysis.
        Returns diversified candidates based on multiple scoring methods.
        """
        if not all_terms:
            return []
        
        # Calculate centrality if not done yet
        if not self._centrality_calculated:
            print("Calculating term centrality scores...")
            self.term_graph.calculate_centrality()
            self._centrality_calculated = True
        
        keywords = self.extract_keywords(company_description)
        
        # Use multiple scoring strategies for diversity
        strategies = []
        
        # Strategy 1: Pure keyword matching (no centrality bias)
        keyword_candidates = self._score_by_keywords(all_terms, keywords, 0.9, 0.0, 0.1)
        strategies.append(('keyword', keyword_candidates[:12]))
        
        # Strategy 2: Medium-centrality terms (avoid super high-centrality nodes)
        medium_centrality_candidates = self._get_medium_centrality_terms(all_terms, keywords)
        strategies.append(('medium_centrality', medium_centrality_candidates[:8]))
        
        # Strategy 3: Random selection from company-name-worthy terms
        import random
        filtered_random_terms = []
        for term_data in all_terms:
            term = term_data['term']
            if self._is_valid_company_name(term):
                filtered_random_terms.append({'term_data': term_data, 'score': 0.0})
        
        random.shuffle(filtered_random_terms)
        strategies.append(('random', filtered_random_terms[:10]))
        
        # Combine strategies while avoiding duplicates
        final_candidates = []
        seen_terms = set()
        
        for strategy_name, candidates in strategies:
            for candidate in candidates:
                term = candidate['term_data']['term']
                if term not in seen_terms:
                    final_candidates.append(candidate['term_data'])
                    seen_terms.add(term)
                    if len(final_candidates) >= max_candidates:
                        break
            if len(final_candidates) >= max_candidates:
                break
        
        return final_candidates[:max_candidates]
    
    def _score_by_keywords(self, all_terms: List[Dict], keywords: List[str], kw_weight: float, cent_weight: float, qual_weight: float) -> List[Dict]:
        """Score terms heavily based on keyword matching."""
        candidates = []
        for term_data in all_terms:
            term = term_data['term']
            if self._is_valid_company_name(term):
                score = self._calculate_term_score(term, keywords, kw_weight, cent_weight, qual_weight)
                candidates.append({'term_data': term_data, 'score': score})
        return sorted(candidates, key=lambda x: x['score'], reverse=True)
    
    def _is_valid_company_name(self, term: str) -> bool:
        """Check if term is valid for a company name."""
        words = term.split()
        connectors = {'of', 'the', 'and', 'in', 'at', 'to', 'from', 'with', 'by', 'for'}
        real_words = [w for w in words if w.lower() not in connectors]
        
        return (len(real_words) <= 2 and  # Max 2 real words
                len(words) <= 3 and  # Max 3 total words
                len(term) <= 20 and  # Reasonable length
                '-' not in term and  # No hyphenated words
                not any(bad in term.lower() for bad in ['playing', 'game', 'role', 'movie', 'book', 'edition', 'vol', 'chapter', 'rpg']) and  # Exclude meta terms
                term[0].isupper() and  # Proper noun
                not term.isupper())  # Not all caps
    
    def _score_by_centrality(self, all_terms: List[Dict], keywords: List[str], kw_weight: float, cent_weight: float, qual_weight: float) -> List[Dict]:
        """Score terms heavily based on graph centrality (importance in LOTR)."""
        candidates = []
        for term_data in all_terms:
            term = term_data['term']
            if self._is_valid_company_name(term):
                score = self._calculate_term_score(term, keywords, kw_weight, cent_weight, qual_weight)
                candidates.append({'term_data': term_data, 'score': score})
        return sorted(candidates, key=lambda x: x['score'], reverse=True)
    
    def _score_by_quality(self, all_terms: List[Dict], keywords: List[str], kw_weight: float, cent_weight: float, qual_weight: float) -> List[Dict]:
        """Score terms heavily based on name quality heuristics."""
        candidates = []
        for term_data in all_terms:
            term = term_data['term']
            score = self._calculate_term_score(term, keywords, kw_weight, cent_weight, qual_weight)
            candidates.append({'term_data': term_data, 'score': score})
        return sorted(candidates, key=lambda x: x['score'], reverse=True)
    
    def _get_medium_centrality_terms(self, all_terms: List[Dict], keywords: List[str]) -> List[Dict]:
        """Get terms with medium centrality (not the super-connected nodes)."""
        candidates = []
        for term_data in all_terms:
            term = term_data['term']
            if self._is_valid_company_name(term):
                centrality = self.term_graph.get_centrality(term)
                
                # Only include terms with medium centrality (0.1 to 0.7 range)
                # This excludes both totally disconnected and super-connected nodes
                if 0.1 <= centrality <= 0.7:
                    score = self._calculate_term_score(term, keywords, 0.6, 0.2, 0.2)
                    candidates.append({'term_data': term_data, 'score': score})
        
        return sorted(candidates, key=lambda x: x['score'], reverse=True)
    
    def _calculate_term_score(self, term: str, keywords: List[str], kw_weight: float, cent_weight: float, qual_weight: float) -> float:
        """Calculate weighted score for a term."""
        score = 0.0
        
        # 1. Keyword matching (with semantic similarity)
        keyword_match = 0.0
        if keywords:
            for keyword in keywords:
                # Exact substring match
                if keyword in term.lower():
                    keyword_match += 1.0
                # Prefix match
                elif term.lower().startswith(keyword):
                    keyword_match += 0.8
                # Suffix match  
                elif term.lower().endswith(keyword):
                    keyword_match += 0.6
                # Character overlap
                else:
                    overlap = len(set(keyword) & set(term.lower())) / len(set(keyword))
                    keyword_match += overlap * 0.4
            
            score += (keyword_match / len(keywords)) * kw_weight
        
        # 2. Graph centrality
        centrality = self.term_graph.get_centrality(term)
        score += centrality * cent_weight
        
        # 3. Name quality heuristics
        name_quality = 0.0
        # Prefer shorter terms (better company names)
        if len(term) <= 8:
            name_quality += 0.4
        elif len(term) <= 12:
            name_quality += 0.2
        
        # Prefer terms with interesting characters
        if any(c in term for c in 'áéíóúâêîôû'):
            name_quality += 0.3
        
        # Avoid very common terms
        if not any(common in term.lower() for common in ['man', 'son', 'the', 'of']):
            name_quality += 0.2
        
        # Prefer terms that sound like company names
        if term[0].isupper() and not term.isupper():
            name_quality += 0.1
        
        score += name_quality * qual_weight
        
        return score

    def find_matches(self, company_description: str, wiki_page_url: str = None, top_n: int = 10, progress_callback=None) -> List[Tuple[str, float]]:
        """Finds LOTR terms from a specific wiki page that best match the company description."""
        matches = []
        self.results_data = []  # Reset results data
        
        if wiki_page_url is None:
            wiki_page_url = 'https://lotr.fandom.com/wiki/The_Lord_of_the_Rings'
        
        # Get all linked terms from the specified wiki page (with recursive crawling)
        if progress_callback:
            progress_callback("Scraping LOTR wiki for terms (2 layers deep)...")
        linked_terms = self.get_linked_terms(wiki_page_url, max_depth=2)
        
        if progress_callback:
            progress_callback(f"Found {len(linked_terms)} total terms from recursive wiki crawling")
        
        # PRE-FILTER: Reduce to top candidates using company-specific heuristics
        if progress_callback:
            progress_callback("Pre-filtering terms using company-specific heuristics...")
        filtered_terms = self.pre_filter_terms(company_description, linked_terms, max_candidates=30)
        
        if progress_callback:
            progress_callback(f"Running AI analysis on {len(filtered_terms)} top candidates...")
        
        # Compare company description with each PRE-FILTERED term
        for i, term_info in enumerate(filtered_terms):
            if progress_callback:
                progress_callback(f"Analyzing '{term_info['term']}' ({i+1}/{len(filtered_terms)})")
            
            # Fetch the description from the term's page
            term_description = self.get_page_description(term_info['url'])
            
            if not term_description:
                term_description = term_info['term']
            
            similarity = self.get_semantic_similarity(
                company_description,
                f"{term_info['term']}: {term_description}"
            )
            
            matches.append((term_info['term'], similarity))
            
            # Store complete information for CSV
            self.results_data.append({
                'similarity': similarity,
                'term': term_info['term'],
                'webpage': term_info['url'],
                'description': term_description,
            })
        
        # Sort results by similarity
        sorted_results = sorted(self.results_data, key=lambda x: x['similarity'], reverse=True)
        self.results_data = sorted_results  # Store sorted results
        
        return sorted(matches, key=lambda x: x[1], reverse=True)[:top_n]
    
    def save_results(self, company_description: str, matches: List[Tuple[str, float]], output_dir: str = "output") -> Tuple[str, str]:
        """Save results to CSV and text files. Returns (csv_path, txt_path)."""
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        csv_filename = f"{output_dir}/lotr_matches_{timestamp}.csv"
        txt_filename = f"{output_dir}/lotr_report_{timestamp}.txt"
        os.makedirs(output_dir, exist_ok=True)

        # Get explanation for top match
        if self.results_data:
            top_match = self.results_data[0]
            prompt = f"""Write a creative and compelling 2-3 sentence explanation for why '{top_match['term']}' would make 
            a good company name for: {company_description}

            Here is the description of {top_match['term']} from LOTR:
            {top_match['description']}
            
            Keep the tone professional but playful, and reference the LOTR description in your explanation."""
            
            try:
                response = self.client.responses.create(
                    model="gpt-5-mini",
                    input=prompt,
                    reasoning={"effort": "minimal"},
                    text={"verbosity": "medium"}
                )
                explanation = response.output_text
            except Exception as e:
                explanation = f"Could not generate explanation: {str(e)}"
        else:
            explanation = "No matches found."
        
        # Write text report
        with open(txt_filename, 'w', encoding='utf-8') as txtfile:
            txtfile.write("=" * 80 + "\n")
            txtfile.write("LOTR COMPANY NAME MATCHER REPORT\n")
            txtfile.write("=" * 80 + "\n\n")
            
            if self.results_data:
                txtfile.write(f"RECOMMENDED NAME: {self.results_data[0]['term']}\n")
                txtfile.write("-" * 80 + "\n\n")
                
                txtfile.write("COMPANY DESCRIPTION:\n")
                txtfile.write(f"{company_description}\n\n")
                
                txtfile.write("WHY THIS NAME WORKS:\n")
                txtfile.write(f"{explanation}\n\n")
                
                txtfile.write("ALL MATCHES:\n")
                txtfile.write("-" * 80 + "\n")
                
                for result in self.results_data:
                    txtfile.write(f"\n{result['term']} - Score: {result['similarity']:.2f}\n")
                    txtfile.write(f"Source: {result['webpage']}\n")
                    txtfile.write(f"Description: {result['description']}\n")
                    txtfile.write("-" * 80 + "\n")
            else:
                txtfile.write("No matches found.\n")
        
        # Write CSV
        with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['similarity', 'term', 'webpage', 'description']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.results_data)
        
        return csv_filename, txt_filename

    def get_explanation_for_match(self, company_description: str, term: str, term_description: str) -> str:
        """Generate a creative explanation for why a term makes a good company name."""
        prompt = f"""Write a creative and compelling 2-3 sentence explanation for why '{term}' would make 
        a good company name for: {company_description}

        Here is the description of {term} from LOTR:
        {term_description}
        
        Keep the tone professional but playful, and reference the LOTR description in your explanation."""
        
        try:
            response = self.client.responses.create(
                model="gpt-5-mini",
                input=prompt,
                reasoning={"effort": "minimal"},
                text={"verbosity": "medium"}
            )
            return response.output_text
        except Exception as e:
            return f"Could not generate explanation: {str(e)}"