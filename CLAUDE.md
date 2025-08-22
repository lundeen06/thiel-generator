# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Running the application:**
```bash
python generator.py
```

**Setting up the environment:**
```bash
pip install -r requirements.txt
```

**Environment setup:**
- Requires `.env` file with `OPENAI_API_KEY=your_api_key_here`
- Creates `output/` directory automatically for generated reports

## Architecture

This is a Python application that generates Peter Thiel-style company names using Lord of the Rings wiki content and OpenAI's GPT-5-mini for semantic matching.

**Core Components:**

- `LOTRCompanyMatcher` class: Main application logic with methods for web scraping, semantic analysis, and report generation
- Web scraping: Uses `requests` and `BeautifulSoup` to extract linked terms from LOTR wiki pages
- Semantic matching: Leverages OpenAI GPT-5-mini to score similarity between company descriptions and LOTR terms (0.00-1.00 scale)
- Output generation: Creates both CSV data files and formatted text reports with timestamps

**Key Dependencies:**
- `openai>=1.50.0` for GPT-5-mini API integration
- `beautifulsoup4==4.12.3` for HTML parsing
- `requests==2.31.0` for web scraping
- `python-dotenv==1.0.0` for environment variable management

**Data Flow:**
1. User provides company description via CLI prompt
2. Scrapes LOTR wiki main page for all linked terms
3. For each term, fetches its wiki page description
4. Uses GPT-3.5 to calculate semantic similarity scores
5. Generates timestamped reports in `output/` directory with top matches and explanations

The application focuses on single-word, capitalized LOTR terms and filters out special pages and file links during scraping.