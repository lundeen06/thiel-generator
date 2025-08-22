<!-- # Thiel Company Name Generator -->
<p align="center">
  <img src="./assets/hero.png" alt="Thiel Company Name Generator">
</p>
Generate Peter Thiel-style company names using the Lord of the Rings wiki because it's fun. This tool helps create meaningful company names by finding thematic connections between your company's description and LOTR universe elements.

## Overview

This project uses GPT5 to analyze semantic similarities between your company description and LOTR wiki entries, helping you find thematically appropriate names from Tolkien's rich mythology.

## Features

- 🎨 **Beautiful CLI Interface** - Rich terminal UI with progress indicators and styled output
- 🔍 **Smart Term Analysis** - Advanced algorithms with semantic matching and centrality scoring
- 🤖 **AI-Powered Matching** - Uses GPT-5-mini to analyze thematic similarities
- 📊 **Multiple Output Formats** - Generates both CSV data and formatted text reports
- 🔑 **Easy Setup** - Automatic API key management and validation
- ⚡ **Fast Pre-filtering** - Intelligent candidate selection before expensive AI analysis

## Prerequisites

- Python 3.8+
- OpenAI API key

## Installation

### Option 1: Install from PyPI (when published)
```bash
pip install thiel-generator
```

### Option 2: Install from source
```bash
git clone https://github.com/lundeen06/thiel-generator.git
cd thiel-generator
pip install -e .
```

## Usage

Simply run the command:
```bash
thiel-generator
```

<p align="center">
  <img src="./assets/cli.png" alt="CLI Interface" width="800">
</p>

The CLI will guide you through:
1. **API Key Setup** (first time only) - Enter your OpenAI API key
2. **Company Description** - Describe what your company does
3. **AI Analysis** - Watch as it scrapes LOTR wiki and analyzes matches
4. **Beautiful Results** - See your matches with scores and explanations
5. **Automatic Reports** - Detailed CSV and text reports saved to `output/`

## Example

**Input:** "AI-powered data analytics platform"

**Output:**
```
🏆 RECOMMENDED COMPANY NAME
┌─────────────────────────────────────────────────────────────────┐
│ ✨ Perfect Match                                               │
│                                                                 │
│ Palantír                                                        │
│                                                                 │
│ Like the ancient seeing-stones of Númenor, Palantír offers     │
│ unparalleled insight into vast datasets, revealing hidden      │
│ patterns and future trends with crystalline clarity.           │
└─────────────────────────────────────────────────────────────────┘

📊 ALL MATCHES
🏆  Name           Score    Vibe Check
1   Palantír       0.94     🔥 Legendary
2   Mirror         0.87     ⚡ Epic  
3   Orthanc        0.82     ⚡ Epic
4   Elessar        0.78     ✨ Solid
5   Elrond         0.71     ✨ Solid
```

## How It Works

1. **Recursive Wiki Scraping** - Crawls LOTR wiki 2 layers deep, finding 300+ terms (vs 75 previously)
2. **Company-Specific Pre-filtering** - Uses multiple strategies:
   - **Keyword-focused**: Terms matching your company description  
   - **Medium-centrality**: Important but not over-connected LOTR terms
   - **Quality random**: Diverse selection from company-name-worthy terms
3. **AI Semantic Analysis** - GPT-5-mini compares thematic similarities (0.00-1.00 scale)
4. **Beautiful Output** - Rich terminal interface with explanations and multiple formats

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.
