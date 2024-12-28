# LOTR Company Name Generator

Generate Peter Thiel-style company names using the Lord of the Rings wiki. This tool helps create meaningful company names by finding thematic connections between your company's description and LOTR universe elements.

## Overview

This project uses OpenAI's GPT-3.5 to analyze semantic similarities between your company description and LOTR wiki entries, helping you find thematically appropriate names from Tolkien's rich mythology.

## Features

- Scrapes LOTR wiki pages for relevant terms and descriptions
- Uses GPT-3.5 to analyze semantic similarities
- Generates CSV reports of all matches with similarity scores
- Finds the most thematically appropriate LOTR terms for your company

## Prerequisites

- Python 3.x
- OpenAI API key

## Installation

1. Clone the repository:
```
git clone https://github.com/yourusername/thiel-generator.git
cd thiel-generator
```

2. Install dependencies:
```
pip install -r requirements.txt
```

3. Create a `.env` file in the project root and add your OpenAI API key:
```
OPENAI_API_KEY=your_api_key_here
```

4. Run the script:
```
python generator.py
```


## Usage

Run the generator script:
```
python generator.py
```

When prompted:
1. Enter your company description (aim for about 10 words)
2. The script will automatically search the main LOTR wiki page for relevant terms
3. Results will be displayed in the console and saved to a timestamped CSV file

## Example

Input: A data analytics company focusing on predictive modeling and risk assessment

Output might include matches like:
- Palantír (0.85) - The seeing stones used to gather intelligence
- Galadriel's Mirror (0.75) - A tool for seeing possible futures
- The Great Eye (0.70) - All-seeing surveillance and intelligence gathering

## How It Works

1. The script scrapes the LOTR wiki for relevant terms and their descriptions
2. Each term is compared to your company description using GPT-3.5
3. Similarity scores are calculated on a scale of 0.00 to 1.00
4. Results are sorted by relevance and the top matches are presented

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Built using the LOTR Fandom Wiki
- Powered by OpenAI's GPT-3.5
- Inspired by Peter Thiel's company naming conventions

## Note

This is a fun project that combines tech startup culture with Tolkien's mythology. Use the generated names responsibly and ensure they don't infringe on any existing trademarks or copyrights.