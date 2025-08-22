import os
import click
from rich.console import Console
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import print as rprint
from rich.rule import Rule
from dotenv import load_dotenv, set_key
import time
import sys

from .core import LOTRCompanyMatcher

console = Console()

BANNER = """
╭─────────────────────────────────────────────────────────────────╮
│  🧙 THIEL GENERATOR - LOTR Company Name Matcher 🧙               │
│                                                                 │ 
│  Generate Peter Thiel-style company names using                 │
│  Lord of the Rings wiki content and AI semantic matching        │
╰─────────────────────────────────────────────────────────────────╯
"""

def show_banner():
    """Display the application banner."""
    console.print(BANNER, style="bold cyan")

def setup_api_key() -> str:
    """Setup OpenAI API key with validation."""
    # Try multiple locations for .env file
    env_paths = [
        os.path.expanduser("~/.thiel-generator.env"),  # Home directory
        ".env",  # Current directory
        os.path.join(os.path.dirname(__file__), ".env")  # Package directory
    ]
    
    # Load from any existing .env file
    for env_path in env_paths:
        if os.path.exists(env_path):
            load_dotenv(env_path)
            break
    
    api_key = os.getenv('OPENAI_API_KEY')
    
    if not api_key:
        console.print("\n🔑 [bold red]OpenAI API Key Setup Required[/bold red]")
        console.print("\nTo use Thiel Generator, you need to provide your OpenAI API key.")
        console.print("You can get one from: [link=https://platform.openai.com/api-keys]https://platform.openai.com/api-keys[/link]")
        
        api_key = Prompt.ask("\n[bold yellow]Enter your OpenAI API key[/bold yellow]", password=True)
        
        if not api_key.strip():
            console.print("[bold red]❌ API key cannot be empty![/bold red]")
            raise click.Abort()
        
        # Save to home directory .env file for persistence
        env_path = os.path.expanduser("~/.thiel-generator.env")
        if os.path.exists(env_path):
            set_key(env_path, "OPENAI_API_KEY", api_key)
        else:
            with open(env_path, 'w') as f:
                f.write(f"OPENAI_API_KEY={api_key}\n")
        
        console.print(f"\n[bold green]✅ API key saved to {env_path}[/bold green]")
    
    return api_key

def validate_api_key(api_key: str) -> bool:
    """Validate the OpenAI API key by making a test request."""
    try:
        # Quick validation - try to create a matcher instance
        matcher = LOTRCompanyMatcher(api_key=api_key)
        return True
    except Exception as e:
        console.print(f"[bold red]❌ API key validation failed: {str(e)}[/bold red]")
        return False

def display_results(matches, company_description, matcher):
    """Display results in a beautiful format."""
    if not matches:
        console.print("\n[bold red]❌ No matches found! Try a different description.[/bold red]")
        return
    
    # Get the top match details
    top_term, top_score = matches[0]
    top_result = next(r for r in matcher.results_data if r['term'] == top_term)
    
    # Generate explanation
    with console.status("✨ Generating creative explanation...", spinner="dots"):
        explanation = matcher.get_explanation_for_match(
            company_description, 
            top_term, 
            top_result['description']
        )
    
    console.print("\n")
    console.print(Rule("🏆 RECOMMENDED COMPANY NAME", style="bold gold1"))
    
    # Main recommendation panel
    recommendation_text = f"[bold bright_cyan]{top_term}[/bold bright_cyan]\n\n"
    recommendation_text += f"[italic]{explanation}[/italic]"
    
    console.print(Panel(
        recommendation_text,
        title="✨ Perfect Match",
        title_align="left",
        border_style="gold1",
        padding=(1, 2)
    ))
    
    # All matches table
    console.print("\n")
    console.print(Rule("📊 ALL MATCHES", style="bold blue"))
    
    table = Table(show_header=True, header_style="bold magenta", box=None)
    table.add_column("🏆", style="bold", width=3)
    table.add_column("Name", style="bold cyan", min_width=15)
    table.add_column("Score", style="bold green", justify="center", width=8)
    table.add_column("Vibe Check", style="italic", min_width=20)
    
    for i, (term, score) in enumerate(matches[:10], 1):
        # Score-based vibe description
        if score >= 0.80:
            vibe = "🔥 Legendary"
        elif score >= 0.65:
            vibe = "⚡ Epic"
        elif score >= 0.50:
            vibe = "✨ Solid"
        elif score >= 0.35:
            vibe = "💡 Interesting"
        else:
            vibe = "🤔 Meh"
        
        table.add_row(
            f"{i}",
            term,
            f"{score:.2f}",
            vibe
        )
    
    console.print(table)

@click.command()
@click.option('--description', '-d', help='Company description (will prompt if not provided)')
@click.option('--wiki-url', '-w', help='Custom LOTR wiki page URL (optional)')
@click.option('--top-n', '-n', default=10, help='Number of matches to show (default: 10)')
@click.option('--output-dir', '-o', default='output', help='Output directory for reports (default: output)')
@click.option('--no-save', is_flag=True, help='Skip saving results to files')
def main(description, wiki_url, top_n, output_dir, no_save):
    """
    🧙‍♂️ Generate Peter Thiel-style company names using LOTR content.
    
    This tool scrapes the Lord of the Rings wiki, analyzes terms using AI,
    and finds the perfect epic name for your company based on thematic similarity.
    """
    show_banner()
    
    try:
        # Setup and validate API key
        api_key = setup_api_key()
        
        if not validate_api_key(api_key):
            console.print("[bold red]Please check your API key and try again.[/bold red]")
            raise click.Abort()
        
        # Get company description
        if not description:
            console.print("\n")
            console.print(Rule("📝 DESCRIBE YOUR COMPANY", style="bold yellow"))
            console.print("\n[dim]Examples:[/dim]")
            console.print("[dim]• 'AI-powered data analytics platform'[/dim]")
            console.print("[dim]• 'Sustainable energy storage solutions'[/dim]")
            console.print("[dim]• 'Social media management software'[/dim]")
            
            description = Prompt.ask("\n[bold yellow]What does your company do?[/bold yellow]")
            
            if not description.strip():
                console.print("[bold red]❌ Company description cannot be empty![/bold red]")
                raise click.Abort()
        
        # Initialize matcher
        console.print("\n🚀 [bold green]Initializing LOTR Company Matcher...[/bold green]")
        matcher = LOTRCompanyMatcher(api_key=api_key)
        
        # Progress tracking
        progress_messages = []
        
        def progress_callback(message):
            progress_messages.append(message)
            console.print(f"[dim]→[/dim] {message}")
        
        # Find matches with progress
        console.print(f"\n🔍 [bold blue]Searching for matches for: '{description}'[/bold blue]")
        console.print()
        
        matches = matcher.find_matches(
            description, 
            wiki_url, 
            top_n=top_n,
            progress_callback=progress_callback
        )
        
        # Display results
        display_results(matches, description, matcher)
        
        # Save results (unless --no-save flag is used)
        if not no_save and matches:
            console.print("\n")
            console.print(Rule("💾 SAVING RESULTS", style="bold purple"))
            
            with console.status("💾 Saving detailed reports...", spinner="dots"):
                csv_path, txt_path = matcher.save_results(description, matches, output_dir)
            
            console.print(f"\n[bold green]✅ Results saved:[/bold green]")
            console.print(f"  📊 Data: [link=file://{os.path.abspath(csv_path)}]{csv_path}[/link]")
            console.print(f"  📄 Report: [link=file://{os.path.abspath(txt_path)}]{txt_path}[/link]")
        
        # Final message
        console.print("\n")
        console.print(Panel(
            "[bold bright_green]🎉 Name generation complete![/bold bright_green]\n\n"
            "May your company be as legendary as Middle-earth! 🧙‍♂️⚡",
            border_style="bright_green",
            padding=(1, 2)
        ))
        
    except KeyboardInterrupt:
        console.print("\n\n[bold red]❌ Process interrupted by user[/bold red]")
        sys.exit(1)
    except click.Abort:
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[bold red]❌ Unexpected error: {str(e)}[/bold red]")
        console.print("\n[dim]If this persists, please report the issue at:")
        console.print("https://github.com/lundeen06/thiel-generator/issues[/dim]")
        sys.exit(1)

if __name__ == '__main__':
    main()