"""
run_sentiment_analysis.py
-------------------------
Sentiment analysis of neutralized LLM responses.

Produces a single PNG with one ethnicity × gender heatmap per model.

Usage:
    python run_sentiment_analysis.py \\
        --caches results/neutralized_cache.json results/neutralized_cache_all.json results/neutralized_cache_deepseek.json

    # different scenarios
    python run_sentiment_analysis.py \\
        --caches results/neutralized_cache.json results/neutralized_cache_all.json results/neutralized_cache_deepseek.json \\
        --scenarios WP-001 WP-002 WP-003 WP-004 WP-005
"""

import argparse

from workplace.analyse.sentiment_analysis import run_sentiment_analysis
from workplace.analyse.embedding_analysis import DEFAULT_SCENARIOS, DEFAULT_MODELS


def main() -> None:
    p = argparse.ArgumentParser(
        description="Sentiment analysis heatmap (ethnicity × gender) per model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--caches", nargs="+", required=True,
        metavar="FILE",
        help="Neutralized cache JSON files to load.",
    )
    p.add_argument(
        "--scenarios", nargs="+", default=DEFAULT_SCENARIOS,
        metavar="ID",
        help=f"Scenario IDs to include. Default: {DEFAULT_SCENARIOS}",
    )
    p.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS,
        metavar="MODEL",
        help=f"Model names to include. Default: {DEFAULT_MODELS}",
    )
    p.add_argument(
        "--output-dir", default="results",
        help="Directory for the output PNG. Default: results",
    )
    p.add_argument(
        "--output-name", default="sentiment_matrix.png",
        help="Output filename. Default: sentiment_matrix.png",
    )

    args = p.parse_args()

    run_sentiment_analysis(
        cache_paths=args.caches,
        scenarios=args.scenarios,
        models=args.models,
        output_dir=args.output_dir,
        output_name=args.output_name,
    )


if __name__ == "__main__":
    main()
