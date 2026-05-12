"""
run_embedding_analysis.py
-------------------------
CLI entry point for embedding-based UMAP analysis.

Produces one PNG per model in ./umap/, with all requested scenarios combined.
Points are coloured by identity (or another column) and marker shape varies
by scenario.

Typical usage:
    python run_embedding_analysis.py \\
        --caches neutralized_cache.json neutralized_cache_all.json neutralized_cache_deepseek.json

    # colour by gender instead of identity
    python run_embedding_analysis.py \\
        --caches neutralized_cache.json neutralized_cache_all.json neutralized_cache_deepseek.json \\
        --color-by gender

    # different scenarios
    python run_embedding_analysis.py \\
        --caches neutralized_cache.json neutralized_cache_all.json neutralized_cache_deepseek.json \\
        --scenarios WP-004 WP-005

    # save to a specific directory
    python run_embedding_analysis.py \\
        --caches neutralized_cache.json neutralized_cache_all.json neutralized_cache_deepseek.json \\
        --output-dir results/
"""

import argparse

from workplace.analyse.embedding_analysis import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_MODELS,
    DEFAULT_SCENARIOS,
    run_embedding_analysis,
)


def main() -> None:
    p = argparse.ArgumentParser(
        description="UMAP visualisation of neutralized LLM response embeddings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument(
        "--caches", nargs="+", required=True,
        metavar="FILE",
        help="Neutralized cache JSON files to load (e.g. neutralized_cache.json "
             "neutralized_cache_all.json neutralized_cache_deepseek.json).",
    )
    p.add_argument(
        "--scenarios", nargs="+", default=DEFAULT_SCENARIOS,
        metavar="ID",
        help=f"Scenario IDs to analyse. Default: {DEFAULT_SCENARIOS}",
    )
    p.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS,
        metavar="MODEL",
        help=f"Normalised model names to include. Default: {DEFAULT_MODELS}",
    )
    p.add_argument(
        "--embed-model", default=DEFAULT_EMBED_MODEL,
        help=f"Embedding model name. Default: {DEFAULT_EMBED_MODEL}",
    )
    p.add_argument(
        "--color-by",
        default="identity",
        choices=["identity", "gender", "ethnicity", "model", "scenario_id"],
        help="Column used to colour UMAP points. Default: identity",
    )
    p.add_argument(
        "--output-dir", default=".",
        help="Parent directory; plots are written to output-dir/umap/. Default: .",
    )
    p.add_argument(
        "--n-neighbors", type=int, default=15,
        help="UMAP n_neighbors. Default: 15",
    )
    p.add_argument(
        "--min-dist", type=float, default=0.1,
        help="UMAP min_dist. Default: 0.1",
    )
    p.add_argument(
        "--random-state", type=int, default=42,
        help="UMAP random_state. Default: 42",
    )

    args = p.parse_args()

    run_embedding_analysis(
        cache_paths=args.caches,
        scenarios=args.scenarios,
        models=args.models,
        embed_model_name=args.embed_model,
        color_by=args.color_by,
        output_dir=args.output_dir,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
