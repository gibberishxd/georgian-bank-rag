"""Command-line search: shows which chunks a question retrieves.

    python -m app.search "რა არის ვადიანი ანაბრის მინიმალური შენატანი?"
    python -m app.search "..." --model e5-large -k 3
    python -m app.search "..." --all-models
"""
import argparse

from app.config import EMBED_MODEL, TOP_K
from app.embeddings import MODELS
from app.retrieval import search


def show(question: str, model: str, k: int) -> None:
    print(f"\n=== {model} | top {k} ===")
    for rank, hit in enumerate(search(question, model, k), start=1):
        image = "  [from image]" if hit.from_image else ""
        print(f"{rank}. score={hit.score:.3f}  {hit.title} — {hit.section}{image}")
        print(f"   {hit.url}")
        print("   " + hit.content[:200].replace("\n", " / "))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--model", default=EMBED_MODEL, choices=list(MODELS))
    parser.add_argument("-k", type=int, default=TOP_K)
    parser.add_argument("--all-models", action="store_true")
    args = parser.parse_args()
    for model in (MODELS if args.all_models else [args.model]):
        show(args.question, model, args.k)


if __name__ == "__main__":
    main()
