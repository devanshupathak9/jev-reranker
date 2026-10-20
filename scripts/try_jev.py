"""Try the Jev reranker on a few chunks. Needs TYPESAFE_API_KEY (and JEV_MODEL) in .env.

Usage:
    python scripts/try_jev.py
    python scripts/try_jev.py --query "How do I reset my password?" --chunks "Go to Settings > Security." "Our office is in Berlin."
    python scripts/try_jev.py --prompt "Is this passage about the same topic as the query?"
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from jev_rerank import DEFAULT_PROMPT, JevReranker  # noqa: E402

QUERY = "Does vitamin D reduce the risk of fractures?"
CHUNKS = [
    "The Eiffel Tower was completed in 1889 and is 330 metres tall.",
    "In a trial of 2,686 older adults, vitamin D every four months cut fractures by 22%.",
    "Calcium and vitamin D are both needed for healthy bone density.",
    "Vitamin D is made in the skin when it is exposed to sunlight.",
    "High-dose yearly vitamin D increased falls and fractures in elderly women.",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", default=QUERY)
    parser.add_argument("--chunks", nargs="+", default=CHUNKS)
    parser.add_argument("--top-n", type=int, default=None, help="default: show every chunk")
    parser.add_argument("--threshold", type=float, help="drop chunks scoring below this")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="the yes/no question Jev answers per chunk")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    jev = JevReranker(prompt=args.prompt)  # key + model come from .env
    ranked = jev.rerank(args.query, args.chunks, top_n=args.top_n, threshold=args.threshold)

    print(f"Query:  {args.query}\nPrompt: {args.prompt}\n")
    for r in ranked:
        print(f"  {r.score:.3f}  (input #{r.index})  {r.text}")
    if not ranked:
        print("  no chunk passed the threshold")


if __name__ == "__main__":
    main()
