"""Use the chatbot in the terminal, without the web page. Run from the backend folder:

    python -m app.cli                                             # chat
    python -m app.cli --question "What destroys entanglement?"    # one question
    python -m app.cli --provider groq
"""
import argparse
import sys
from pathlib import Path

from .config import DEFAULT_PROVIDER, PROVIDERS
from .services.chatbot import DEFAULT_TOP_K, NOT_FOUND, Chatbot
from .services.hybrid_search import DEFAULT_BM25_INDEX, DEFAULT_DENSE_INDEX, HybridSearcher
from .services.llm import LLMError, OnlineLLM


def print_sources(result: dict):
    if result["sources"]:
        print("\nSources:")
        for source in result["sources"]:
            print(f"  [{source['number']}] {source['title'] or 'Untitled'}  ({source['chunk_id']})")
    elif NOT_FOUND not in result["answer"]:
        print("\nWarning: this answer has no citations, so it cannot be checked.")
    if result["invalid_citations"]:
        print(f"\nWarning: the answer cites passages that do not exist: {result['invalid_citations']}")


def answer_and_print(chatbot: Chatbot, question: str):
    print()
    result = chatbot.ask(question, on_text=lambda text: print(text, end="", flush=True))
    print()
    print_sources(result)


def main():
    # Windows cannot print symbols like "ρ" to a file or pipe without this
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--question", help="Ask one question and exit (default: start a chat)")
    parser.add_argument("--provider", choices=PROVIDERS, default=DEFAULT_PROVIDER,
                        help=f"Online LLM service (default: {DEFAULT_PROVIDER})")
    parser.add_argument("--model", help="Another model of the provider (default: "
                        + ", ".join(f"{name}: {settings['model']}" for name, settings in PROVIDERS.items()) + ")")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Passages given to the LLM (default: {DEFAULT_TOP_K})")
    parser.add_argument("--bm25-index", type=Path, default=DEFAULT_BM25_INDEX)
    parser.add_argument("--dense-index", type=Path, default=DEFAULT_DENSE_INDEX)
    args = parser.parse_args()

    try:
        llm = OnlineLLM(args.provider, args.model)  # before the slow index loading, so a missing key shows at once
    except LLMError as error:
        sys.exit(str(error))
    searcher = HybridSearcher.from_files(args.bm25_index, args.dense_index)
    chatbot = Chatbot(searcher, llm, top_k=args.top_k)

    if args.question:
        try:
            answer_and_print(chatbot, args.question)
        except LLMError as error:
            sys.exit(f"\n{error}")
        return

    print(f"\nAsk about the papers (model: {llm.model}). Type 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue
        try:
            answer_and_print(chatbot, question)
        except LLMError as error:
            print(f"\n{error}")


if __name__ == "__main__":
    main()
