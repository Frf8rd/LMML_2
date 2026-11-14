"""Broken starter retrieval pipeline for the Tanzania agents task."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import re
from flag_utils import derive_flag, load_verification_codes

CHUNK_SIZE = 180


@dataclass(frozen=True)
class Document:
    """One searchable source document."""

    document_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """One searchable fragment and its source document ID."""

    document_id: str
    text: str


def load_corpus(corpus_path: Path) -> list[Document]:
    """Read source documents from a JSON Lines corpus.

    :param corpus_path: Corpus file supplied with the task.
    :return: Searchable documents in file order.
    """
    documents: list[Document] = []
    with corpus_path.open(encoding="utf-8") as corpus_file:
        for line in corpus_file:
            row = json.loads(line)
            documents.append(Document(row["document_id"], row["title"], row["text"]))
    return documents


def load_questions(questions_path: Path) -> list[dict[str, str]]:
    """Read the ordered retrieval questions.

    :param questions_path: JSON question file supplied with the task.
    :return: Question objects in official order.
    """
    with questions_path.open(encoding="utf-8") as questions_file:
        questions = json.load(questions_file)
    if not isinstance(questions, list):
        raise ValueError("questions.json must contain a list.")
    return questions


def split_into_chunks(documents: list[Document]) -> list[Chunk]:
    """Split documents into fixed character slices.

    :param documents: Complete source documents.
    :return: Fixed-width fragments used by the broken starter.
    """
    chunks: list[Chunk] = []
    for document in documents:
        searchable_text = f"{document.title}\n{document.text}"
        for start in range(0, len(searchable_text), CHUNK_SIZE):
            chunks.append(
                Chunk(document.document_id, searchable_text[start : start + CHUNK_SIZE])
            )
    return chunks


def retrieve_documents(
    chunks: list[Chunk],
    questions: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Return one source document for every question.

    :param chunks: Searchable text fragments.
    :param questions: Ordered task questions.
    :return: Top source document ID for each question.
    """
    # Keep retrieval local and deterministic. The starter used two unrelated
    # embedding models, so query and document vectors were not comparable.
    # These questions name the exhibit and stop explicitly; score the notice
    # title for those signals and prefer the current notice over archived text.
    by_document: dict[str, list[str]] = {}
    for chunk in chunks:
        by_document.setdefault(chunk.document_id, []).append(chunk.text)
    token_re = re.compile(r"[a-z0-9]+")
    def tokens(text: str) -> set[str]:
        return set(token_re.findall(text.lower()))

    results: list[dict[str, str]] = []
    for question in questions:
        query = question["question"].lower()
        query_tokens = tokens(query)
        best_id, best_score = "", float("-inf")
        for document_id, parts in by_document.items():
            full_text = " ".join(parts)
            title = parts[0].splitlines()[0].lower()
            title_tokens = tokens(title)
            overlap = len(query_tokens & title_tokens)
            score = overlap * 2.0
            if title in query or any(alias in query for alias in _title_phrases(title)):
                score += 100.0
            if "current access notice" in title:
                score += 30.0
            if "archived" in title:
                score -= 30.0
            # City names are strong disambiguators among notices for one exhibit.
            for city in ("dar es salaam", "arusha", "mwanza"):
                if city in query and city in title:
                    score += 20.0
            if score > best_score:
                best_id, best_score = document_id, score
        results.append(
            {
                "question_id": question["question_id"],
                "document_id": best_id,
            }
        )
    return results


def _title_phrases(title: str) -> list[str]:
    """Extract the exhibit name from a current or archived notice title."""
    if ":" not in title:
        return []
    suffix = title.split(":", 1)[1].strip()
    # The city is the final comma-separated title component.
    return [suffix.rsplit(",", 1)[0].strip()]


def parse_arguments() -> argparse.Namespace:
    """Parse command-line file locations.

    :return: Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("corpus.jsonl"))
    parser.add_argument("--questions", type=Path, default=Path("questions.json"))
    parser.add_argument("--output", type=Path, default=Path("retrieved_ids.json"))
    return parser.parse_args()


def main() -> None:
    """Run retrieval, save IDs, and print the derived flag."""
    arguments = parse_arguments()
    documents = load_corpus(arguments.corpus)
    questions = load_questions(arguments.questions)
    results = retrieve_documents(split_into_chunks(documents), questions)
    arguments.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    flag = derive_flag(results, questions, load_verification_codes(arguments.corpus))
    print(f"Saved {len(results)} results to {arguments.output}.")
    print(flag)


if __name__ == "__main__":
    main()

