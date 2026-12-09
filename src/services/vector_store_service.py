"""
Vector store service for semantic search over support documents and tickets.

This module provides read-only access to a pre-built FAISS vector index
containing embedded support manuals and ticket history.
"""
import json
import logging
import re
from collections import Counter, defaultdict
from math import log
from pathlib import Path

import faiss
import numpy as np
from langchain_aws import BedrockEmbeddings

logger = logging.getLogger(__name__)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[._:/-][a-z0-9]+)*", re.IGNORECASE)
TOKEN_PARTS_PATTERN = re.compile(r"[._:/-]+")
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60


class VectorStoreError(RuntimeError):
    """Raised when vector store operations fail."""
    pass


class VectorStoreService:
    """
    Hybrid FAISS and BM25 search over support documents and tickets.

    Uses AWS Bedrock embeddings and FAISS for semantic matching, plus an
    in-memory BM25 index for exact terms and technical identifiers. The two
    ranked lists are fused using reciprocal rank fusion.
    """

    def __init__(
        self,
        vector_store_dir: Path,
        aws_region: str,
        embedding_model_id: str,
        embedder=None
    ):
        """
        Initialize vector store service.

        Args:
            vector_store_dir: Directory containing store.index and docs.json
            aws_region: AWS region for Bedrock
            embedding_model_id: Bedrock embedding model ID
            embedder: Optional custom embedder (for testing)

        Raises:
            VectorStoreError: If index files are missing or invalid
        """
        self.vector_store_dir = Path(vector_store_dir)
        self.embedder = embedder or BedrockEmbeddings(
            model_id=embedding_model_id,
            region_name=aws_region
        )

        index_path = self.vector_store_dir / "store.index"
        docs_path = self.vector_store_dir / "docs.json"

        if not index_path.exists() or not docs_path.exists():
            raise VectorStoreError(
                f"Expected store.index and docs.json in {self.vector_store_dir}"
            )

        try:
            self.index = faiss.read_index(str(index_path))
            self.docs: dict[str, dict] = json.loads(docs_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise VectorStoreError("Could not load vector store artifacts.") from exc

        if int(self.index.ntotal) != len(self.docs):
            raise VectorStoreError(
                f"FAISS has {self.index.ntotal} rows but docs.json has {len(self.docs)} records."
            )

        self._build_lexical_index()
        logger.info(f"Vector store loaded: {self.count} documents indexed")

    @property
    def count(self) -> int:
        """Total number of indexed documents."""
        return int(self.index.ntotal)

    def search_by_text(
        self,
        query: str,
        top_k: int = 5,
        source_filter: str = "all"
    ) -> list[dict]:
        """
        Perform hybrid semantic and lexical search using text query.

        Args:
            query: Search query text
            top_k: Number of results to return
            source_filter: Filter by source type ("all", "manual", or "ticket")

        Returns:
            List of matching documents with scores

        Raises:
            VectorStoreError: If search fails
            ValueError: If source_filter is invalid
        """
        if source_filter not in {"all", "manual", "ticket"}:
            raise ValueError("source_filter must be 'all', 'manual', or 'ticket'")

        try:
            # Generate the semantic query vector.
            query_vector = np.asarray([self.embedder.embed_query(query)], dtype="float32")

            if query_vector.shape[1] != self.index.d:
                raise VectorStoreError(
                    f"Query dimension {query_vector.shape[1]} does not match "
                    f"index dimension {self.index.d}"
                )

            faiss.normalize_L2(query_vector)

            # Retrieve per source so each result list is fused within its type.
            if source_filter == "all":
                manual_results = self._hybrid_search_by_type(
                    query, query_vector, "manual", top_k
                )
                ticket_results = self._hybrid_search_by_type(
                    query, query_vector, "ticket", top_k
                )
                results = manual_results + ticket_results
                return sorted(results, key=lambda row: row["score"], reverse=True)
            else:
                return self._hybrid_search_by_type(
                    query, query_vector, source_filter, top_k
                )

        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("Vector search failed")
            raise VectorStoreError("Search is temporarily unavailable.") from exc

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Tokenize text while keeping technical identifiers searchable."""
        tokens: list[str] = []
        for match in TOKEN_PATTERN.findall(str(text).casefold()):
            token = match.strip("._:/-")
            if not token:
                continue

            tokens.append(token)
            parts = [part for part in TOKEN_PARTS_PATTERN.split(token) if part]
            tokens.extend(parts)
            compact = "".join(parts)
            if compact and compact != token and compact not in parts:
                tokens.append(compact)
        return tokens

    def _build_lexical_index(self) -> None:
        """Build an in-memory BM25 inverted index from the FAISS documents."""
        self._lexical_records: list[dict] = []
        self._lexical_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lexical_document_frequency: dict[str, Counter] = defaultdict(Counter)
        self._lexical_document_count: Counter = Counter()
        self._lexical_total_length: Counter = Counter()

        def row_order(key: str) -> tuple[int, str]:
            try:
                return int(key), key
            except ValueError:
                return 0, key

        for row_key in sorted(self.docs, key=row_order):
            item = self.docs[row_key]
            source_type = str(item.get("source_type", ""))
            searchable_fields = (
                "text", "doc_id", "source", "section", "subsection",
                "heading_path", "ticket_id", "product", "ticket_type",
                "status", "priority",
            )
            searchable_text = " ".join(
                str(item.get(field, ""))
                for field in searchable_fields
                if item.get(field) is not None
            )
            tokens = self._tokenize(searchable_text)
            if not tokens:
                continue

            term_frequencies = Counter(tokens)
            record_index = len(self._lexical_records)
            self._lexical_records.append({
                "item": item,
                "source_type": source_type,
                "length": len(tokens),
                "term_frequencies": term_frequencies,
            })
            self._lexical_document_count[source_type] += 1
            self._lexical_total_length[source_type] += len(tokens)
            self._lexical_document_frequency[source_type].update(term_frequencies.keys())

            for term, frequency in term_frequencies.items():
                self._lexical_postings[term].append((record_index, frequency))

        logger.info(
            "Built BM25 index for %d documents across %d terms.",
            len(self._lexical_records),
            len(self._lexical_postings),
        )

    def _search_bm25(self, query: str, source_type: str, top_k: int) -> list[dict]:
        """Return the top BM25 matches for one document source."""
        query_terms = set(self._tokenize(query))
        document_count = int(self._lexical_document_count[source_type])
        if not query_terms or document_count == 0 or top_k <= 0:
            return []

        average_length = (
            self._lexical_total_length[source_type] / document_count
        )
        if average_length <= 0:
            return []

        scores: dict[int, float] = defaultdict(float)
        source_frequencies = self._lexical_document_frequency[source_type]
        for term in query_terms:
            document_frequency = int(source_frequencies.get(term, 0))
            if document_frequency == 0:
                continue

            inverse_document_frequency = log(
                1 + (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            for record_index, term_frequency in self._lexical_postings.get(term, []):
                record = self._lexical_records[record_index]
                if record["source_type"] != source_type:
                    continue

                length_normalizer = BM25_K1 * (
                    1 - BM25_B + BM25_B * record["length"] / average_length
                )
                term_score = inverse_document_frequency * (
                    term_frequency * (BM25_K1 + 1)
                    / (term_frequency + length_normalizer)
                )
                scores[record_index] += term_score

        ranked = sorted(
            scores.items(),
            key=lambda result: (
                -result[1],
                str(self._lexical_records[result[0]]["item"].get("doc_id", "")),
            ),
        )[:top_k]
        return [
            {
                **self._lexical_records[record_index]["item"],
                "keyword_score": float(score),
            }
            for record_index, score in ranked
        ]

    def _hybrid_search_by_type(
        self,
        query: str,
        query_vector: np.ndarray,
        source_type: str,
        top_k: int,
    ) -> list[dict]:
        """Fuse semantic and BM25 rankings for a single source type with RRF."""
        source_count = int(self._lexical_document_count[source_type])
        candidate_count = min(source_count, max(top_k * 4, 20))
        if candidate_count == 0:
            return []

        semantic_results = self._search_by_type(
            query_vector, source_type, candidate_count
        )
        keyword_results = self._search_bm25(query, source_type, candidate_count)
        semantic_doc_ids = {
            str(
                result.get("doc_id")
                or result.get("ticket_id")
                or result.get("text", "")
            )
            for result in semantic_results
        }
        keyword_doc_ids = {
            str(
                result.get("doc_id")
                or result.get("ticket_id")
                or result.get("text", "")
            )
            for result in keyword_results
        }
        fused: dict[str, dict] = {}

        for method, results in (
            ("semantic_score", semantic_results),
            ("keyword_score", keyword_results),
        ):
            for rank, result in enumerate(results, start=1):
                doc_id = str(
                    result.get("doc_id")
                    or result.get("ticket_id")
                    or result.get("text", "")
                )
                if not doc_id:
                    continue

                if doc_id not in fused:
                    fused[doc_id] = {
                        key: value
                        for key, value in result.items()
                        if key not in {"score", "keyword_score"}
                    }
                    fused[doc_id]["score"] = 0.0
                    fused[doc_id]["retrieval_methods"] = []

                fused[doc_id]["score"] += 1 / (RRF_K + rank)
                retrieval_method = (
                    "faiss_semantic" if method == "semantic_score" else "bm25"
                )
                if retrieval_method not in fused[doc_id]["retrieval_methods"]:
                    fused[doc_id]["retrieval_methods"].append(retrieval_method)
                component_score = (
                    result.get("score") if method == "semantic_score"
                    else result.get("keyword_score")
                )
                fused[doc_id][method] = component_score

        ranked = sorted(
            fused.values(),
            key=lambda item: (-item["score"], str(item.get("doc_id", ""))),
        )
        selected = ranked[:top_k]
        logger.info(
            "Hybrid retrieval source=%s faiss_candidates=%d bm25_candidates=%d "
            "overlap=%d returned=%d returned_faiss=%d returned_bm25=%d",
            source_type,
            len(semantic_results),
            len(keyword_results),
            len(semantic_doc_ids & keyword_doc_ids),
            len(selected),
            sum("faiss_semantic" in item["retrieval_methods"] for item in selected),
            sum("bm25" in item["retrieval_methods"] for item in selected),
        )
        return selected

    def _search_by_type(
        self,
        query_vector: np.ndarray,
        source_type: str,
        top_k: int
    ) -> list[dict]:
        """
        Search for documents of a specific type.

        Args:
            query_vector: Embedded query vector
            source_type: Document source type to filter
            top_k: Number of results to return

        Returns:
            List of matching documents
        """
        # Fetch more results than needed to account for filtering
        fetch_count = min(self.count, max(top_k * 30, 150))
        scores, indices = self.index.search(query_vector, fetch_count)

        results = []
        for score, raw_index in zip(scores[0], indices[0]):
            index = int(raw_index)
            if index < 0:  # FAISS returns -1 for empty slots
                continue

            item = self.docs.get(str(index))
            if item and item.get("source_type") == source_type:
                result = dict(item)
                result["score"] = float(score)
                results.append(result)

                if len(results) >= top_k:
                    break

        return results

    def find_ticket_by_id(self, ticket_id: str, limit: int = 12) -> list[dict]:
        """
        Find ticket records by exact ticket ID (no embedding required).

        Args:
            ticket_id: Ticket ID to search for
            limit: Maximum number of records to return

        Returns:
            List of ticket document chunks
        """
        requested_id = ticket_id.strip().casefold()
        if not requested_id:
            return []

        matches = []
        for item in self.docs.values():
            if item.get("source_type") != "ticket":
                continue

            stored_id = str(item.get("ticket_id", "")).strip().casefold()
            if stored_id == requested_id:
                matches.append(dict(item))
                if len(matches) >= limit:
                    break

        return matches

    @staticmethod
    def format_citations(search_results: list[dict]) -> list[dict]:
        """
        Convert search results to citation format for display.

        Args:
            search_results: Raw search results from vector store

        Returns:
            List of formatted citations
        """
        citations = []
        for item in search_results:
            text = str(item.get("text", "")).strip()
            snippet = text[:280] + ("…" if len(text) > 280 else "")

            citations.append({
                "doc_id": str(item.get("doc_id", "unknown")),
                "source_type": item.get("source_type", "manual"),
                "source": str(item.get("source", "")),
                "score": round(float(item.get("score", 0)), 4),
                "page_number": item.get("page_number"),
                "heading_path": item.get("heading_path"),
                "ticket_id": item.get("ticket_id"),
                "status": item.get("status"),
                "priority": item.get("priority"),
                "snippet": snippet,
            })

        return citations
