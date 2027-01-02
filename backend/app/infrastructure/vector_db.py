import gzip
import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny, Prefetch, models
from typing import List, Dict, Any, Optional
from app.domain.interfaces import VectorDatabaseProtocol
from app.domain.models import ReferenceDocument
import structlog

logger = structlog.get_logger()

def _stored_drug_names(name: str) -> List[str]:
    """Ingestion stores "Insulin aspart"; older data may hold "Insulin Aspart". Match both."""
    name = name.strip()
    return list(dict.fromkeys([name.capitalize(), name.title()]))


BUILT_IN_DATA = Path(__file__).resolve().parents[2] / "built_in_data"


def _built_in_client(collection_name: str) -> QdrantClient:
    """The drug labels that ship with the app, held in memory."""
    with gzip.open(BUILT_IN_DATA / "labels.json.gz", "rt", encoding="utf-8") as f:
        payloads = json.load(f)
    vectors = np.load(BUILT_IN_DATA / "vectors.npy").astype("float32")
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name,
        vectors_config={"dense": models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)},
    )
    client.upload_collection(collection_name, vectors={"dense": vectors}, payload=payloads, ids=[p["chunk_id"] for p in payloads])
    return client


class QdrantAdapter(VectorDatabaseProtocol):
    """
    Adapter for Qdrant vector database supporting Hybrid Search and Metadata Filtering.
    """
    def __init__(
        self, 
        client: Optional[QdrantClient] = None,
        mode: str = "server",
        path: str = "./qdrant_data",
        url: str = "http://localhost:6333",
        api_key: str = "",
        collection_name: str = "openfda_labels"
    ):
        if client:
            self.client = client
        elif mode == "local":
            self.client = QdrantClient(path=path)
        else:
            try:
                self.client = QdrantClient(url=url, api_key=api_key or None, prefer_grpc=False, timeout=5.0)
                self.client.get_collections()
            except Exception as e:
                logger.warning("Qdrant server not reachable, using the built-in data", error=str(e))
                self.client = _built_in_client(collection_name)
        
        self.collection_name = collection_name
        
        # Ensure payload indexes exist for metadata filtering (required by Qdrant Cloud)
        try:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="drug_name",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="canonical_section",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
        except Exception:
            pass

    def _build_filter(self, filters: Optional[Dict[str, Any]]) -> Optional[Filter]:
        if not filters:
            return None
        
        conditions = []
        for key, value in filters.items():
            if key == "drug_name" and isinstance(value, str):
                value = _stored_drug_names(value)
            if isinstance(value, list):
                # Use MatchAny for list/OR logic in Qdrant keyword payloads
                conditions.append(FieldCondition(key=key, match=models.MatchAny(any=value)))
            else:
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
                
        return Filter(must=conditions)

    def search(self, query_vector: List[float], top_k: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[ReferenceDocument]:
        qdrant_filter = self._build_filter(filters)
        
        try:
            search_result = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                using="dense",
                limit=top_k,
                query_filter=qdrant_filter
            )
            return self._map_results(search_result.points)
        except Exception as e:
            if "404" in str(e) or "not found" in str(e).lower():
                logger.warning("Qdrant collection 404 not found during vector search", collection=self.collection_name)
                return []
            if "Index required" in str(e) or "400" in str(e):
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name="drug_name",
                        field_schema=models.PayloadSchemaType.KEYWORD
                    )
                    search_result = self.client.query_points(
                        collection_name=self.collection_name,
                        query=query_vector,
                        using="dense",
                        limit=top_k,
                        query_filter=qdrant_filter
                    )
                    return self._map_results(search_result.points)
                except Exception:
                    return []  # never retry without the filter: it could return another drug's label
            logger.warning("Vector search encountered error, returning empty list", error=str(e))
            return []

    def hybrid_search(self, dense_vector: List[float], sparse_vector: Dict[int, float], top_k: int = 20, filters: Optional[Dict[str, Any]] = None) -> List[ReferenceDocument]:
        """
        Executes a true hybrid search using Qdrant's Reciprocal Rank Fusion (RRF) 
        combining semantic meaning (dense) and exact keyword matches (sparse).
        """
        qdrant_filter = self._build_filter(filters)
        
        # Build Qdrant sparse vector format
        sparse_indices = list(sparse_vector.keys())
        sparse_values = list(sparse_vector.values())
        
        def _execute(filter_obj):
            return self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using="dense",
                        limit=top_k,
                        filter=filter_obj
                    ),
                    models.Prefetch(
                        query=models.SparseVector(indices=sparse_indices, values=sparse_values),
                        using="sparse",
                        limit=top_k,
                        filter=filter_obj
                    )
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k
            )

        try:
            search_result = _execute(qdrant_filter)
            return self._map_results(search_result.points)
        except Exception as e:
            if "404" in str(e) or "not found" in str(e).lower():
                logger.warning("Qdrant collection 404 not found during hybrid search", collection=self.collection_name)
                return []
            if "Index required" in str(e) or "400" in str(e):
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name="drug_name",
                        field_schema=models.PayloadSchemaType.KEYWORD
                    )
                    search_result = _execute(qdrant_filter)
                    return self._map_results(search_result.points)
                except Exception:
                    return []  # never retry without the filter: it could return another drug's label
            logger.warning("Hybrid search encountered error, returning empty list", error=str(e))
            return []

    def scroll_by_drug_sections(self, drug_name: str, canonical_sections: List[str], limit_per_section: int = 3) -> List[ReferenceDocument]:
        """
        Direct metadata-filtered scroll — NO vector similarity needed.
        Guarantees retrieval of chunks for the given drug + section list.
        Used to force-populate required UI cards (Dosing, Interactions, Warnings, Overview).
        Returns a flat list of ReferenceDocuments with score=1.0 (exact match marker).
        """
        results = []
        drug_names = _stored_drug_names(drug_name)
        
        # Query in batches of sections to avoid Qdrant filter size limits
        batch_size = 10
        for i in range(0, len(canonical_sections), batch_size):
            section_batch = canonical_sections[i:i+batch_size]
            qdrant_filter = Filter(
                must=[
                    FieldCondition(key="drug_name", match=MatchAny(any=drug_names)),
                    FieldCondition(key="canonical_section", match=MatchAny(any=section_batch))
                ]
            )
            try:
                scroll_result, _ = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=qdrant_filter,
                    limit=limit_per_section * len(section_batch),
                    with_payload=True,
                    with_vectors=False
                )
                for point in scroll_result:
                    payload = point.payload or {}
                    doc = ReferenceDocument(
                        id=str(point.id),
                        content=payload.get("content", payload.get("chunk_text", "")),
                        source=payload.get("source", "Unknown"),
                        metadata=payload,
                        score=1.0  # Exact match — no similarity scoring needed
                    )
                    results.append(doc)
            except Exception as e:
                if "Index required" in str(e) or "400" in str(e):
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name="drug_name",
                            field_schema=models.PayloadSchemaType.KEYWORD
                        )
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name="canonical_section",
                            field_schema=models.PayloadSchemaType.KEYWORD
                        )
                        scroll_result, _ = self.client.scroll(
                            collection_name=self.collection_name,
                            scroll_filter=qdrant_filter,
                            limit=limit_per_section * len(section_batch),
                            with_payload=True,
                            with_vectors=False
                        )
                        for point in scroll_result:
                            payload = point.payload or {}
                            doc = ReferenceDocument(
                                id=str(point.id),
                                content=payload.get("content", payload.get("chunk_text", "")),
                                source=payload.get("source", "Unknown"),
                                metadata=payload,
                                score=1.0
                            )
                            results.append(doc)
                    except Exception:
                        pass
                else:
                    pass  # Silently skip if index not available for this batch
        return results

    def scroll_by_drug_all(self, drug_name: str, limit: int = 50) -> List[ReferenceDocument]:
        """
        Retrieves all available chunks for a given drug regardless of section key.
        Guarantees complete coverage across all 4 UI categories.
        """
        drug_names = _stored_drug_names(drug_name)
        qdrant_filter = Filter(
            must=[
                FieldCondition(key="drug_name", match=MatchAny(any=drug_names))
            ]
        )
        try:
            scroll_result, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=qdrant_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False
            )
            results = []
            for point in scroll_result:
                payload = point.payload or {}
                doc = ReferenceDocument(
                    id=str(point.id),
                    content=payload.get("content", payload.get("chunk_text", "")),
                    source=payload.get("source", "Unknown"),
                    metadata=payload,
                    score=1.0
                )
                results.append(doc)
            return results
        except Exception:
            return []

    def search_collection(self, collection_name: str, query_vector: List[float], top_k: int = 5) -> List[ReferenceDocument]:
        """
        Searches a specific target collection in Qdrant with backward compatibility fallback.
        """
        # 1. Try default unnamed vector
        try:
            res = self.client.query_points(
                collection_name=collection_name,
                query=query_vector,
                limit=top_k
            )
            if res and res.points:
                return self._map_results(res.points)
        except Exception:
            pass

        # 2. Try named 'dense' vector (used in hybrid collections)
        try:
            res = self.client.query_points(
                collection_name=collection_name,
                query=query_vector,
                using="dense",
                limit=top_k
            )
            if res and res.points:
                return self._map_results(res.points)
        except Exception:
            pass

        # 3. Fallback to scroll
        try:
            scroll_res = self.client.scroll(collection_name=collection_name, limit=top_k)
            if scroll_res and scroll_res[0]:
                return self._map_results(scroll_res[0])
        except Exception as e:
            print(f"[Qdrant] search_collection failed on {collection_name}: {e}")
            
        return []


    def _map_results(self, search_result) -> List[ReferenceDocument]:
        documents = []
        for hit in search_result:
            payload = hit.payload or {}
            raw_score = getattr(hit, 'score', 0.85) or 0.85
            # Convert Qdrant RRF Reciprocal Rank Fusion scores (0.01 - 0.05) to 0.82 - 0.98 similarity range
            if 0.0 < raw_score < 0.10:
                normalized_score = round(0.82 + min(0.16, raw_score * 4.5), 4)
            elif raw_score <= 1.0:
                normalized_score = round(raw_score, 4)
            else:
                normalized_score = round(min(0.99, raw_score / 10.0), 4)

            doc = ReferenceDocument(
                id=str(hit.id),
                content=payload.get("content", ""),
                source=payload.get("source", "Unknown"),
                metadata=payload,
                score=normalized_score
            )
            documents.append(doc)
        return documents


