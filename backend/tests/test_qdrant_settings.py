from unittest.mock import patch

from app.infrastructure.vector_db import QdrantAdapter


def test_adapter_connects_to_the_address_it_is_given():
    with patch("app.infrastructure.vector_db.QdrantClient") as client:
        QdrantAdapter(url="http://my-database:6333", api_key="")
    assert client.call_args.kwargs["url"] == "http://my-database:6333"
    assert client.call_args.kwargs["api_key"] is None


def test_built_in_labels_are_used_when_the_server_is_gone():
    adapter = QdrantAdapter(url="http://127.0.0.1:9")
    found = adapter.scroll_by_drug_sections("metformin", ["dosage_and_administration"])
    assert found and all(doc.metadata["drug_name"] == "Metformin" for doc in found)
