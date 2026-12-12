"""Exact numpy search: the vector index where diskannpy has no wheel (macOS, ARM Linux)."""

import json
import sys

import numpy as np
import pytest

from config import Config, parse_vector_backend
from data_layer.datalayer_exceptions.datalayer_exceptions import VectorInsertionError
from data_layer.ingestion.embedding.vector_ids import vector_id_for
from data_layer.vector_db_manager import vector_backend
from data_layer.vector_db_manager.exact_index import (
    ExactRecentIndex, ExactStaticIndex, distances, nearest,
)
from data_layer.vector_db_manager.index_generations import EXACT, IndexGenerations
from data_layer.vector_db_manager.memory_guard import MiB
from data_layer.vector_db_manager.vectorDbManager import VectorDbManager


def points(n, seed=0):
    return np.random.default_rng(seed).standard_normal((n, 128)).astype(np.float32)


def brute(matrix, query, k):
    order = np.argsort(((matrix - query) ** 2).sum(axis=1), kind="stable")
    return order[:k]


@pytest.fixture
def exact(monkeypatch):
    monkeypatch.setattr(Config, "VECTOR_BACKEND", "exact")


@pytest.fixture
def stored(tmp_path, chunk_vectors):
    from data_layer.vector_db_manager.repository.vectorMetaDataRepository import (
        VectorMetaDataRepository,
    )
    from data_layer.vector_db_manager.stored_vectors import StoredVectors

    class Store:
        mapping = VectorMetaDataRepository(str(tmp_path / "chunks"))

        def add(self, data, prefix="c"):
            chunk_ids = [f"{prefix}{i}" for i in range(len(data))]
            ids = [vector_id_for(c) for c in chunk_ids]
            chunk_vectors.batch_insert(ids, data)
            return self.mapping.batch_insert(ids, chunk_ids)

        def source(self):
            return StoredVectors(self.mapping, chunk_vectors)

    made = Store()
    yield made
    made.mapping.close()


class TestDistances:
    def test_l2_is_squared_like_diskann(self):
        matrix = np.array([[0, 0], [3, 4]], np.float32)
        assert distances(matrix, np.zeros(2, np.float32), "l2").tolist() == [0.0, 25.0]

    def test_cosine_and_inner_product_put_the_nearest_lowest(self):
        matrix = np.array([[1, 0], [0, 1], [-1, 0]], np.float32)
        query = np.array([1, 0], np.float32)
        assert np.allclose(distances(matrix, query, "cosine"), [0, 1, 2])
        assert np.allclose(distances(matrix, query, "mips"), [-1, 0, 1])

    def test_nearest_matches_brute_force(self):
        data, query = points(2000), points(1, seed=7)[0]
        positions, found = nearest(data, query, 9, "l2")
        assert positions.tolist() == brute(data, query, 9).tolist()
        assert np.all(np.diff(found) >= 0)

    def test_never_more_than_it_holds(self):
        positions, found = nearest(points(3), points(1)[0], 10, "l2")
        assert len(positions) == len(found) == 3
        assert len(nearest(np.empty((0, 128), np.float32), points(1)[0], 5, "l2")[0]) == 0

    def test_an_unknown_metric_is_refused(self):
        with pytest.raises(ValueError):
            ExactRecentIndex("hamming", np.float32, 128, 10, 1, 1, 1)


class TestRecentIndex:
    def make(self, capacity=100):
        return ExactRecentIndex("l2", np.float32, 128, capacity, 100, 64, 2)

    def test_answers_in_labels(self):
        index, data = self.make(), points(50)
        labels = np.arange(1000, 1050, dtype=np.uint32)
        index.batch_insert(data, labels)
        found, _ = index.search_vector(data[17], 3, 100)
        assert found[0] == 1017 and index.count() == 50

    def test_capacity_and_duplicates_are_insertion_errors(self):
        index = self.make(capacity=2)
        index.batch_insert(points(2), np.array([1, 2], np.uint32))
        with pytest.raises(VectorInsertionError):
            index.insert(points(1)[0], 3)
        index = self.make()
        index.insert(points(1)[0], 5)
        with pytest.raises(VectorInsertionError):
            index.insert(points(1, seed=1)[0], 5)

    def test_deleted_vectors_are_not_found(self):
        index, data = self.make(), points(10)
        index.batch_insert(data, np.arange(1, 11, dtype=np.uint32))
        index.delete_vectors([3, 4])
        found, _ = index.search_vector(data[2], 10, 100)
        assert 3 not in found and 4 not in found and index.count() == 8

    def test_batch_search_is_one_row_per_query(self):
        index, data = self.make(), points(20)
        index.batch_insert(data, np.arange(20, dtype=np.uint32))
        labels, found = index.batch_search_vector(data[:4], 5, 100)
        assert labels.shape == found.shape == (4, 5)
        assert labels[:, 0].tolist() == [0, 1, 2, 3]


class TestChoosingTheBackend:
    def test_the_setting_accepts_only_known_backends(self):
        assert parse_vector_backend(" Exact ") == "exact"
        with pytest.raises(ValueError):
            parse_vector_backend("faiss")

    def test_exact_is_used_when_asked(self, exact):
        assert vector_backend.vector_backend() == "exact"

    def test_auto_is_exact_without_diskannpy(self, monkeypatch):
        monkeypatch.setattr(Config, "VECTOR_BACKEND", "auto")
        monkeypatch.setattr(vector_backend, "diskann_available", lambda: False)
        assert vector_backend.vector_backend() == "exact"

    def test_diskann_asked_for_but_missing_degrades_to_exact(self, monkeypatch):
        monkeypatch.setattr(Config, "VECTOR_BACKEND", "diskann")
        monkeypatch.setattr(vector_backend, "diskann_available", lambda: False)
        assert vector_backend.vector_backend() == "exact"

    def test_availability_is_checked_without_importing(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "diskannpy", raising=False)
        vector_backend.diskann_available()
        assert "diskannpy" not in sys.modules

    def test_the_manager_uses_the_exact_recent_index(self, exact):
        manager = VectorDbManager("l2", np.float32, 128, 100, 100, 64, 2, 5)
        assert isinstance(manager.vector_db, ExactRecentIndex)
        data = points(30)
        manager.vector_db.batch_insert(data, np.arange(1, 31, dtype=np.uint32))
        labels, _ = manager.search_vector(data[9])
        assert labels[0] == 10 and len(labels) == 5


class TestExactGenerations:
    def test_built_without_a_builder_process_and_searchable(self, exact, stored, tmp_path, monkeypatch):
        from data_layer.vector_db_manager import index_generations

        monkeypatch.setattr(index_generations, "builder_command",
                            lambda spec: pytest.fail("an exact build starts no process"))
        data = points(300)
        labels = stored.add(data)
        outcome = IndexGenerations(tmp_path / "index").build(stored.source())
        assert outcome.built and outcome.kind == EXACT and outcome.count == 300
        base = IndexGenerations(tmp_path / "index").open(512 * MiB)
        assert base.kind == EXACT and base.count == 300
        found, found_distances = base.search(data[42], 5, 100)
        assert found[0] == labels[42] and found_distances[0] == pytest.approx(0, abs=1e-3)

    def test_the_vector_file_is_kept_and_listed(self, exact, stored, tmp_path):
        stored.add(points(10))
        name = IndexGenerations(tmp_path / "index").build(stored.source()).generation
        manifest = json.loads((tmp_path / "index" / name / "manifest.json").read_text())
        assert manifest["kind"] == EXACT and "vectors.bin" in manifest["files"]

    def test_too_large_for_the_budget_is_skipped_not_raised(self, exact, stored, tmp_path, monkeypatch):
        from data_layer.vector_db_manager import memory_guard

        monkeypatch.setattr(memory_guard, "exact_index_bytes", lambda count, dims: 1 << 40)
        stored.add(points(10))
        outcome = IndexGenerations(tmp_path / "index").build(stored.source())
        assert not outcome.built and "exact index" in outcome.reason

    def test_a_diskann_generation_without_diskannpy_is_not_built_through(self, stored, tmp_path, monkeypatch):
        """Data moved to a Mac: the old generation is skipped and the next build replaces it."""
        from data_layer.vector_db_manager import index_generations

        stored.add(points(10))
        root = tmp_path / "index"
        name = IndexGenerations(root).build(stored.source()).generation
        manifest = json.loads((root / name / "manifest.json").read_text())
        manifest["kind"] = "memory"
        (root / name / "manifest.json").write_text(json.dumps(manifest))
        monkeypatch.setattr(index_generations, "diskann_available", lambda: False)
        assert IndexGenerations(root).through() == 0
        assert IndexGenerations(root).open(512 * MiB) is None

    def test_the_static_index_refuses_a_file_without_a_header(self, tmp_path):
        (tmp_path / "v.bin").write_bytes(b"\x01")
        with pytest.raises(ValueError):
            ExactStaticIndex(tmp_path / "v.bin", "l2")
