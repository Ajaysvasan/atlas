"""Exact nearest-neighbour search in numpy, for platforms diskannpy publishes no wheel for."""

from pathlib import Path
from typing import NamedTuple, Tuple

import numpy as np
from numpy import float32, uint32

from data_layer.datalayer_exceptions.datalayer_exceptions import VectorInsertionError

METRICS = ("l2", "cosine", "mips")
# The vector file DiskANN builds from: int32 count, int32 dimensions, then the rows.
HEADER_BYTES = 8


def squared_norms(matrix: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", matrix, matrix).astype(float32)


def distances(matrix: np.ndarray, query, metric: str, norms: np.ndarray | None = None) -> np.ndarray:
    """Distances on DiskANN's scale, smaller is nearer: squared L2, 1 - cosine, or -inner product.

    `norms` are the rows' squared norms, if already known; no temporary the size of `matrix` is made.
    """
    query = np.asarray(query, dtype=float32).reshape(-1)
    products = matrix @ query
    if metric == "mips":
        return (-products).astype(float32)
    norms = squared_norms(matrix) if norms is None else norms
    if metric == "l2":
        return np.maximum(norms - 2.0 * products + float(query @ query), 0.0).astype(float32)
    scale = np.sqrt(norms) * float(np.linalg.norm(query))
    return (1.0 - products / np.maximum(scale, np.finfo(float32).tiny)).astype(float32)


def nearest(matrix: np.ndarray, query, k: int, metric: str,
            norms: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Row positions and distances of the `k` nearest rows, nearest first."""
    k = min(int(k), len(matrix))
    if k < 1:
        return np.empty(0, np.int64), np.empty(0, float32)
    found = distances(matrix, query, metric, norms)
    if k < len(found):
        positions = np.argpartition(found, k - 1)[:k]
    else:
        positions = np.arange(len(found))
    positions = positions[np.argsort(found[positions], kind="stable")]
    return positions.astype(np.int64), found[positions]


def _check_metric(metric: str) -> str:
    if metric not in METRICS:
        raise ValueError(f"distance metric must be one of {', '.join(METRICS)}, got {metric!r}")
    return metric


class Found(NamedTuple):
    identifiers: np.ndarray
    distances: np.ndarray


class ExactRecentIndex:
    """The recent vectors, with the same calls as `VectorDb_diskann`."""

    def __init__(self, distance_metrics: str, vector_dtype, dimensions: int, max_vectors: int,
                 complexity: int, graph_degree: int, num_threads: int) -> None:
        self.distance_metrics = _check_metric(distance_metrics)
        self.dimensions = int(dimensions)
        self.max_vectors = int(max_vectors)
        self.num_threads = num_threads
        self.__vectors = np.empty((0, self.dimensions), float32)
        self.__labels = np.empty(0, uint32)

    def insert(self, vector, vector_id) -> None:
        self.batch_insert(np.asarray(vector, float32).reshape(1, -1), np.array([vector_id], uint32))

    def batch_insert(self, vectors, vector_ids) -> None:
        vectors = np.asarray(vectors, dtype=float32)
        labels = np.asarray(vector_ids, dtype=uint32).reshape(-1)
        try:
            vectors = vectors.reshape(len(labels), self.dimensions)
        except ValueError as error:
            raise VectorInsertionError(vector_ids, error) from error
        if len(self.__labels) + len(labels) > self.max_vectors:
            raise VectorInsertionError(
                vector_ids, ValueError(f"the index holds at most {self.max_vectors} vectors"))
        if len(np.unique(labels)) != len(labels) or np.isin(labels, self.__labels).any():
            raise VectorInsertionError(vector_ids, ValueError("a label is already in the index"))
        self.__vectors = np.concatenate([self.__vectors, vectors])
        self.__labels = np.concatenate([self.__labels, labels])

    def delete_vector(self, vector_id) -> None:
        self.delete_vectors([vector_id])

    def delete_vectors(self, vector_ids) -> None:
        keep = ~np.isin(self.__labels, np.asarray(vector_ids, dtype=uint32))
        self.__vectors, self.__labels = self.__vectors[keep], self.__labels[keep]

    def count(self) -> int:
        return len(self.__labels)

    def search_vector(self, query, k_neighbors, complexity):
        positions, found = nearest(self.__vectors, query, k_neighbors, self.distance_metrics)
        return self.__labels[positions], found

    def batch_search_vector(self, queries, k_neighbors, complexity):
        rows = [self.search_vector(query, k_neighbors, complexity) for query in queries]
        width = min((len(labels) for labels, _ in rows), default=0)
        return (np.array([r[0][:width] for r in rows], uint32).reshape(len(rows), width),
                np.array([r[1][:width] for r in rows], float32).reshape(len(rows), width))


class ExactStaticIndex:
    """A built generation's vector file, mapped rather than read, answering in positions."""

    def __init__(self, path: str | Path, metric: str) -> None:
        self.metric = _check_metric(metric)
        header = np.fromfile(path, dtype=np.int32, count=2)
        if len(header) != 2 or header[0] < 0 or header[1] < 1:
            raise ValueError(f"{path} has no valid vector header")
        count, dimensions = int(header[0]), int(header[1])
        self.vectors = np.memmap(path, dtype=float32, mode="r", offset=HEADER_BYTES,
                                 shape=(count, dimensions)) if count else np.empty((0, dimensions), float32)
        self.norms = squared_norms(self.vectors)

    def search(self, query, k: int, complexity: int, **_) -> Found:
        positions, found = nearest(self.vectors, query, k, self.metric, self.norms)
        return Found(positions, found)
