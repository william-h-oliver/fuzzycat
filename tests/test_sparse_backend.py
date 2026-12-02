"""Regression & equivalence tests for FuzzyCat bugfixes and `backend='sparse_exact'`."""

from __future__ import annotations

import numpy as np
import pytest
from astrolink import AstroLink
from scipy import sparse
from sklearn import datasets

from fuzzycat.fuzzycat import FuzzyCat
from fuzzycat.sparse_backend import (
    ClusterRecord,
    build_cluster_csr,
    compute_exact_sparse_jaccard_edges,
    records_from_astrolink,
)


def _write_records_to_dir(records: list[ClusterRecord], root_dir) -> None:
    cdir = root_dir / "Clusters"
    cdir.mkdir(exist_ok=True)
    for r in records:
        np.save(cdir / f"{r.sample_id:02d}_{r.cluster_id}.npy", r.members)


def _match_fuzzy_clusters(mem_ref: np.ndarray, mem_other: np.ndarray) -> np.ndarray:
    """Find bijective permutation `perm` so `mem_other[perm[i]]` matches `mem_ref[i]`."""
    n_fc = mem_ref.shape[0]
    assert mem_other.shape == mem_ref.shape
    perm = np.full(n_fc, -1, dtype=np.int64)
    used: set[int] = set()
    for i in range(n_fc):
        dists = np.max(np.abs(mem_other - mem_ref[i : i + 1]), axis=1)
        for j in np.argsort(dists):
            j_int = int(j)
            if j_int not in used:
                perm[i] = j_int
                used.add(j_int)
                break
    assert np.all(perm >= 0)
    return perm


def _assert_dense_sparse_equivalent(
    records: list[ClusterRecord],
    n_samples: int,
    n_points: int,
    tmp_path,
    window_size: int | None = None,
    min_intra: float = 0.5,
    max_inter: float = 0.5,
    min_stability: float = 0.5,
    check_intermediate: bool = True,
) -> tuple[FuzzyCat, FuzzyCat, FuzzyCat]:
    """Run dense, sparse_exact (from disk), and runFromRecords (sparse CSR output)
    on identical inputs and verify exact equivalence of intermediate & final outputs."""
    sorted_recs = sorted(records, key=lambda r: (r.sample_id, r.cluster_id))
    _write_records_to_dir(sorted_recs, tmp_path)

    fc_dense = FuzzyCat(
        n_samples,
        n_points,
        directoryName=str(tmp_path),
        windowSize=window_size,
        minIntraJaccardIndex=min_intra,
        maxInterJaccardIndex=max_inter,
        minStability=min_stability,
        backend="dense",
    )
    if check_intermediate:
        fc_dense.computeSimilarities()
        dense_pairs = fc_dense._pairs.copy()
        dense_edges = fc_dense._edges.copy()
        fc_dense.aggregate()
        fc_dense.extractFuzzyClusters()
    else:
        fc_dense.run()

    fc_sparse_dir = FuzzyCat(
        n_samples,
        n_points,
        directoryName=str(tmp_path),
        windowSize=window_size,
        minIntraJaccardIndex=min_intra,
        maxInterJaccardIndex=max_inter,
        minStability=min_stability,
        backend="sparse_exact",
        sparseMemberships=False,
    )
    fc_sparse_dir.run()

    fc_sparse_mem = FuzzyCat(
        n_samples,
        n_points,
        windowSize=window_size,
        minIntraJaccardIndex=min_intra,
        maxInterJaccardIndex=max_inter,
        minStability=min_stability,
        backend="sparse_exact",
        sparseMemberships=True,
    )
    fc_sparse_mem.runFromRecords(sorted_recs)

    # 1. Intermediate checks: exact non-zero pairwise Jaccard edges & per-cluster jaccardIndices
    if check_intermediate:
        C, _, sizes, sample_numbers, _, _ = build_cluster_csr(sorted_recs)
        sp_pairs, sp_edges = compute_exact_sparse_jaccard_edges(
            C, sizes, sample_numbers, window_size=window_size
        )
        pos = dense_edges > 0
        dense_edge_map = {
            (int(p[0]), int(p[1])): float(e)
            for p, e in zip(dense_pairs[pos], dense_edges[pos])
        }
        sparse_edge_map = {
            (int(p[0]), int(p[1])): float(e) for p, e in zip(sp_pairs, sp_edges)
        }
        assert set(dense_edge_map.keys()) == set(sparse_edge_map.keys()), (
            "Non-zero pairwise Jaccard edge sets differ between dense and sparse_exact!"
        )
        for key, d_val in dense_edge_map.items():
            assert np.isclose(d_val, sparse_edge_map[key], atol=1e-6), (
                f"Jaccard mismatch on pair {key}: dense={d_val} vs sparse={sparse_edge_map[key]}"
            )

        # Per-cluster jaccardIndices (compare sorted multisets so equal-weight tie
        # permutations don't cause false failures while verifying exact values)
        assert np.allclose(
            np.sort(fc_dense.jaccardIndices),
            np.sort(fc_sparse_dir.jaccardIndices),
            atol=1e-6,
        )
        assert np.allclose(
            np.sort(fc_dense.jaccardIndices),
            np.sort(fc_sparse_mem.jaccardIndices),
            atol=1e-6,
        )

    # 2. Final fuzzyClusters count & outputs
    n_fc = fc_dense.fuzzyClusters.shape[0]
    assert fc_sparse_dir.fuzzyClusters.shape[0] == n_fc
    assert fc_sparse_mem.fuzzyClusters.shape[0] == n_fc
    assert sparse.issparse(fc_sparse_mem.memberships)
    assert sparse.issparse(fc_sparse_mem.memberships_flat)
    assert sparse.issparse(fc_sparse_mem.fuzzyHierarchy)

    if n_fc > 0:
        mem_d = fc_dense.memberships
        mem_s = fc_sparse_dir.memberships
        mem_m = fc_sparse_mem.memberships.toarray()

        perm_s = _match_fuzzy_clusters(mem_d, mem_s)
        perm_m = _match_fuzzy_clusters(mem_d, mem_m)

        assert np.allclose(mem_d, mem_s[perm_s], atol=1e-12)
        assert np.allclose(mem_d, mem_m[perm_m], atol=1e-12)
        assert np.allclose(fc_dense.memberships_flat, fc_sparse_dir.memberships_flat[perm_s], atol=1e-12)
        assert np.allclose(
            fc_dense.memberships_flat, fc_sparse_mem.memberships_flat.toarray()[perm_m], atol=1e-12
        )
        assert np.allclose(fc_dense.stabilities, fc_sparse_dir.stabilities[perm_s], atol=1e-12)
        assert np.allclose(fc_dense.stabilities, fc_sparse_mem.stabilities[perm_m], atol=1e-12)
        assert np.allclose(
            fc_dense.intraJaccardIndices, fc_sparse_dir.intraJaccardIndices[perm_s], atol=1e-6
        )
        assert np.allclose(
            fc_dense.interJaccardIndices, fc_sparse_dir.interJaccardIndices[perm_s], atol=1e-6
        )

        # Permuted fuzzyHierarchy equivalence
        hier_d = fc_dense.fuzzyHierarchy
        hier_s = fc_sparse_dir.fuzzyHierarchy[np.ix_(perm_s, perm_s)]
        hier_m = fc_sparse_mem.fuzzyHierarchy.toarray()[np.ix_(perm_m, perm_m)]
        assert np.allclose(hier_d, hier_s, atol=1e-12)
        assert np.allclose(hier_d, hier_m, atol=1e-12)

    return fc_dense, fc_sparse_dir, fc_sparse_mem


def test_sample_weights_float64_regression():
    """Bug B1 regression: multiplicity >= 2 in one sample must NOT truncate 1/multiplicity to 0."""
    recs = [
        ClusterRecord(0, "1-1", np.arange(0, 95, dtype=np.int64)),
        ClusterRecord(0, "1-2", np.arange(5, 100, dtype=np.int64)),
        ClusterRecord(1, "1-1", np.arange(0, 100, dtype=np.int64)),
        ClusterRecord(2, "1-1", np.arange(0, 100, dtype=np.int64)),
        ClusterRecord(3, "1-1", np.arange(0, 100, dtype=np.int64)),
        ClusterRecord(0, "1-3", np.arange(200, 280, dtype=np.int64)),
        ClusterRecord(1, "1-2", np.arange(200, 280, dtype=np.int64)),
        ClusterRecord(2, "1-2", np.arange(200, 280, dtype=np.int64)),
        ClusterRecord(3, "1-2", np.arange(200, 280, dtype=np.int64)),
    ]
    fc = FuzzyCat(
        nSamples=4,
        nPoints=300,
        backend="sparse_exact",
        sparseMemberships=False,
    )
    fc.runFromRecords(recs)
    assert fc.fuzzyClusters.shape[0] == 2
    assert np.allclose(fc.stabilities, 1.0)
    idx_a = int(np.argmax(fc.memberships[:, 50]))
    assert np.allclose(fc.memberships[idx_a, 5:95], 1.0, atol=1e-12)
    assert np.allclose(fc.memberships[idx_a, 0:5], 0.875, atol=1e-12)


def test_dense_vs_sparse_exact_equivalence(tmp_path):
    """Exact numerical equivalence (including intermediate Jaccard edges,
    jaccardIndices, memberships, memberships_flat, stabilities, and
    fuzzyHierarchy) between dense and sparse_exact backends on make_moons + AstroLink."""
    rng = np.random.default_rng(7)
    n_points = 3000
    n_samples = 15
    P, _ = datasets.make_moons(n_points, noise=0.08, random_state=7)

    recs = []
    for s in range(n_samples):
        al = AstroLink(P + rng.normal(0.0, 0.04, size=P.shape), verbose=0)
        al.run()
        recs.extend(records_from_astrolink(s, al.ordering, al.clusters, al.ids, skip_root=True))

    fc_d, _, _ = _assert_dense_sparse_equivalent(
        recs, n_samples, n_points, tmp_path, check_intermediate=True
    )
    assert fc_d.fuzzyClusters.shape[0] >= 2


def test_equiv_disjoint_clusters(tmp_path):
    """Dense vs sparse_exact equivalence with strictly disjoint clusters."""
    recs = []
    for s in range(5):
        recs.append(ClusterRecord(s, "1-1", np.arange(0, 40, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-2", np.arange(100, 145, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-3", np.arange(200, 230, dtype=np.int64)))

    fc_d, _, _ = _assert_dense_sparse_equivalent(recs, 5, 300, tmp_path)
    assert fc_d.fuzzyClusters.shape[0] == 3
    assert np.allclose(fc_d.stabilities, 1.0)
    assert np.allclose(fc_d.fuzzyHierarchy, 0.0)


def test_equiv_identical_clusters(tmp_path):
    """Dense vs sparse_exact equivalence when clusters are identical across realizations."""
    recs = []
    for s in range(6):
        recs.append(ClusterRecord(s, "1-1", np.arange(10, 60, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-2", np.arange(110, 160, dtype=np.int64)))

    fc_d, _, _ = _assert_dense_sparse_equivalent(recs, 6, 200, tmp_path)
    assert fc_d.fuzzyClusters.shape[0] == 2
    assert np.allclose(fc_d.intraJaccardIndices, 1.0)
    assert np.allclose(fc_d.interJaccardIndices, 0.0)
    assert np.allclose(fc_d.stabilities, 1.0)


def test_equiv_nested_clusters(tmp_path):
    """Dense vs sparse_exact equivalence on a multi-level nested cluster hierarchy
    with non-trivial fuzzyHierarchy probabilities (both 1.0 and fractional) and
    memberships_flat != memberships."""
    recs = []
    for s in range(6):
        # Root-level parent cluster 1-1 containing two children 1-1-1 and 1-1-2
        recs.append(ClusterRecord(s, "1-1", np.arange(0, 120, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-1-1", np.arange(0, 40, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-1-2", np.arange(80, 120, dtype=np.int64)))
        # Deepest sub-cluster present in 4 of 6 realizations (stability = 4/6)
        if s < 4:
            recs.append(ClusterRecord(s, "1-1-1-1", np.arange(0, 15, dtype=np.int64)))
        # Separate disjoint cluster 1-2
        recs.append(ClusterRecord(s, "1-2", np.arange(200, 260, dtype=np.int64)))

    fc_d, _, _ = _assert_dense_sparse_equivalent(recs, 6, 300, tmp_path)
    assert fc_d.fuzzyClusters.shape[0] == 5
    # Non-trivial hierarchy probabilities must be present and verified equal across backends
    assert np.any(np.isclose(fc_d.fuzzyHierarchy, 1.0))
    assert not np.allclose(fc_d.memberships, fc_d.memberships_flat)


def test_equiv_multiple_overlapping_clusters_within_realisation(tmp_path):
    """Dense vs sparse_exact equivalence when single realizations contribute
    multiple overlapping fragments to the same fuzzy cluster."""
    recs = [
        # Realization 0 splits cluster A into 2 overlapping fragments
        ClusterRecord(0, "1-1", np.arange(0, 90, dtype=np.int64)),
        ClusterRecord(0, "1-2", np.arange(10, 100, dtype=np.int64)),
        # Realization 1 splits cluster A into 3 overlapping fragments
        ClusterRecord(1, "1-1", np.arange(0, 88, dtype=np.int64)),
        ClusterRecord(1, "1-2", np.arange(6, 94, dtype=np.int64)),
        ClusterRecord(1, "1-3", np.arange(12, 100, dtype=np.int64)),
        # Realizations 2..4 have 1 intact cluster A
        ClusterRecord(2, "1-1", np.arange(0, 100, dtype=np.int64)),
        ClusterRecord(3, "1-1", np.arange(0, 100, dtype=np.int64)),
        ClusterRecord(4, "1-1", np.arange(0, 100, dtype=np.int64)),
        # Disjoint cluster B across all 5 realizations
        ClusterRecord(0, "1-3", np.arange(180, 240, dtype=np.int64)),
        ClusterRecord(1, "1-4", np.arange(180, 240, dtype=np.int64)),
        ClusterRecord(2, "1-2", np.arange(180, 240, dtype=np.int64)),
        ClusterRecord(3, "1-2", np.arange(180, 240, dtype=np.int64)),
        ClusterRecord(4, "1-2", np.arange(180, 240, dtype=np.int64)),
    ]
    fc_d, _, _ = _assert_dense_sparse_equivalent(recs, 5, 260, tmp_path)
    assert fc_d.fuzzyClusters.shape[0] == 2


def test_equiv_unequal_cluster_sizes(tmp_path):
    """Dense vs sparse_exact equivalence across clusters spanning orders of magnitude in size."""
    recs = []
    for s in range(5):
        # Tiny (5 pts), small (40 pts), medium (300 pts), large (1500 pts)
        recs.append(ClusterRecord(s, "1-1", np.arange(0, 5 + (s % 2), dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-2", np.arange(20, 60 + s, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-3", np.arange(100, 400 + 3 * s, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-4", np.arange(500, 2000 + 5 * s, dtype=np.int64)))

    fc_d, _, _ = _assert_dense_sparse_equivalent(recs, 5, 2100, tmp_path)
    assert fc_d.fuzzyClusters.shape[0] == 4


def test_equiv_equal_jaccard_indices(tmp_path):
    """Dense vs sparse_exact equivalence when multiple cluster pairs have
    strictly identical Jaccard indices (exact edge-weight ties)."""
    # Construct two clusters where every realization-to-realization pair has
    # exact Jaccard = 16 / (20 + 20 - 16) = 16 / 24 = 2/3, plus two pairs at
    # exact Jaccard = 10 / (20 + 20 - 10) = 10 / 30 = 1/3 across bridge clusters.
    recs = [
        # Cluster A family (4 realizations, identical overlap J = 18/22 = 9/11 for several pairs)
        ClusterRecord(0, "1-1", np.arange(0, 20, dtype=np.int64)),
        ClusterRecord(1, "1-1", np.arange(2, 22, dtype=np.int64)),
        ClusterRecord(2, "1-1", np.arange(0, 20, dtype=np.int64)),
        ClusterRecord(3, "1-1", np.arange(2, 22, dtype=np.int64)),
        # Cluster B family (exact same size & overlap structure -> identical Jaccard values!)
        ClusterRecord(0, "1-2", np.arange(100, 120, dtype=np.int64)),
        ClusterRecord(1, "1-2", np.arange(102, 122, dtype=np.int64)),
        ClusterRecord(2, "1-2", np.arange(100, 120, dtype=np.int64)),
        ClusterRecord(3, "1-2", np.arange(102, 122, dtype=np.int64)),
        # Cluster C family with exact J = 0.75 between consecutive pairs (15 / 20)
        ClusterRecord(0, "1-3", np.arange(200, 220, dtype=np.int64)),
        ClusterRecord(1, "1-3", np.arange(200, 215, dtype=np.int64)),
        ClusterRecord(2, "1-3", np.arange(200, 220, dtype=np.int64)),
        ClusterRecord(3, "1-3", np.arange(200, 215, dtype=np.int64)),
    ]
    fc_d, _, _ = _assert_dense_sparse_equivalent(recs, 4, 250, tmp_path)
    assert fc_d.fuzzyClusters.shape[0] == 3


def test_window_size_sorted_symmetry(tmp_path):
    """Bug B2 regression: windowSize behaves deterministically & symmetrically across backends."""
    cdir = tmp_path / "Clusters"
    cdir.mkdir()
    for s in [4, 1, 5, 0, 3, 2]:
        np.save(cdir / f"{s:02d}_1-1.npy", np.arange(0, 50, dtype=np.int64))
        np.save(cdir / f"{s:02d}_1-2.npy", np.arange(100, 150, dtype=np.int64))

    fc_d = FuzzyCat(6, 200, directoryName=str(tmp_path), windowSize=2, backend="dense")
    fc_d.run()
    fc_s = FuzzyCat(
        6, 200, directoryName=str(tmp_path), windowSize=2, backend="sparse_exact", sparseMemberships=False
    )
    fc_s.run()

    assert fc_d.fuzzyClusters.shape[0] == fc_s.fuzzyClusters.shape[0] == 2
    assert np.allclose(sorted(fc_d.stabilities), sorted(fc_s.stabilities), atol=1e-12)


def test_auto_backend_selection_by_cluster_count_and_points():
    """Verify backend='auto' triggers sparse_exact when n_clusters >= 1,000
    (even at small nPoints), when nPoints >= 100,000, or when sparseMemberships=True."""
    fc_small = FuzzyCat(nSamples=5, nPoints=1_000, backend="auto")
    assert not fc_small._use_sparse_backend(n_clusters=50)
    assert fc_small._use_sparse_backend(n_clusters=1_000)

    fc_big_n = FuzzyCat(nSamples=5, nPoints=100_000, backend="auto")
    assert fc_big_n._use_sparse_backend(n_clusters=10)

    fc_sparse_mem = FuzzyCat(nSamples=5, nPoints=1_000, backend="auto", sparseMemberships=True)
    assert fc_sparse_mem._use_sparse_backend(n_clusters=10)

    fc_forced_dense = FuzzyCat(nSamples=5, nPoints=500_000, backend="dense")
    assert not fc_forced_dense._use_sparse_backend(n_clusters=50_000)

    fc_forced_sparse = FuzzyCat(nSamples=5, nPoints=100, backend="sparse_exact")
    assert fc_forced_sparse._use_sparse_backend(n_clusters=5)


def test_sparse_backend_reuses_cached_files_without_dense_fallback(tmp_path):
    """When clusterFileNames.npy/pairs.npy/edges.npy already exist on disk and
    backend='sparse_exact' (with sparseMemberships=True), run() must still execute
    the sparse pipeline rather than falling back to dense allocation."""
    recs = []
    for s in range(5):
        recs.append(ClusterRecord(s, "1-1", np.arange(0, 60, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-1-1", np.arange(0, 25, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-2", np.arange(120, 180, dtype=np.int64)))
    _write_records_to_dir(recs, tmp_path)

    # First run with checkpoint=True to materialize cached files on disk
    fc_first = FuzzyCat(
        5, 200, directoryName=str(tmp_path), checkpoint=True, backend="sparse_exact", sparseMemberships=True
    )
    fc_first.run()
    assert (tmp_path / "clusterFileNames.npy").exists()
    assert (tmp_path / "pairs.npy").exists()
    assert (tmp_path / "edges.npy").exists()

    # Second run sees cached files and must stay on the sparse path
    fc_cached = FuzzyCat(
        5, 200, directoryName=str(tmp_path), backend="sparse_exact", sparseMemberships=True
    )
    fc_cached.run()
    assert sparse.issparse(fc_cached.memberships)
    assert fc_cached.fuzzyClusters.shape == fc_first.fuzzyClusters.shape
    perm = _match_fuzzy_clusters(fc_first.memberships.toarray(), fc_cached.memberships.toarray())
    assert np.allclose(fc_first.memberships.toarray(), fc_cached.memberships.toarray()[perm], atol=1e-12)
    assert np.allclose(
        fc_first.fuzzyHierarchy.toarray(),
        fc_cached.fuzzyHierarchy.toarray()[np.ix_(perm, perm)],
        atol=1e-12,
    )


def test_billion_point_sparse_scale():
    """Verify sparse_exact handles nPoints = 2,000,000,000 without allocating dense arrays."""
    n_points = 2_000_000_000
    n_samples = 10
    recs = []
    for s in range(n_samples):
        recs.append(ClusterRecord(s, "1-1", np.arange(1_000_000, 1_000_080, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-1-1", np.arange(1_000_000, 1_000_030, dtype=np.int64)))
        recs.append(ClusterRecord(s, "1-2", np.arange(1_500_000_000, 1_500_000_060, dtype=np.int64)))

    fc = FuzzyCat(n_samples, n_points, backend="sparse_exact", sparseMemberships=True)
    fc.runFromRecords(recs)

    assert fc.fuzzyClusters.shape[0] == 3
    assert sparse.issparse(fc.memberships)
    assert fc.memberships.shape == (3, n_points)
    assert fc.memberships.nnz == 80 + 30 + 60
    assert np.allclose(fc.stabilities, 1.0)
    assert np.isclose(fc.fuzzyHierarchy.max(), 1.0)
