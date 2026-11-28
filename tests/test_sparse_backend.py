"""Regression & equivalence tests for FuzzyCat bugfixes and `backend='sparse_exact'`."""

from __future__ import annotations

import numpy as np
import pytest
from astrolink import AstroLink
from scipy import sparse
from sklearn import datasets

from fuzzycat.fuzzycat import FuzzyCat
from fuzzycat.sparse_backend import ClusterRecord, records_from_astrolink


def test_sample_weights_float64_regression():
    """Bug B1 regression: multiplicity >= 2 in one sample must NOT truncate 1/multiplicity to 0."""
    # Cluster A: sample 0 has two overlapping fragments; samples 1..3 have 1 each.
    # Cluster B: disjoint second cluster so FuzzyCat forms a multi-cluster dendrogram.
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
    # Identify Cluster A (points in [0..100))
    idx_a = int(np.argmax(fc.memberships[:, 50]))
    # Core points [5..94] appear in BOTH fragments of sample 0 (weight 0.5+0.5=1.0) + samples 1,2,3 -> p = 1.0!
    # With the old int32 bug, sample 0 contributed 0.0 -> p = 0.75!
    assert np.allclose(fc.memberships[idx_a, 5:95], 1.0, atol=1e-12)
    # Edge points [0..4] appear in 1 of 2 fragments of sample 0 (weight 0.5) + samples 1,2,3 -> 3.5 / 4 = 0.875
    assert np.allclose(fc.memberships[idx_a, 0:5], 0.875, atol=1e-12)


def test_dense_vs_sparse_exact_equivalence(tmp_path):
    """Exact numerical equivalence between dense and sparse_exact backends on make_moons + AstroLink."""
    rng = np.random.default_rng(7)
    n_points = 3000
    n_samples = 15
    P, _ = datasets.make_moons(n_points, noise=0.08, random_state=7)
    cdir = tmp_path / "Clusters"
    cdir.mkdir()

    recs = []
    for s in range(n_samples):
        al = AstroLink(P + rng.normal(0.0, 0.04, size=P.shape), verbose=0)
        al.run()
        s_recs = records_from_astrolink(s, al.ordering, al.clusters, al.ids, skip_root=True)
        recs.extend(s_recs)
        for r in s_recs:
            np.save(cdir / f"{s:02d}_{r.cluster_id}.npy", r.members)

    fc_dense = FuzzyCat(n_samples, n_points, directoryName=str(tmp_path), backend="dense")
    fc_dense.run()

    fc_sparse_dir = FuzzyCat(
        n_samples, n_points, directoryName=str(tmp_path), backend="sparse_exact", sparseMemberships=False
    )
    fc_sparse_dir.run()

    fc_sparse_mem = FuzzyCat(n_samples, n_points, backend="sparse_exact", sparseMemberships=True)
    fc_sparse_mem.runFromRecords(recs)

    assert fc_dense.fuzzyClusters.shape[0] == fc_sparse_dir.fuzzyClusters.shape[0] == fc_sparse_mem.fuzzyClusters.shape[0]
    n_fc = fc_dense.fuzzyClusters.shape[0]
    assert n_fc >= 2

    # Match clusters by membership vector (tie-breaking of disjoint 0-edge merges can permute order)
    mem_d = fc_dense.memberships
    mem_s = fc_sparse_dir.memberships
    mem_m = fc_sparse_mem.memberships.toarray()
    assert sparse.issparse(fc_sparse_mem.memberships)

    for i in range(n_fc):
        j_s = int(np.argmin(np.max(np.abs(mem_s - mem_d[i : i + 1]), axis=1)))
        j_m = int(np.argmin(np.max(np.abs(mem_m - mem_d[i : i + 1]), axis=1)))
        assert np.allclose(mem_d[i], mem_s[j_s], atol=1e-12)
        assert np.allclose(mem_d[i], mem_m[j_m], atol=1e-12)
        assert np.allclose(fc_dense.memberships_flat[i], fc_sparse_dir.memberships_flat[j_s], atol=1e-12)
        assert np.isclose(fc_dense.stabilities[i], fc_sparse_dir.stabilities[j_s], atol=1e-12)


def test_window_size_sorted_symmetry(tmp_path):
    """Bug B2 regression: windowSize behaves deterministically & symmetrically across backends."""
    cdir = tmp_path / "Clusters"
    cdir.mkdir()
    # Two clusters in samples 0..5, intentionally saved out of order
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
    # Parent-child hierarchy probability should equal 1.0 for 1-1 -> 1-1-1
    assert np.isclose(fc.fuzzyHierarchy.max(), 1.0)
