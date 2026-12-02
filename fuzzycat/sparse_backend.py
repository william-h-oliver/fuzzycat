"""Exact sparse inverted-index backend for FuzzyCat.

Scales FuzzyCat to billion-point datasets (e.g., Gaia DR4 with N ~ 2e9 stars
and K ~ 3-5e5 crisp cluster realizations) while remaining mathematically
identical to the dense algorithm (with the int32 `sampleWeights` truncation
bug fixed).

Key components:
- Chunked CSR SpGEMM (`C @ C.T`) over active points only: 100% exact Jaccard
  similarities on non-zero overlapping pairs only (no O(K^2) pair array, no
  dense bit-packed N_points vectors, no approximate-NN recall loss).
- Zero-allocation Union-Find + singly-linked list Kruskal MST aggregation with
  parallel early-exit stability computation (O(K * min(group_size, nSamples))).
- Sparse CSR membership and hierarchy accumulation (`W_mem @ C`) with
  O(K * depth) hash-table ancestor lookup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numba import njit, prange
from scipy import sparse


@dataclass
class ClusterRecord:
    """Single crisp cluster represented by integer point indices."""

    sample_id: int
    cluster_id: str
    members: np.ndarray


def records_from_astrolink(
    sample_id: int,
    ordering: np.ndarray,
    clusters: np.ndarray,
    ids: Sequence[str],
    skip_root: bool = True,
) -> list[ClusterRecord]:
    """Construct ClusterRecord list directly from an AstroLink instance."""
    start_idx = 1 if skip_root else 0
    recs: list[ClusterRecord] = []
    for clst, cid in zip(clusters[start_idx:], ids[start_idx:]):
        members = np.asarray(ordering[int(clst[0]) : int(clst[1])], dtype=np.int64)
        recs.append(ClusterRecord(sample_id=int(sample_id), cluster_id=str(cid), members=members))
    return recs


def build_cluster_csr(
    records: Sequence[ClusterRecord],
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Pack crisp ClusterRecords into a compact binary CSR matrix over active points."""
    n_clusters = len(records)
    if n_clusters == 0:
        return (
            sparse.csr_matrix((0, 0), dtype=np.uint8),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.uint32),
            [],
            np.empty(0, dtype=str),
        )

    sizes = np.array([len(r.members) for r in records], dtype=np.int64)
    total_nnz = int(sizes.sum())
    indptr = np.empty(n_clusters + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(sizes, out=indptr[1:])

    all_members = np.empty(total_nnz, dtype=np.int64)
    sample_numbers = np.empty(n_clusters, dtype=np.uint32)
    cluster_ids: list[str] = []
    cluster_names: list[str] = []

    for idx, r in enumerate(records):
        s0, s1 = indptr[idx], indptr[idx + 1]
        all_members[s0:s1] = r.members
        sample_numbers[idx] = np.uint32(r.sample_id)
        cluster_ids.append(r.cluster_id)
        cluster_names.append(f"{r.sample_id}_{r.cluster_id}")

    active_ids, compact_cols = np.unique(all_members, return_inverse=True)
    C = sparse.csr_matrix(
        (np.ones(total_nnz, dtype=np.uint8), compact_cols.astype(np.int32, copy=False), indptr),
        shape=(n_clusters, active_ids.size),
        dtype=np.uint8,
    )
    C.sum_duplicates()
    C.data[:] = 1
    C.sort_indices()
    sizes = np.diff(C.indptr).astype(np.int64)
    return C, active_ids, sizes, sample_numbers, cluster_ids, np.array(cluster_names)


def compute_exact_sparse_jaccard_edges(
    C: sparse.csr_matrix,
    cluster_sizes: np.ndarray,
    sample_numbers: np.ndarray,
    window_size: int | None = None,
    block_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact non-zero pairwise Jaccard edges via chunked CSR C @ C.T."""
    n_clusters = C.shape[0]
    if n_clusters < 2:
        return np.empty((0, 2), dtype=np.uint32), np.empty(0, dtype=np.float32)

    C_int = C.astype(np.int32, copy=False)
    CT_int = C_int.T.tocsr()

    pair_chunks: list[np.ndarray] = []
    edge_chunks: list[np.ndarray] = []
    sizes_f = cluster_sizes.astype(np.float64)
    samples_i = sample_numbers.astype(np.int64)

    for r0 in range(0, n_clusters, block_size):
        r1 = min(r0 + block_size, n_clusters)
        inter_blk = (C_int[r0:r1] @ CT_int).tocoo()
        if inter_blk.nnz == 0:
            continue

        rows = inter_blk.row.astype(np.int64) + r0
        cols = inter_blk.col.astype(np.int64)
        inter = inter_blk.data.astype(np.float64)

        mask = rows < cols
        if window_size is not None:
            mask &= np.abs(samples_i[rows] - samples_i[cols]) < window_size
        if not np.any(mask):
            continue

        rows = rows[mask]
        cols = cols[mask]
        inter = inter[mask]
        jacc = (inter / (sizes_f[rows] + sizes_f[cols] - inter)).astype(np.float32)

        pair_chunks.append(np.column_stack((rows.astype(np.uint32), cols.astype(np.uint32))))
        edge_chunks.append(jacc)

    if not pair_chunks:
        return np.empty((0, 2), dtype=np.uint32), np.empty(0, dtype=np.float32)

    return np.vstack(pair_chunks), np.concatenate(edge_chunks)


@njit(fastmath=True)
def _uf_find(parent: np.ndarray, x: np.uint32) -> np.uint32:
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(fastmath=True, parallel=True)
def _compute_stabilities_fast_njit(
    groups: np.ndarray,
    sample_ordered: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Parallel O(min(group_size, n_samples)) stability counter with early exit."""
    n_groups = groups.shape[0]
    stabilities = np.empty(n_groups, dtype=np.float64)
    inv_n = 1.0 / float(n_samples)
    for i in prange(n_groups):
        g0 = groups[i, 0]
        g1 = groups[i, 1]
        seen = np.zeros(n_samples, dtype=np.uint8)
        uniq_cnt = 0
        for pos in range(g0, g1):
            s = sample_ordered[pos]
            if seen[s] == 0:
                seen[s] = 1
                uniq_cnt += 1
                if uniq_cnt == n_samples:
                    break
        stabilities[i] = float(uniq_cnt) * inv_n
    return stabilities


@njit(fastmath=True)
def aggregate_sparse_njit(
    pairs: np.ndarray,
    edges: np.ndarray,
    sample_numbers: np.ndarray,
    n_samples: int,
):
    """Zero-allocation Union-Find + linked-list Kruskal MST aggregation."""
    n_clusters = sample_numbers.size
    sentinel = np.uint32(n_clusters)
    sort_ind = np.argsort(edges)[::-1]
    pairs_sorted = pairs[sort_ind]
    edges_sorted = edges[sort_ind]

    node_group = np.full(n_clusters, sentinel, dtype=np.uint32)
    jaccard_indices = np.zeros(n_clusters, dtype=np.float32)
    next_node = np.full(n_clusters, sentinel, dtype=np.uint32)

    max_g = n_clusters
    uf_parent = np.arange(max_g, dtype=np.uint32)
    head_node = np.full(max_g, sentinel, dtype=np.uint32)
    tail_node = np.full(max_g, sentinel, dtype=np.uint32)

    starts_leq = np.zeros(max_g, dtype=np.uint32)
    sizes_leq = np.zeros(max_g, dtype=np.uint32)
    intra_ji_leq = np.zeros(max_g, dtype=np.float32)
    inter_ji_leq = np.zeros(max_g, dtype=np.float32)

    starts_geq = np.zeros(max_g, dtype=np.uint32)
    sizes_geq = np.zeros(max_g, dtype=np.uint32)
    intra_ji_geq = np.zeros(max_g, dtype=np.float32)
    inter_ji_geq = np.zeros(max_g, dtype=np.float32)

    child_head = np.full(max_g, sentinel, dtype=np.uint32)
    child_next = np.full(max_g, sentinel, dtype=np.uint32)

    count = np.uint32(0)

    for idx_e in range(edges_sorted.size):
        edge = edges_sorted[idx_e]
        if edge <= 0.0:
            break
        p0 = pairs_sorted[idx_e, 0]
        p1 = pairs_sorted[idx_e, 1]
        g0_raw = node_group[p0]
        g1_raw = node_group[p1]
        id_0 = _uf_find(uf_parent, g0_raw) if g0_raw != sentinel else sentinel
        id_1 = _uf_find(uf_parent, g1_raw) if g1_raw != sentinel else sentinel

        if id_0 != sentinel:
            if id_0 == id_1:
                pass
            elif id_1 == sentinel:
                node_group[p1] = id_0
                jaccard_indices[p1] = edge
                next_node[tail_node[id_0]] = p1
                tail_node[id_0] = p1
                sizes_leq[id_0] += np.uint32(1)
            else:
                if sizes_leq[id_0] < sizes_leq[id_1]:
                    id_0, id_1 = id_1, id_0
                uf_parent[id_1] = id_0
                next_node[tail_node[id_0]] = head_node[id_1]
                tail_node[id_0] = tail_node[id_1]

                starts_geq[id_1] = starts_leq[id_0]
                sizes_geq[id_1] = sizes_leq[id_0]
                intra_ji_geq[id_1] = intra_ji_leq[id_0]
                inter_ji_geq[id_1] = edge

                starts_leq[id_1] += sizes_leq[id_0]
                sizes_leq[id_0] += sizes_leq[id_1]
                if intra_ji_leq[id_1] > intra_ji_leq[id_0]:
                    intra_ji_leq[id_0] = intra_ji_leq[id_1]
                inter_ji_leq[id_1] = edge

                child_next[id_1] = child_head[id_0]
                child_head[id_0] = id_1
        elif id_1 == sentinel:
            g_new = count
            count += np.uint32(1)
            node_group[p0] = g_new
            node_group[p1] = g_new
            jaccard_indices[p0] = edge
            jaccard_indices[p1] = edge
            head_node[g_new] = p0
            next_node[p0] = p1
            tail_node[g_new] = p1
            sizes_leq[g_new] = np.uint32(2)
            intra_ji_leq[g_new] = edge
        else:
            node_group[p0] = id_1
            jaccard_indices[p0] = edge
            next_node[tail_node[id_1]] = p0
            tail_node[id_1] = p0
            sizes_leq[id_1] += np.uint32(1)
            if edge > intra_ji_leq[id_1]:
                intra_ji_leq[id_1] = edge

    # Promote isolated clusters (0 overlap with all other clusters) to size-1 groups
    for c_idx in range(n_clusters):
        if node_group[c_idx] == sentinel:
            g_new = count
            count += np.uint32(1)
            c_u = np.uint32(c_idx)
            node_group[c_idx] = g_new
            head_node[g_new] = c_u
            tail_node[g_new] = c_u
            sizes_leq[g_new] = np.uint32(1)

    n_created = int(count)
    root_ids = np.empty(n_created, dtype=np.uint32)
    root_sizes = np.empty(n_created, dtype=np.int64)
    n_roots = 0
    for g in range(n_created):
        if uf_parent[g] == np.uint32(g):
            root_ids[n_roots] = np.uint32(g)
            root_sizes[n_roots] = np.int64(sizes_leq[g])
            n_roots += 1

    if n_roots == 1:
        id_final = root_ids[0]
    else:
        order_r = np.argsort(root_sizes[:n_roots])
        id_final = root_ids[order_r[n_roots - 1]]
        for k in range(n_roots - 2, -1, -1):
            id_leq = root_ids[order_r[k]]
            size_leq = sizes_leq[id_leq]
            next_node[tail_node[id_final]] = head_node[id_leq]
            tail_node[id_final] = tail_node[id_leq]
            starts_geq[id_leq] = starts_leq[id_final]
            sizes_geq[id_leq] = sizes_leq[id_final]
            intra_ji_geq[id_leq] = intra_ji_leq[id_final]
            starts_leq[id_leq] += sizes_leq[id_final]
            sizes_leq[id_final] += size_leq
            child_next[id_leq] = child_head[id_final]
            child_head[id_final] = id_leq

    ordering = np.empty(n_clusters, dtype=np.uint32)
    cur = head_node[id_final]
    pos = 0
    while cur != sentinel:
        ordering[pos] = cur
        cur = next_node[cur]
        pos += 1

    stack = np.empty(n_created, dtype=np.uint32)
    sp = 0
    stack[sp] = id_final
    sp += 1
    while sp > 0:
        sp -= 1
        id_leq = stack[sp]
        ch = child_head[id_leq]
        start_adjust = starts_leq[id_leq]
        while ch != sentinel:
            starts_leq[ch] += start_adjust
            starts_geq[ch] += start_adjust
            stack[sp] = ch
            sp += 1
            ch = child_next[ch]

    if n_created <= 1:
        return (
            jaccard_indices,
            ordering,
            np.empty((0, 2), dtype=np.uint32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float64),
        )

    id_f = int(id_final)
    n_out = n_created - 1
    groups = np.empty((2 * n_out, 2), dtype=np.uint32)
    intra_groups = np.empty(2 * n_out, dtype=np.float32)
    inter_groups = np.empty(2 * n_out, dtype=np.float32)

    out_i = 0
    for g in range(n_created):
        if g == id_f:
            continue
        s0 = starts_leq[g]
        groups[out_i, 0] = s0
        groups[out_i, 1] = s0 + sizes_leq[g]
        intra_groups[out_i] = intra_ji_leq[g]
        inter_groups[out_i] = inter_ji_leq[g]

        sg0 = starts_geq[g]
        groups[n_out + out_i, 0] = sg0
        groups[n_out + out_i, 1] = sg0 + sizes_geq[g]
        intra_groups[n_out + out_i] = intra_ji_geq[g]
        inter_groups[n_out + out_i] = inter_ji_geq[g]
        out_i += 1

    sample_ordered = sample_numbers[ordering]
    stabilities_groups = _compute_stabilities_fast_njit(groups, sample_ordered, n_samples)
    return jaccard_indices, ordering, groups, intra_groups, inter_groups, stabilities_groups


def extract_sparse_memberships(
    C: sparse.csr_matrix,
    active_ids: np.ndarray,
    sample_numbers: np.ndarray,
    cluster_ids: Sequence[str],
    ordering: np.ndarray,
    fuzzy_clusters: np.ndarray,
    stabilities: np.ndarray,
    n_samples: int,
    n_points: int,
    which_fc: np.ndarray,
    sample_weights: np.ndarray,
    sparse_output: bool = True,
):
    """Compute exact memberships, memberships_flat, and fuzzyHierarchy via sparse SpMM."""
    n_fc = int(fuzzy_clusters.shape[0])
    if n_fc == 0:
        if sparse_output:
            return (
                sparse.csr_matrix((0, n_points), dtype=np.float64),
                sparse.csr_matrix((0, n_points), dtype=np.float64),
                sparse.csr_matrix((0, 0), dtype=np.float64),
            )
        return np.zeros((0, n_points)), np.zeros((0, n_points)), np.zeros((0, 0))

    sample_cid_to_idx: dict[tuple[int, str], int] = {
        (int(sample_numbers[i]), cluster_ids[i]): i for i in range(len(cluster_ids))
    }

    mem_rows, mem_cols, mem_vals = [], [], []
    corr_rows, corr_cols, corr_vals = [], [], []
    hier_rows, hier_cols, hier_vals = [], [], []

    for i in range(len(cluster_ids)):
        fc_i = int(which_fc[i])
        if fc_i == -1:
            continue
        s_i = int(sample_numbers[i])
        w_i = float(sample_weights[s_i, fc_i])
        mem_rows.append(fc_i)
        mem_cols.append(i)
        mem_vals.append(w_i)

        cid = cluster_ids[i]
        if "-" in cid:
            parts = cid.split("-")
            parent_fcs: set[int] = set()
            for depth_k in range(1, len(parts)):
                anc_idx = sample_cid_to_idx.get((s_i, "-".join(parts[:depth_k])))
                if anc_idx is not None:
                    p_fc = int(which_fc[anc_idx])
                    if p_fc != -1 and p_fc != fc_i:
                        parent_fcs.add(p_fc)
            for p_fc in parent_fcs:
                w_pair = w_i * float(sample_weights[s_i, p_fc])
                corr_rows.append(p_fc)
                corr_cols.append(i)
                corr_vals.append(w_pair)
                hier_rows.append(p_fc)
                hier_cols.append(fc_i)
                hier_vals.append(w_pair)

    K = len(cluster_ids)
    C_f64 = C.astype(np.float64, copy=False)
    W_mem = sparse.csr_matrix((mem_vals, (mem_rows, mem_cols)), shape=(n_fc, K), dtype=np.float64)
    W_corr = sparse.csr_matrix((corr_vals, (corr_rows, corr_cols)), shape=(n_fc, K), dtype=np.float64)

    inv_norm = 1.0 / (n_samples * stabilities)
    diag_norm = sparse.diags(inv_norm, format="csr")

    mem_active = (diag_norm @ (W_mem @ C_f64)).tocsr()
    corr_active = (diag_norm @ (W_corr @ C_f64)).tocsr()
    flat_active = (mem_active - corr_active).tocsr()
    flat_active.eliminate_zeros()

    H = (sparse.csr_matrix((hier_vals, (hier_rows, hier_cols)), shape=(n_fc, n_fc), dtype=np.float64) @ diag_norm).tocsr()

    if active_ids.size > 0 and int(active_ids[-1]) < n_points:
        mem_csr = sparse.csr_matrix(
            (mem_active.data, active_ids[mem_active.indices], mem_active.indptr),
            shape=(n_fc, n_points),
            dtype=np.float64,
        )
        flat_csr = sparse.csr_matrix(
            (flat_active.data, active_ids[flat_active.indices], flat_active.indptr),
            shape=(n_fc, n_points),
            dtype=np.float64,
        )
    else:
        mem_csr = mem_active
        flat_csr = flat_active

    if sparse_output:
        return mem_csr, flat_csr, H
    return mem_csr.toarray(), flat_csr.toarray(), H.toarray()
