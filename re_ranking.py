import numpy as np


def re_ranking(q_g_dist, q_q_dist, g_g_dist, k1=20, k2=6, lambda_value=0.3):
    # Re-ranking with k-reciprocal encoding.
    # Adapted from Zhong et al. CVPR 2017.
    original_dist = np.concatenate(
        [
            np.concatenate([q_q_dist, q_g_dist], axis=1),
            np.concatenate([q_g_dist.T, g_g_dist], axis=1),
        ],
        axis=0,
    )
    original_dist = np.power(original_dist, 2).astype(np.float32)
    original_dist = np.transpose(1.0 * original_dist / np.max(original_dist, axis=0))
    V = np.zeros_like(original_dist).astype(np.float32)
    all_num = original_dist.shape[0]
    for i in range(all_num):
        forward_k_neigh_index = np.argsort(original_dist[i])[: k1 + 1]
        backward_k_neigh_index = np.argsort(original_dist[forward_k_neigh_index], axis=1)[
            :, : k1 + 1
        ]
        fi = np.where(backward_k_neigh_index == i)[0]
        k_reciprocal_index = forward_k_neigh_index[fi]
        k_reciprocal_expansion_index = k_reciprocal_index
        for j in range(len(k_reciprocal_index)):
            candidate = k_reciprocal_index[j]
            candidate_forward_k_neigh_index = np.argsort(original_dist[candidate])[: int(np.around(k1 / 2)) + 1]
            candidate_backward_k_neigh_index = np.argsort(
                original_dist[candidate_forward_k_neigh_index], axis=1
            )[:, : int(np.around(k1 / 2)) + 1]
            fi_candidate = np.where(candidate_backward_k_neigh_index == candidate)[0]
            candidate_k_reciprocal_index = candidate_forward_k_neigh_index[fi_candidate]
            if len(
                np.intersect1d(candidate_k_reciprocal_index, k_reciprocal_index)
            ) > 2.0 / 3 * len(candidate_k_reciprocal_index):
                k_reciprocal_expansion_index = np.append(
                    k_reciprocal_expansion_index, candidate_k_reciprocal_index
                )
        k_reciprocal_expansion_index = np.unique(k_reciprocal_expansion_index)
        weight = np.exp(-original_dist[i, k_reciprocal_expansion_index])
        V[i, k_reciprocal_expansion_index] = weight / np.sum(weight)
    query_num = q_g_dist.shape[0]
    if k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[np.argsort(original_dist[i])[:k2], :], axis=0)
        V = V_qe
    original_dist = original_dist[:query_num, :]
    inv_index = []
    for i in range(all_num):
        inv_index.append(np.where(V[:, i] != 0)[0])
    jaccard_dist = np.zeros_like(original_dist, dtype=np.float32)
    for i in range(query_num):
        temp_min = np.zeros((1, all_num), dtype=np.float32)
        ind_non_zero = np.where(V[i, :] != 0)[0]
        ind_images = []
        for ind in ind_non_zero:
            ind_images += inv_index[ind].tolist()
        ind_images = np.unique(ind_images)
        for j in ind_images:
            temp_min[0, j] = np.sum(np.minimum(V[i, ind_non_zero], V[j, ind_non_zero]))
        jaccard_dist[i] = 1 - temp_min / (2 - temp_min)
    final_dist = jaccard_dist * (1 - lambda_value) + original_dist[:, : q_g_dist.shape[1]] * lambda_value
    return final_dist
