import torch
import torch.distributions as dist


class MultivariateGMM:
    def __init__(self, locs, log_scales, logits_weights, full_cov=False):
        """
        locs: [B, K, D]
        scales: [B, K, D] 或 [B, K, D, D]（full cov）
        weights: [B, K]
        """
        B, K, D = locs.shape
        scales = log_scales.exp()

        if full_cov:
            # 假设 scales 是下三角矩阵（Cholesky）
            L = scales.tril()  # [B, K, D, D]
            cov = L @ L.transpose(-1, -2)  # [B, K, D, D]
        else:
            cov_diag = scales ** 2
            cov = torch.diag_embed(cov_diag)  # [B, K, D, D]

        self.component_dist = dist.MultivariateNormal(loc=locs, covariance_matrix=cov)
        self.mixture_dist = dist.Categorical(logits=logits_weights)
        self.gmm = dist.MixtureSameFamily(self.mixture_dist, self.component_dist)

    def sample(self, sample_shape=torch.Size([])):
        return self.gmm.sample(sample_shape)

    def log_prob(self, x):
        return self.gmm.log_prob(x)

    # def entropy(self):
    #     return self.gmm.entropy()


if __name__ == '__main__':
    B, D, K = 2, 128, 3

    # 均值：每个组件一个 D 维向量
    locs = torch.randn(B, K, D)  # [B, K, D]
    log_scales = torch.rand(B, K, D)
    weights = torch.randn(B, K)

    gmm_model = MultivariateGMM(locs, log_scales, weights)

    sample = gmm_model.sample((10,))
    log_prob = gmm_model.log_prob(sample)
    print(log_prob)
