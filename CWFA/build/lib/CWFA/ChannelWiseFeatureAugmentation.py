import torch
import numpy as np

class ChannelWiseFeatureAugmentation:
    """
    ChannelWiseFeatureAugmentation applies an L2-based perturbation to each sample
    in a batch, based on the global average of its channels, with probability p.

    The augmentation is applied as follows:
        1. We perform a global average pooling (GAP) on the input X of shape (N, C, H, W),
           yielding a tensor of shape (N, C).
        2. For each sample i, the perturbation is computed as:
              perturbation_i = eps * (x_i / || x_i ||_2)
           where x_i is the GAP vector (1 x C) for sample i.
        3. The perturbation is then broadcast to shape (N, C, H, W) and added to X.
        4. With probability p, the augmentation is applied; otherwise, the input is returned
           unchanged.

    Args:
    -----
    cwfa_params : dict
        A dictionary containing:
        - "p_cwfa": float (probability of applying the CWFA, 0 <= p <= 1)
        - "eps_fixed": float (constant value of epsilon for perturbation scaling)

    Example:
    --------
    cwfa_params = {
        "p_cwfa": 0.5,
        "eps_fixed": 0.1
    }
    augmenter = ChannelWiseFeatureAugmentation(cwfa_params)
    X_aug, applied = augmenter(X)
    """

    def __init__(self, cwfa_params: dict) -> None:
        # Probability of applying CWFA
        self.p = cwfa_params["p_cwfa"]

        # Constant epsilon
        self.eps = cwfa_params["eps_fixed"]

        # Global average pooling to reduce (H, W) -> 1,1
        self.avg_pool = torch.nn.AdaptiveAvgPool2d(1)

    def __call__(self, X: torch.Tensor):
        """
        Main entry point to apply the L2 perturbation with probability p.

        Args:
        -----
        X : torch.Tensor
            The input tensor of shape (N, C, H, W).

        Returns:
        --------
        X_out : torch.Tensor
            The possibly perturbed tensor, same shape as X.
        applied : bool
            Indicates whether CWFA was applied or not.
        """
        # Decide randomly (with probability p) whether to apply the perturbation
        if np.random.rand() >= self.p:
            return X, False

        # Apply the L2 perturbation
        return self.l2_perturbation(X)

    def l2_perturbation(self, X: torch.Tensor):
        """
        Apply L2-based perturbation using a constant epsilon.

        The L2 perturbation is computed for each sample's (N, C) global average-pooled
        representation. The scaled vectors are broadcast to shape (N, C, H, W).

        Args:
        -----
        X : torch.Tensor
            Tensor of shape (N, C, H, W).

        Returns:
        --------
        X_pert : torch.Tensor
            The perturbed tensor of shape (N, C, H, W).
        applied : bool
            Always True here, since this method is only called when we do apply CWFA.
        """

        # 1) Global average pool -> shape (N, C)
        X_red = self.avg_pool(X).squeeze(-1).squeeze(-1)  # (N, C)

        # 2) Compute L2 norm for each sample -> shape (N, 1)
        #    Add a small epsilon in the denominator to avoid division-by-zero
        l2_norm = torch.norm(X_red, p=2, dim=1, keepdim=True) + 1e-12

        # 3) Scale each channel vector: scaled[i] = eps * (X_red[i] / l2_norm[i])
        scaled = self.eps * (X_red / l2_norm)  # (N, C)

        # 4) Broadcast from (N, C) -> (N, C, H, W)
        scaled_broadcast = scaled.unsqueeze(-1).unsqueeze(-1)  # (N, C, 1, 1)

        # 5) Add the perturbation
        X_pert = X + scaled_broadcast

        return X_pert, True

