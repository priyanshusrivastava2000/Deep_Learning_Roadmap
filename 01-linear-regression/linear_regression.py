from typing import Tuple
import torch



print("SGD factorisation")

def sgd_factorise(A: torch.Tensor, rank: int, num_epochs=1000,
                  lr=0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    m, n = A.shape
    U = torch.rand(m, rank)   # Û: initialised from U(0,1)
    V = torch.rand(n, rank)   # V̂: initialised from U(0,1)

    for epoch in range(num_epochs):
        for r in range(m):
            for c in range(n):
                e = A[r, c] - U[r, :] @ V[c, :]          # scalar reconstruction error
                U[r, :] = U[r, :] + lr * e * V[c, :]     # update Û row r
                V[c, :] = V[c, :] + lr * e * U[r, :]     # update V̂ row c (uses updated U)

    return U, V


torch.manual_seed(0)
A = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
U, V = sgd_factorise(A, rank=2, num_epochs=1000, lr=0.01)
print(torch.norm(A - U @ V.T))

# 1.2 Rank-2 factorisation and reconstruction loss
print("\n1.2 Factorise and compute reconstruction error")
A2 = torch.tensor([[0.3374, 0.6005, 0.1735],
                   [3.3359, 0.0492, 1.8374],
                   [2.9407, 0.5301, 2.2620]])
U2, V2 = sgd_factorise(A2, rank=2)
loss = torch.nn.functional.mse_loss(U2 @ V2.T, A2, reduction='sum')
print(f"Reconstruction loss ||A - UV^T||^2_F = {loss.item():.6f}")

# 2.1 Compare to truncated SVD
print("\n2.1 Compare to truncated-SVD")
U_svd, S, Vh = torch.linalg.svd(A2, full_matrices=True)
S_trunc = S.clone()
S_trunc[-1] = 0.0  # zero out the smallest singular value → rank-2 approximation
A2_approx = U_svd @ torch.diag(S_trunc) @ Vh
svd_loss = torch.nn.functional.mse_loss(A2_approx, A2, reduction='sum')
print(f"Truncated SVD reconstruction loss ||A - UΣV^T||^2_F = {svd_loss.item():.6f}")
print(f"Discarded singular value σ₃ = {S[-1].item():.6f}  →  σ₃² = {S[-1].item()**2:.6f}")
print(f"\nSGD loss:          {loss.item():.6f}")
print(f"Truncated SVD loss: {svd_loss.item():.6f}")
print("""
The truncated SVD gives the globally optimal rank-2 approximation
in Frobenius norm (Eckart-Young theorem): no rank-2 matrix can have
a smaller reconstruction error. Its loss equals exactly σ₃², the
square of the discarded singular value.

The SGD result is typically slightly higher because:
  1. The loss surface is non-convex; gradient descent may converge to
     a local minimum rather than the global one.
  2. 1000 epochs with lr=0.01 may not be enough to fully converge.
In practice both methods approach the same minimum when SGD is run
long enough, since the only local minima of the Frobenius objective
are the global SVD-based ones (Bhojanapalli et al., 2016).
""")

# 3.1 Masked factorisation
def sgd_factorise_masked(A: torch.Tensor, M: torch.Tensor, rank: int,
                         num_epochs=1000, lr=0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    m, n = A.shape
    U = torch.rand(m, rank)
    V = torch.rand(n, rank)

    for epoch in range(num_epochs):
        for r in range(m):
            for c in range(n):
                if M[r, c]:
                    with torch.no_grad():
                        e = A[r, c] - U[r, :] @ V[c, :]
                        U[r, :] += lr * e * V[c, :]
                        V[c, :] += lr * e * U[r, :]

    return U, V


print("\n3.1 Masked factorisation")
# Matrix with missing entries at [1,0] and [2,1]
A_incomplete = torch.tensor([[0.3374, 0.6005, 0.1735],
                              [0.0000, 0.0492, 1.8374],
                              [2.9407, 0.0000, 2.2620]])
M = torch.tensor([[1, 1, 1],
                  [0, 1, 1],
                  [1, 0, 1]], dtype=torch.float32)

U_m, V_m = sgd_factorise_masked(A_incomplete, M, rank=2)
A_completed = U_m @ V_m.T

print(f"Completed matrix estimate:\n{A_completed}")
print(f"\nOriginal full matrix A:\n{A2}")
print(f"\nDifference (completed - original):\n{A_completed - A2}")
print(f"\nMasked reconstruction loss (observed entries only): "
      f"{torch.nn.functional.mse_loss(A_completed * M, A_incomplete * M, reduction='sum').item():.6f}")
print("""
The completed matrix closely recovers the original A (including the two
missing entries) because the observed entries are consistent with a
rank-2 structure.  The factorisation finds U and V that explain all
observed values, and the learned factors then generalise to fill in
the blanks — this is the core idea behind collaborative filtering /
matrix-completion methods.
""")

# 4.1 Predict a movie rating
print("\n4.1 Predict a movie rating")
import os

ratings = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ratings.pt'),
                     weights_only=True)
M_netflix = (ratings != 0).float()   # 1 where a rating exists, 0 where missing

# Row-vectorised masked SGD: same update rule as sgd_factorise_masked but
# vectorised over the column dimension so it is practical on a 1000×10000 matrix.
def sgd_factorise_masked_vec(A: torch.Tensor, M: torch.Tensor, rank: int,
                              num_epochs: int = 1000, lr: float = 0.01):
    m, n = A.shape
    U = torch.rand(m, rank)
    V = torch.rand(n, rank)
    for _ in range(num_epochs):
        with torch.no_grad():
            for r in range(m):
                mask_r = M[r].bool()                          # valid columns for row r
                e = A[r, mask_r] - U[r] @ V[mask_r].T        # (num_valid,) errors
                U[r] += lr * (e @ V[mask_r])                  # update movie-factor row
                V[mask_r] = V[mask_r] + lr * e.unsqueeze(1) * U[r]  # update user-factor rows
    return U, V

U_n, V_n = sgd_factorise_masked_vec(ratings, M_netflix, rank=5)

# A Beautiful Mind is at row index 124; 5th user is column index 4
abm_idx = 124
predicted = (U_n[abm_idx] @ V_n[4]).item()
print(f"Predicted rating for user 4 ('A Beautiful Mind'): {predicted:.4f}")

# SSE computed only over observed (unmasked) entries
completed = U_n @ V_n.T
sse = ((ratings - completed) ** 2 * M_netflix).sum().item()
print(f"Sum of squared errors over valid entries: {sse:.4f}")
print(f"\nActual rating of user 4 for 'A Beautiful Mind' in dataset: "
      f"{ratings[abm_idx, 4].item()}")
print("""
The completed matrix recovers missing ratings by learning latent factors
for every movie and user from the observed entries alone.  The predicted
rating for user 4 on 'A Beautiful Mind' is the dot-product of those two
learned factor vectors.  The SSE over valid entries measures how well the
rank-5 model fits the observed data — lower is better, but too low
indicates overfitting to the training ratings.
""")
