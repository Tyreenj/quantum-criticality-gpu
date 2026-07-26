import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import time

sigma_x = np.array([[0, 1], [1, 0]])
sigma_z = np.array([[1, 0], [0, -1]])

sigma_x_sparse = sp.csr_matrix(sigma_x)
sigma_z_sparse = sp.csr_matrix(sigma_z)
identity_sparse = sp.identity(2, format='csr')

# Finds the N dimensional tensor product with an operator at target_site
def embed(operator, target_site, N):
    if target_site == 0:
        result = operator
    else:
        result = np.eye(2)

    for site in range(1, N):
        if target_site == site:
            piece = operator
        else:
            piece = np.eye(2)
        result = np.kron(result, piece)

    return result

# Sparse version of embed
def embed_sparse(operator, target_site, N):
    if target_site == 0:
        result = operator
    else:
        result = identity_sparse

    for site in range(1, N):
        if target_site == site:
            piece = operator
        else:
            piece = identity_sparse
        result = sp.kron(result, piece, format='csr')

    return result

# Builds the hamiltonian for some J h and N
def build_hamiltonian(J, h, N):
    dim = 2**N
    H = np.zeros((dim, dim))
    for i in range(N - 1):
        Szi = embed(sigma_z, i, N)
        Szi1 = embed(sigma_z, i+1, N)
        H = H + (-J) * (Szi @ Szi1)

    for i in range(0, N):
        Sxi = embed(sigma_x, i, N)
        H = H + (-h) * Sxi

    return H

# Sparse version of build_hamiltonian
def build_hamiltonian_sparse(J, h, N):
    dim = 2**N
    H = sp.csr_matrix((dim, dim))       # sparse "all zeros" starting point, instead of np.zeros

    for i in range(N - 1):
        Szi  = embed_sparse(sigma_z_sparse, i,   N)
        Szi1 = embed_sparse(sigma_z_sparse, i+1, N)
        H = H + (-J) * (Szi @ Szi1)

    for i in range(0, N):
        Sxi = embed_sparse(sigma_x_sparse, i, N)
        H = H + (-h) * Sxi

    return H

def entanglement_entropy(gsv, N):
    half = N // 2
    dim_left = 2**half
    dim_right = 2**(N - half)

    matrix_form = gsv.reshape(dim_left, dim_right)

    singular_values = np.linalg.svd(matrix_form, compute_uv=False)

    probabilities = singular_values**2

    entropy = 0
    for p in probabilities:
        if p > 1e-12:
            entropy = entropy - p * np.log(p)

    return entropy

N_values = [2,4,6,8,10,12,14,16]
J = 1
h_values = np.array(np.linspace(0.7, 1, 21))

gap_results = {}
results = {}
entropy_results = {}

start_time = time.time()

for N in N_values:
    correlation_values = []
    gap_values = []
    entropy_values = []

    H_coupling = sp.csr_matrix((2**N, 2**N))
    for i in range(N - 1):
        Szi = embed_sparse(sigma_z_sparse, i, N)
        Szi1 = embed_sparse(sigma_z_sparse, i+1, N)
        H_coupling = H_coupling + (-J) * (Szi @ Szi1)

    Sx_ops = []
    for i in range(N):
        Sx_ops.append(embed_sparse(sigma_x_sparse, i, N))

    Sz_ops = []
    for i in range(N):
        Sz_ops.append(embed_sparse(sigma_z_sparse, i, N))

    for h in h_values:
        H_field = sp.csr_matrix((2**N, 2**N))
        for i in range(N):
            H_field = H_field + (-h) * Sx_ops[i]

        H = H_coupling + H_field

        eigenvalues, eigenvectors = eigsh(H, k=2, which='SA')
        sort_order = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[sort_order]
        eigenvectors = eigenvectors[:, sort_order]
        gsv = eigenvectors[:, 0]

        total_correlation = 0
        for i in range(N - 1):
            total_correlation = total_correlation + (gsv.T @ (Sz_ops[i] @ Sz_ops[i + 1]) @ gsv)
        average_correlation = total_correlation / (N - 1)
        correlation_values.append(average_correlation)

        gap = eigenvalues[1] - eigenvalues[0]
        gap_values.append(gap)

        entropy = entanglement_entropy(gsv, N)
        entropy_values.append(entropy)

    results[N] = correlation_values
    gap_results[N] = gap_values
    entropy_results[N] = entropy_values

end_time = time.time()

for N in N_values:
    plt.plot(h_values, results[N], label=f"N={N}")
    plt.xlabel("h")
    plt.ylabel("Average Nearest Neighbour Correlation")
    plt.legend()
plt.show()

fixed_h_index = 10
values_at_fixed_h = []

for N in N_values:
    values_at_fixed_h.append(results[N][fixed_h_index])
plt.plot(N_values, values_at_fixed_h, marker='o')
plt.xlabel("N")
plt.ylabel(f"Correlation at h={h_values[fixed_h_index]:.2f}")
plt.show()

for N in N_values:
    plt.plot(h_values, gap_results[N], label=f"N={N}")
plt.xlabel("h")
plt.ylabel("Energy Gap (E1 - E0)")
plt.legend()
plt.show()

gap_at_fixed_h = []
for N in N_values:
    gap_at_fixed_h.append(gap_results[N][fixed_h_index])
print(gap_at_fixed_h)

gap_at_h_c = []
for N in N_values:
    gap_at_h_c.append(gap_results[N][fixed_h_index])

log_N = np.log(N_values)
log_gap = np.log(gap_at_h_c)

slope, intercept = np.polyfit(log_N, log_gap, 1)
extracted_exponent = -slope

print(f"Extracted exponent z = {extracted_exponent:.4f}")
print(f"Theoretical prediction: z = 1")

plt.plot(log_N, log_gap, 'o', label='data')
plt.plot(log_N, slope*log_N + intercept, label=f'fit: z={extracted_exponent:.3f}')
plt.xlabel("log(N)")
plt.ylabel("log(gap)")
plt.legend()
plt.show()


entropy_at_fixed_h = []
for N in N_values:
    entropy_at_fixed_h.append(entropy_results[N][fixed_h_index])

plt.plot(np.log(N_values), entropy_at_fixed_h, marker='o')
plt.xlabel("N")
plt.ylabel(f"Entanglement entropy at h={h_values[fixed_h_index]:.2f}")
plt.show()

#print(correlation_values)

#print(eigenvalues)

#print(gap_results[8])

print(build_hamiltonian_sparse(1, 0.5, 2).toarray())

slope, intercept = np.polyfit(np.log(N_values), entropy_at_fixed_h, 1)
extracted_c = slope * 3
print(f"Extracted central charge c = {extracted_c:.4f}")
print(f"Theoretical prediction: c = 0.5")


print(f"Total runtime: {end_time - start_time:.2f} seconds")


best_z_error = None
best_c_error = None

for h_index in range(len(h_values)):
    gap_at_h = [gap_results[N][h_index] for N in N_values]
    entropy_at_h = [entropy_results[N][h_index] for N in N_values]

    slope_z, _ = np.polyfit(np.log(N_values), np.log(gap_at_h), 1)
    z_here = -slope_z

    slope_c, _ = np.polyfit(np.log(N_values), entropy_at_h, 1)
    c_here = slope_c * 3

    z_error = abs(z_here - 1)
    c_error = abs(c_here - 0.5)

    print(f"h={h_values[h_index]:.3f}  z={z_here:.3f}  c={c_here:.3f}")