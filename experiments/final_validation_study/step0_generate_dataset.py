import numpy as np
from config import OUTPUT_DIR, DELAYS, TOTAL_LENGTH

def generate_dual_dx(length, delay, seed):
    np.random.seed(seed)
    A = np.random.randint(0, 2, size=length)
    B = np.random.randint(0, 2, size=length)
    Y = np.zeros(length, dtype=int)
    for t in range(delay, length):
        Y[t] = A[t-delay] ^ B[t-delay]
    Y[:delay] = 0
    return A, B, Y

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for delay in DELAYS:
        A, B, Y = generate_dual_dx(TOTAL_LENGTH, delay, seed=42)
        np.save(OUTPUT_DIR / f'input_A_tau{delay}.npy', A)
        np.save(OUTPUT_DIR / f'input_B_tau{delay}.npy', B)
        np.save(OUTPUT_DIR / f'target_tau{delay}.npy', Y)
        print(f"Generated Dual DX-tau{delay} dataset.")
