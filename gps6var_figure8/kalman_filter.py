import numpy as np  # used strictly for array storage, @, and .T


class KalmanFilter:
    """
    Generic N-state, M-measurement linear Kalman filter.

    n = number of state variables, m = number of measured quantities.
    Zero prebuilt filter or linalg inverse functions used.
    """

    def __init__(self, F, H, Q, R, x0, P0, B=None):
        self.F = np.atleast_2d(np.array(F, dtype=float))
        self.H = np.atleast_2d(np.array(H, dtype=float))
        self.Q = np.atleast_2d(np.array(Q, dtype=float))
        self.R = np.atleast_2d(np.array(R, dtype=float))
        self.P = np.atleast_2d(np.array(P0, dtype=float))
        self.x = np.array(x0, dtype=float).reshape(-1, 1)
        self.B = np.atleast_2d(np.array(B, dtype=float)) if B is not None else None

        self.n = self.F.shape[0]
        self.m = self.H.shape[0]
        self.I = np.eye(self.n)

        self.last_y = None
        self.last_S = None

        if self.F.shape != (self.n, self.n):
            raise ValueError(f"F must be ({self.n}, {self.n}), got {self.F.shape}")
        if self.H.shape != (self.m, self.n):
            raise ValueError(f"H must be ({self.m}, {self.n}), got {self.H.shape}")
        if self.Q.shape != (self.n, self.n):
            raise ValueError(f"Q must be ({self.n}, {self.n}), got {self.Q.shape}")
        if self.R.shape != (self.m, self.m):
            raise ValueError(f"R must be ({self.m}, {self.m}), got {self.R.shape}")
        if self.x.shape != (self.n, 1):
            raise ValueError(f"x0 must be ({self.n}, 1), got {self.x.shape}")
        if self.P.shape != (self.n, self.n):
            raise ValueError(f"P0 must be ({self.n}, {self.n}), got {self.P.shape}")
        if self.B is not None and self.B.shape[0] != self.n:
            raise ValueError(f"B must have {self.n} rows, got {self.B.shape[0]}")

        for name, arr in [
            ("F", self.F), ("H", self.H), ("Q", self.Q),
            ("R", self.R), ("x0", self.x), ("P0", self.P),
        ]:
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains NaN or Inf.")
        if self.B is not None and not np.all(np.isfinite(self.B)):
            raise ValueError("B contains NaN or Inf.")

        for name, mat in [("Q", self.Q), ("R", self.R), ("P0", self.P)]:
            if not np.allclose(mat, mat.T, atol=1e-9):
                raise ValueError(f"{name} must be symmetric.")
            if np.any(np.diag(mat) < 0):
                raise ValueError(f"{name} cannot have negative diagonal variances.")

    @staticmethod
    def _gauss_jordan_inverse(A, tol=1e-12):
        k = A.shape[0]
        if A.shape[0] != A.shape[1]:
            raise ValueError(f"Cannot invert non-square matrix of shape {A.shape}")

        scale = float(np.max(np.abs(A)))
        if scale == 0.0:
            raise ValueError("Matrix is all zeros and cannot be inverted.")
        eff_tol = tol * scale

        aug = np.hstack([A.astype(float).copy(), np.eye(k)])

        for col in range(k):
            pivot_row = col + int(np.argmax(np.abs(aug[col:, col])))
            if abs(aug[pivot_row, col]) < eff_tol:
                raise ValueError("Matrix is singular or nearly singular.")

            if pivot_row != col:
                aug[[col, pivot_row]] = aug[[pivot_row, col]]

            aug[col] = aug[col] / aug[col, col]

            for row in range(k):
                if row != col:
                    aug[row] = aug[row] - aug[row, col] * aug[col]

        return aug[:, k:]

    def predict(self, u=None):
        self.last_y = None
        self.last_S = None

        if u is not None:
            if self.B is None:
                raise ValueError("Control input 'u' was provided, but matrix 'B' is None.")
            u = np.array(u, dtype=float).reshape(-1, 1)
            if u.shape != (self.B.shape[1], 1):
                raise ValueError(
                    f"Control input 'u' must have shape ({self.B.shape[1]}, 1), got {u.shape}"
                )
            if not np.all(np.isfinite(u)):
                raise ValueError("Control input 'u' contains NaN or Inf.")
            self.x = (self.F @ self.x) + (self.B @ u)
        else:
            self.x = self.F @ self.x

        self.P = (self.F @ self.P @ self.F.T) + self.Q
        return self.x.copy()

    def update(self, z):
        z = np.array(z, dtype=float).reshape(-1, 1)
        if z.shape != (self.m, 1):
            raise ValueError(f"Measurement 'z' must be ({self.m}, 1), got {z.shape}")
        if not np.all(np.isfinite(z)):
            raise ValueError("Measurement 'z' contains NaN or Inf.")

        y = z - (self.H @ self.x)
        S = (self.H @ self.P @ self.H.T) + self.R
        S_inv = self._gauss_jordan_inverse(S)
        K = self.P @ self.H.T @ S_inv

        self.x = self.x + (K @ y)

        I_KH = self.I - (K @ self.H)
        self.P = (I_KH @ self.P @ I_KH.T) + (K @ self.R @ K.T)
        self.P = 0.5 * (self.P + self.P.T)

        self.last_y = y.copy()
        self.last_S = S.copy()

        return self.x.copy()

    def step(self, z, u=None):
        self.predict(u)
        if z is not None:
            self.update(z)
        return self.x.copy()
