import numpy as np  # used strictly for array storage, @, and .T


class KalmanFilter:
    """
    Generic N-state, M-measurement linear Kalman filter.

    n = number of state variables, m = number of measured quantities.
    Zero prebuilt filter or linalg inverse functions used.
    """

    def __init__(self, F, H, Q, R, x0, P0, B=None):   #setup with safety chks
        self.F = np.atleast_2d(np.array(F, dtype=float))   #xnew = F.xold
        self.H = np.atleast_2d(np.array(H, dtype=float))   #used for the sensor variables like what all values it can show
        self.Q = np.atleast_2d(np.array(Q, dtype=float))   #world unpredictibility matrix 
        self.R = np.atleast_2d(np.array(R, dtype=float))   #sensor error matrix
        self.P = np.atleast_2d(np.array(P0, dtype=float))  #our doubt/uncertainty matrix (how much we distrust our current guess x)
        self.x = np.array(x0, dtype=float).reshape(-1, 1)  #a column matrix (xold _ we get it from the prev call and we do certain operations on it 
        self.B = np.atleast_2d(np.array(B, dtype=float)) if B is not None else None #an optional matrix that maps known external commands (u) into the state

        self.n = self.F.shape[0]    #the number of variables we have
        self.m = self.H.shape[0]    #the number of variables the sensor cld measure
        self.I = np.eye(self.n)     #We store it once here so we can use it cleanly in the covariance update (I - K @ H) 
        #inside update() without rebuilding it every single time step.

        # Diagnostics for tuning Q and R (±2√S innovation check)
        #They simply save the latest y (surprise/innovation) and S (expected variance of that surprise) from the most recent 
        # update() call so you can inspect or plot them outside the class later for tuning. We initialize them to None at 
        # startup because no measurement has arrived yet.
        self.last_y = None   
        self.last_S = None

        # 1. Shape validation

        if self.F.shape != (self.n, self.n):  #F must be a nxn matrix
            raise ValueError(f"F must be ({self.n}, {self.n}), got {self.F.shape}")
        if self.H.shape != (self.m, self.n):    #H must be a mxn matrix
            raise ValueError(f"H must be ({self.m}, {self.n}), got {self.H.shape}")
        if self.Q.shape != (self.n, self.n):    #Q must be a nxn matrix
            raise ValueError(f"Q must be ({self.n}, {self.n}), got {self.Q.shape}")
        if self.R.shape != (self.m, self.m):    #R should be a mxm 
            raise ValueError(f"R must be ({self.m}, {self.m}), got {self.R.shape}")
        if self.x.shape != (self.n, 1):         #X shld be a nx1 column matrix
            raise ValueError(f"x0 must be ({self.n}, 1), got {self.x.shape}")
        if self.P.shape != (self.n, self.n):    #P shld be a nxn matrix
            raise ValueError(f"P0 must be ({self.n}, {self.n}), got {self.P.shape}")
        if self.B is not None and self.B.shape[0] != self.n: #B shld have n rows
            raise ValueError(f"B must have {self.n} rows, got {self.B.shape[0]}")

        # 2. Finite-value checks (reject NaN / Inf at initialization)   
        for name, arr in [
            ("F", self.F), ("H", self.H), ("Q", self.Q),
            ("R", self.R), ("x0", self.x), ("P0", self.P),
        ]:
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains NaN or Inf.")
        if self.B is not None and not np.all(np.isfinite(self.B)):
            raise ValueError("B contains NaN or Inf.")


        # 3. Covariance sanity checks (non-negative variances & symmetry)
        for name, mat in [("Q", self.Q), ("R", self.R), ("P0", self.P)]:
            if not np.allclose(mat, mat.T, atol=1e-9):
                raise ValueError(f"{name} must be symmetric.")
            if np.any(np.diag(mat) < 0):
                raise ValueError(f"{name} cannot have negative diagonal variances.")


    #this is to perform the inverse of the matrix
    @staticmethod   #for finding the inverse of the matrix
    def _gauss_jordan_inverse(A, tol=1e-12): 
    #this wont be a hard coded threshold n will be scaled later 
    #toleraance is needed here cause like in gauss jordan we perform multiple row algebra etc so incase there is no proper cancellation
    #the computer needs to roundoff if say it falls below a certain threshold so that we set (relative not hard thresholding)
    #AI =  I(A^-1)
        """
        Invert a square matrix A from scratch using Gauss-Jordan elimination
        with partial pivoting and purely relative singularity tolerance.
        """

        k = A.shape[0]
        if A.shape[0] != A.shape[1]:  #for the inverse to exist the matrix shld be a square matrix
            raise ValueError(f"Cannot invert non-square matrix of shape {A.shape}")

        # Purely relative tolerance (no 1.0 floor) so tiny units like microvolts
        # (e.g., R ~ 1e-14) are not falsely rejected as singular.
        scale = float(np.max(np.abs(A)))
        if scale == 0.0:
            raise ValueError("Matrix is all zeros and cannot be inverted.")
        eff_tol = tol * scale  #thsi is our relative tolerance 

        # Build augmented matrix [A | I] of shape (k, 2k)
        aug = np.hstack([A.astype(float).copy(), np.eye(k)])

        for col in range(k):
            # 1. Partial pivoting
            pivot_row = col + int(np.argmax(np.abs(aug[col:, col])))
            if abs(aug[pivot_row, col]) < eff_tol:
                raise ValueError("Matrix is singular or nearly singular.")
            #this also performs the chk for the det =/= 0

            if pivot_row != col:
                aug[[col, pivot_row]] = aug[[pivot_row, col]]

            # 2. Scale pivot row so diagonal element becomes 1
            aug[col] = aug[col] / aug[col, col]

            # 3. Eliminate all other entries in this column
            for row in range(k):
                if row != col:
                    aug[row] = aug[row] - aug[row, col] * aug[col]

        return aug[:, k:]


    def predict(self, u=None):   
        #this 1. propogates the state xnew = Fxold (and adds Bu if there)   2. grows uncertainity (doubt increases with uncertaininty of the world Pnew = FpoldFt + Q)
        #this doesnt need sensor output
        # Clear diagnostics so predict-only steps never expose stale values  
        #this is for blackout by sensor??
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


    #correcting with sensor reading
    def update(self, z):
    #takes fresh measurement and blends with our measurements 
        z = np.array(z, dtype=float).reshape(-1, 1)
        if z.shape != (self.m, 1):
            raise ValueError(f"Measurement 'z' must be ({self.m}, 1), got {z.shape}")
        if not np.all(np.isfinite(z)):
            raise ValueError("Measurement 'z' contains NaN or Inf.")

        # 1. Innovation (residual)
        y = z - (self.H @ self.x)   #y = z(from sensor) - Hxold (our prediction)

        # 2. Innovation covariance
        S = (self.H @ self.P @ self.H.T) + self.R   #S = HPH^T + R 

        # 3. Kalman gain via custom Gauss-Jordan inverse
        S_inv = self._gauss_jordan_inverse(S)
        K = self.P @ self.H.T @ S_inv  #K = PHt(S^-1)

        # 4. State update  (pulls our guess closer)
        self.x = self.x + (K @ y) 
        #

        # 5. Covariance update (Joseph form) + symmetry enforcement
        #shrinks uncertainity 
        I_KH = self.I - (K @ self.H)
        self.P = (I_KH @ self.P @ I_KH.T) + (K @ self.R @ K.T)
        self.P = 0.5 * (self.P + self.P.T)

        # Diagnostics
        #saves them so we can run Q N R diagonistics later 
        self.last_y = y.copy()
        self.last_S = S.copy()

        return self.x.copy()

    def step(self, z, u=None):
        self.predict(u)
        if z is not None:
            self.update(z)  #when z is none no update that the sensor is not workiung thin k like u r travelling in a tunnel n gps turns off 
            #how predict works when update is 
            #1.  last_y = None and last_S = None so you don't see stale numbers from before the blackout.
            #2. Moves x forward using F @ x (plus B @ u if you have a control input)—no sensor pulls it sideways.
            #3. Doubt grows: Updates P = F @ P @ F.T + Q, so uncertainty keeps increasing every step until the sensor comes back
            #When the blackout ends, x and P pick up right where they left off—no reset needed. Because P grew large, the Kalman Gain K automatically snaps x back toward the first new sensor reading.
        return self.x.copy()