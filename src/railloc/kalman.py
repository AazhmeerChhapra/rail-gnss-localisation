"""Kalman filters written from scratch in NumPy.

Notation (standard textbook form):
    predict:  x = F x            P = F P F^T + Q
    update:   y = z - H x        (innovation)
              S = H P H^T + R    (innovation covariance)
              K = P H^T S^-1     (Kalman gain)
              x = x + K y        P = (I - K H) P
Q is the process noise (how much we distrust the motion model), R is the measurement
noise (how much we distrust the sensor). Their ratio decides how much the filter
follows the measurements versus its own prediction.

Outlier rejection: the normalised innovation squared NIS = y^T S^-1 y follows a
chi-square distribution with dim(z) degrees of freedom when the filter is consistent.
A fix whose NIS is above the 99.9 % chi-square value is treated as multipath and ignored.
"""
from __future__ import annotations

import numpy as np


class KalmanFilter:
    def __init__(self, x0, P0):
        self.x = np.asarray(x0, float)
        self.P = np.asarray(P0, float)

    def predict(self, F, Q):
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z, H, R, gate=None, h=None):
        """Measurement update. `h` overrides H @ x for nonlinear (EKF) measurements.

        Returns (accepted, nis).
        """
        z = np.atleast_1d(z)
        y = z - (h if h is not None else H @ self.x)
        S = H @ self.P @ H.T + R
        Sinv = np.linalg.inv(S)
        nis = float(y @ Sinv @ y)
        if gate is not None and nis > gate:
            return False, nis
        K = self.P @ H.T @ Sinv
        self.x = self.x + K @ y
        I_KH = np.eye(len(self.x)) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T   # Joseph form: stays symmetric, positive
        return True, nis


# ---------------------------------------------------------------- 2D constant-velocity model
def cv_matrices(dt, accel_sigma):
    """State [x, y, vx, vy]. Q comes from white-noise acceleration of std `accel_sigma`."""
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    q = accel_sigma ** 2
    Q1 = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = Q1
    Q[np.ix_([1, 3], [1, 3])] = Q1
    return F, Q


def run_cv_filter(t_grid, gnss_t, gnss_xy, fp, odo_v=None, return_states=False):
    """Run the 2D filter on a 10 Hz grid.

    Without `odo_v`: GNSS only (estimator 2).
    With `odo_v`: GNSS plus odometer speed (estimator 3). State adds the odometer scale
    error k, so the odometer measures |v| * (1 + k). That makes the speed update nonlinear,
    so it is an extended Kalman filter (EKF) step with H = d(measurement)/d(state).

    Returns positions (n, 2), position covariances (n, 2, 2), and rejection flags per fix.
    """
    use_odo = odo_v is not None
    n_state = 5 if use_odo else 4
    dt = t_grid[1] - t_grid[0]
    F4, Q4 = cv_matrices(dt, fp["cv_accel_sigma"])
    F = np.eye(n_state); F[:4, :4] = F4
    Q = np.zeros((n_state, n_state)); Q[:4, :4] = Q4
    if use_odo:
        Q[4, 4] = (fp["scale_rw_sigma"] ** 2) * dt

    x0 = np.zeros(n_state); x0[:2] = gnss_xy[0]
    P0 = np.diag([25.0, 25.0, 4.0, 4.0] + ([0.02 ** 2] if use_odo else []))
    kf = KalmanFilter(x0, P0)
    R_g = np.eye(2) * fp["gnss_sigma_m"] ** 2
    H_g = np.zeros((2, n_state)); H_g[0, 0] = H_g[1, 1] = 1

    gi, rejects_in_row = 0, 0
    last_heading = None
    accepted = np.zeros(len(gnss_t), bool)
    pos = np.zeros((len(t_grid), 2)); cov = np.zeros((len(t_grid), 2, 2))
    states = np.zeros((len(t_grid), n_state))
    for i, t in enumerate(t_grid):
        if i > 0:
            kf.predict(F, Q)
        if use_odo:
            vx, vy, k = kf.x[2], kf.x[3], kf.x[4]
            sp = np.hypot(vx, vy)
            if odo_v[i] < 0.05:
                # standstill: odometer says zero, pin the velocity (zero-velocity update)
                H = np.zeros((2, n_state)); H[0, 2] = H[1, 3] = 1
                kf.update(np.zeros(2), H, np.eye(2) * 0.01)
            elif sp > 2.0:   # heading is only meaningful once the train is clearly moving
                last_heading = np.array([vx, vy]) / sp
                H = np.zeros((1, n_state))
                H[0, 2], H[0, 3], H[0, 4] = (1 + k) * vx / sp, (1 + k) * vy / sp, sp
                kf.update(odo_v[i], H, np.array([[fp["odo_sigma_mps"] ** 2]]), h=np.array([(1 + k) * sp]))
            elif last_heading is not None:
                # pulling away from a stop: the train leaves in the direction it arrived,
                # so give the filter a velocity along the remembered heading
                H = np.zeros((2, n_state)); H[0, 2] = H[1, 3] = 1
                z = last_heading * odo_v[i] / (1 + k)
                kf.update(z, H, np.eye(2) * (fp["odo_sigma_mps"] ** 2 + 0.25))
        while gi < len(gnss_t) and gnss_t[gi] <= t + 1e-9:
            if rejects_in_row >= fp["max_consecutive_rejects"]:
                # several fixes in a row disagree with us: the filter, not the GNSS, is lost.
                # Re-centre on the GNSS fix and widen the uncertainty (a standard divergence reset).
                kf.x[:2] = gnss_xy[gi]
                kf.P[:4, :4] = np.diag([25.0, 25.0, 25.0, 25.0])
                kf.P[:2, 2:] = kf.P[2:, :2] = 0.0
                if use_odo:
                    kf.P[:4, 4] = kf.P[4, :4] = 0.0
                rejects_in_row = 0
            ok, _ = kf.update(gnss_xy[gi], H_g, R_g, gate=fp["gate_chi2_2d"])
            accepted[gi] = ok
            rejects_in_row = 0 if ok else rejects_in_row + 1
            gi += 1
        pos[i] = kf.x[:2]; cov[i] = kf.P[:2, :2]; states[i] = kf.x
    if return_states:
        return pos, cov, accepted, states
    return pos, cov, accepted


# ---------------------------------------------------------------- 1D along-track filter
def run_chainage_filter(t_grid, odo_v, meas_t, meas_s, fp, s0=0.0, smooth=False):
    """Along-track filter in route chainage, once map-matching has fixed the route.

    State [s, c, b]:
        s  chainage (m)
        c  odometer correction factor (true speed = c * odometer speed), learns wheel wear
        b  along-track GNSS bias (m). GNSS error is not white: it drifts slowly. Modelling it
           as a first-order Gauss-Markov state stops the filter from being overconfident.
    Odometer speed is the control input, so the model is linear:
        s_k+1 = s_k + dt * c_k * v_odo,k     c_k+1 = c_k     b_k+1 = phi * b_k
    A GNSS fix projected onto the route measures s + b (H = [1, 0, 1]).
    With smooth=True a Rauch-Tung-Striebel backward pass also uses later fixes. That is fair
    here because defects are localised after the run, not live.
    Returns chainage estimates and their standard deviations on t_grid.
    """
    dt = t_grid[1] - t_grid[0]
    sb, tau = fp["bias_sigma_m"], fp["bias_tau_s"]
    phi = np.exp(-dt / tau)
    kf = KalmanFilter([s0, 1.0, 0.0], np.diag([25.0, 0.03 ** 2, sb ** 2]))
    H = np.array([[1.0, 0.0, 1.0]])
    R = np.array([[fp["gnss_white_sigma_m"] ** 2]])
    n = len(t_grid)
    xs_f, Ps_f = np.zeros((n, 3)), np.zeros((n, 3, 3))
    xs_p, Ps_p, Fs = np.zeros((n, 3)), np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
    mi, rejects_in_row = 0, 0
    for i in range(n):
        if i > 0:
            F = np.array([[1.0, dt * odo_v[i - 1], 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, phi]])
            Q = np.diag([(dt * fp["odo_sigma_mps"]) ** 2 + 1e-4,
                         (fp["scale_rw_sigma"] ** 2) * dt,
                         sb ** 2 * (1 - phi ** 2)])
            kf.predict(F, Q)
            Fs[i] = F
        xs_p[i], Ps_p[i] = kf.x, kf.P
        while mi < len(meas_t) and meas_t[mi] <= t_grid[i] + 1e-9:
            force = rejects_in_row >= fp["max_consecutive_rejects"]
            ok, _ = kf.update(meas_s[mi], H, R, gate=None if force else fp["gate_chi2_1d"])
            rejects_in_row = 0 if ok else rejects_in_row + 1
            mi += 1
        xs_f[i], Ps_f[i] = kf.x, kf.P

    if not smooth:
        return xs_f[:, 0], np.sqrt(Ps_f[:, 0, 0])
    xs, Ps = xs_f.copy(), Ps_f.copy()
    for i in range(n - 2, -1, -1):
        C = Ps_f[i] @ Fs[i + 1].T @ np.linalg.inv(Ps_p[i + 1])
        xs[i] = xs_f[i] + C @ (xs[i + 1] - xs_p[i + 1])
        Ps[i] = Ps_f[i] + C @ (Ps[i + 1] - Ps_p[i + 1]) @ C.T
    return xs[:, 0], np.sqrt(Ps[:, 0, 0])


def dead_reckoning(t_grid, odo_v, s0=0.0):
    """Odometer only: integrate measured speed. Drifts with the scale-factor error."""
    dt = t_grid[1] - t_grid[0]
    return s0 + np.concatenate([[0.0], np.cumsum(odo_v[:-1] * dt)])
