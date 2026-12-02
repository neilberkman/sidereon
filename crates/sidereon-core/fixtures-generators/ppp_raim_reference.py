"""Brown's weighted residual projector and slope equations at 60 digits."""

import mpmath as mp


def noncentral_cdf(x, dof, noncentrality):
    mean = noncentrality / 2
    poisson = mp.exp(-mean)
    total = mp.mpf(0)
    for i in range(1000):
        total += poisson * mp.gammainc(mp.mpf(dof) / 2 + i, 0, x / 2, regularized=True)
        if i > mean and poisson < mp.mpf("1e-65"):
            return total
        poisson *= mean / (i + 1)
    raise ArithmeticError("noncentral chi-square sum did not converge")


def slope_case(line_of_sight, latitude, longitude, weights, phase_weights=None,
               clock_indices=None):
    with mp.workdps(60):
        probability = mp.mpf(1e-3)
        weights = list(map(mp.mpf, weights))
        n = len(weights)
        clocks = [0] * n if clock_indices is None else clock_indices
        geometry = [[-mp.mpf(x) for x in row]
                    + [int(clock == column) for column in range(max(clocks) + 1)]
                    for row, clock in zip(line_of_sight[:n], clocks, strict=True)]
        code_rows = range(n)
        if phase_weights is None:
            h = mp.diag(weights) * mp.matrix(geometry)
        else:
            # Each carrier phase has a separate ambiguity, so only code
            # rows participate in the range-fault slopes.
            code = mp.matrix([row + [0] * n for row in geometry])
            phase = mp.matrix([row + [int(i == j) for j in range(n)]
                               for i, row in enumerate(geometry)])
            h = mp.diag(weights + list(map(mp.mpf, phase_weights))) * mp.matrix(
                code.tolist() + phase.tolist())
        normal = h.T * h
        covariance = normal**-1
        eigenvalues = mp.eigsy(normal, eigvals_only=True)
        gain = covariance * h.T
        residual = mp.eye(h.rows) - h * gain
        sp, cp = mp.sin(latitude), mp.cos(latitude)
        sl, cl = mp.sin(longitude), mp.cos(longitude)
        rotation = mp.matrix([[-sl, cl, 0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]])
        enu = rotation * gain[:3, :]
        hs = [mp.sqrt((enu[0, i]**2 + enu[1, i]**2) / residual[i, i]) for i in code_rows]
        vs = [abs(enu[2, i]) / mp.sqrt(residual[i, i]) for i in code_rows]
        dof = h.rows - h.cols
        if dof == 1:
            threshold = 2 * mp.erfinv(1 - probability)**2
        elif dof == 2:
            threshold = -2 * mp.log(probability)
        else:
            raise ValueError("closed-form threshold requires one or two degrees of freedom")
        objective = lambda lam: noncentral_cdf(threshold, dof, lam) - probability
        lo, hi = mp.mpf(0), mp.mpf(100)
        for _ in range(200):
            midpoint = (lo + hi) / 2
            if objective(midpoint) > 0:
                lo = midpoint
            else:
                hi = midpoint
        lam = (lo + hi) / 2
        bias = mp.sqrt(lam)
        condition = 1 / mp.diff(objective, lam)
        rotated = rotation * covariance[:3, :3] * rotation.T
        quantile = mp.sqrt(threshold) if dof == 1 else mp.sqrt(2) * mp.erfinv(1 - probability)
        outputs = {"threshold": threshold, "pbias": bias,
                   "hpl_slope": max(hs) * bias, "vpl_slope": max(vs) * bias,
                   "fault_free_h_m": quantile * mp.sqrt(rotated[0, 0] + rotated[1, 1]),
                   "fault_free_v_m": quantile * mp.sqrt(rotated[2, 2]),
                   "d_lambda_d_cdf": condition}
        return {"n": n, "dof": dof,
                "normal_condition_number_2": float(eigenvalues[eigenvalues.rows - 1] / eigenvalues[0]),
                **{key: mp.nstr(value, 60) for key, value in outputs.items()}}
