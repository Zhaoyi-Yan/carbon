def contact_head(x):
    a, b, c, d, e, f = _PARAMS
    x = x @ a.T + b
    x = x / (1 + np.exp(-x))
    x = x @ c.T + d
    x = x / (1 + np.exp(-x))
    return (x @ e.T + f).squeeze(-1)
