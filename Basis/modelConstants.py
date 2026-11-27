'''
Fixed constants of the fragmentation and debris-piece sampling model.

They are not inferred. A scenario settings file may override them with an optional entry
`model_constants: {'name': value, ...}`; this is meant for stress tests in which a synthetic target
is simulated with a model setting that differs from the one used for inference
(ibis_workflow.py --target-set model_constants=...). Without the entry the defaults apply.

    length_exponent   exponent of the power law of the fragment number, N(>L) ~ L^-length_exponent
    dv_slope          log10 of the ejection speed ~ N(dv_slope * log10(A/M) + dv_intercept, dv_sigma)
    dv_intercept
    dv_sigma
    am_log_shift      additive shift of log10 of the area-to-mass ratio
    cw_low, cw_high   bounds of the uniform distribution of the drag coefficient
'''

DEFAULTS = {
    'length_exponent': 1.71,
    'dv_slope': 0.9,
    'dv_intercept': 2.9,
    'dv_sigma': 0.4,
    'am_log_shift': 0.0,
    'cw_low': 0.47,
    'cw_high': 2.05,
}

C = dict(DEFAULTS)


def configure(overrides=None):
    '''reset all constants to the defaults, then apply the overrides (dict or None)'''
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise KeyError(f'unknown model constants: {sorted(unknown)}')
    C.clear()
    C.update(DEFAULTS)
    C.update({k: float(v) for k, v in overrides.items()})
