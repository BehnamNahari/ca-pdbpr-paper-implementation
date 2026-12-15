"""Optional numba acceleration.

The numerical kernels are written as plain Python loops.  With numba they are
compiled to machine code; without it they still run (very slowly), which is
enough for the unit tests on toy data.
"""
try:
    from numba import njit, prange  # type: ignore

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - exercised only when numba is absent
    HAVE_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def wrap(fn):
            return fn

        return wrap
