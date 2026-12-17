"""Stand-in for Triton (not available on Windows) so SAM3's modules import. Only SAM3's training-time click sampler
(edt_triton) and the hole filling the tracker leaves off use Triton kernels; calling one raises."""


class _Any:
    def __getattr__(self, name):
        return _Any()

    def __call__(self, *a, **k):
        if len(a) == 1 and callable(a[0]) and not k:      # used as a decorator: keep the function, unusable
            fn = a[0]

            def missing(*_a, **_k):
                raise RuntimeError(f'{getattr(fn, "__name__", "kernel")} needs Triton, which is not installed')
            return missing
        return _Any()

    def __getitem__(self, k):
        return _Any()


def jit(fn=None, **kw):
    return _Any()(fn) if fn is not None else _Any()


def __getattr__(name):
    return _Any()
