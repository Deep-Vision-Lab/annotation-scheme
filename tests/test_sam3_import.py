"""SAM 3's modules import without a real triton, and PyTorch never sees the stand-in.
Run: python -m tests.test_sam3_import   (needs the requirements; no GPU, no weights)"""
import importlib.util
import sys

from webapp import sam3model


def test_predictor_class_imports():
    real = importlib.util.find_spec('triton') is not None
    cls = sam3model.predictor_class()
    assert cls.__name__ == 'Sam3ObjectPredictor'
    for n in sam3model._SAM2_METHODS + sam3model._SAM3_METHODS:
        assert n in cls.__dict__, n
    if not real:
        assert not any(k == 'triton' or k.startswith('triton.') for k in sys.modules), 'stand-in triton left behind'
        assert importlib.util.find_spec('triton') is None


def test_torch_compiler_still_imports():
    import torch._inductor.utils  # noqa: F401  (fails when torch takes the stand-in for a real triton)
    from torch.utils._triton import has_triton
    if importlib.util.find_spec('triton') is None:
        assert not has_triton()


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('pass', name)
    print('OK')
