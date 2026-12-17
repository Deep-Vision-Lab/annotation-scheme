from . import _Any

constexpr = int


def __getattr__(name):
    return _Any()
