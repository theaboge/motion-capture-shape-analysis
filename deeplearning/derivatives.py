
def central_differences(f, x, h=1e-4, **kwargs):
    return (0.5 / h) * (f(x + h, **kwargs) - f(x - h, **kwargs))

