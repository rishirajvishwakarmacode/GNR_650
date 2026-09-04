from cuda_ops.kernels import softmax_forward, softmax_backward


class SoftmaxFused:
    def __init__(self, axis=-1):
        if axis != -1:
            raise NotImplementedError("SoftmaxFused only supports axis=-1")
        self.axis = axis
        self._out = None

    def forward(self, x):
        out = softmax_forward(x)
        self._out = out
        return out

    def backward(self, dY):
        if self._out is None:
            raise RuntimeError("SoftmaxFused.backward called before forward")
        return softmax_backward(self._out, dY)
