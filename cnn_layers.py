import numpy as np

def get_im2col_indices(x_shape, field_height, field_width, padding=0, stride=1):
    N, C, H, W = x_shape
    assert (H + 2 * padding - field_height) % stride == 0
    assert (W + 2 * padding - field_width) % stride == 0
    out_height = int((H + 2 * padding - field_height) / stride + 1)
    out_width = int((W + 2 * padding - field_width) / stride + 1)

    i0 = np.repeat(np.arange(field_height), field_width)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_height), out_width)
    j0 = np.tile(np.arange(field_width), field_height * C)
    j1 = stride * np.tile(np.arange(out_width), out_height)
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)

    k = np.repeat(np.arange(C), field_height * field_width).reshape(-1, 1)

    return (k, i, j)

def im2col_indices(x, field_height, field_width, padding=0, stride=1):
    p = padding
    x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode='constant')

    k, i, j = get_im2col_indices(x.shape, field_height, field_width, padding, stride)

    cols = x_padded[:, k, i, j]
    C = x.shape[1]
    cols = cols.transpose(1, 2, 0).reshape(field_height * field_width * C, -1)
    return cols

def col2im_indices(cols, x_shape, field_height, field_width, padding=0, stride=1):
    N, C, H, W = x_shape
    H_padded, W_padded = H + 2 * padding, W + 2 * padding
    x_padded = np.zeros((N, C, H_padded, W_padded), dtype=cols.dtype)
    k, i, j = get_im2col_indices(x_shape, field_height, field_width, padding, stride)
    cols_reshaped = cols.reshape(C * field_height * field_width, -1, N)
    cols_reshaped = cols_reshaped.transpose(2, 0, 1)
    np.add.at(x_padded, (slice(None), k, i, j), cols_reshaped)
    if padding == 0:
        return x_padded
    return x_padded[:, :, padding:-padding, padding:-padding]

class Conv2D:
    def __init__(self, n_filters, kernel_size, stride=1, padding=0, input_channels=1):
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Xavier initialization
        self.filters = np.random.randn(n_filters, input_channels, kernel_size, kernel_size) * np.sqrt(2.0 / (kernel_size * kernel_size * input_channels))
        self.b = np.zeros(n_filters)
        
        self.cache = None

    def forward(self, x):
        n_filters, d_x, h_filter, w_filter = self.filters.shape
        n_x, d_x, h_x, w_x = x.shape
        h_out = (h_x - h_filter + 2 * self.padding) // self.stride + 1
        w_out = (w_x - w_filter + 2 * self.padding) // self.stride + 1

        x_col = im2col_indices(x, h_filter, w_filter, padding=self.padding, stride=self.stride)
        w_col = self.filters.reshape(n_filters, -1)

        out = w_col @ x_col + self.b.reshape(-1, 1)
        out = out.reshape(n_filters, h_out, w_out, n_x)
        out = out.transpose(3, 0, 1, 2)

        self.cache = (x, x_col, w_col)
        return out

    def backward(self, dout, learning_rate):
        x, x_col, w_col = self.cache
        n_filter, d_filter, h_filter, w_filter = self.filters.shape

        db = np.sum(dout, axis=(0, 2, 3))
        
        dout_reshaped = dout.transpose(1, 2, 3, 0).reshape(n_filter, -1)
        dw = dout_reshaped @ x_col.T
        dw = dw.reshape(self.filters.shape)

        dx_col = w_col.T @ dout_reshaped
        dx = col2im_indices(dx_col, x.shape, h_filter, w_filter, padding=self.padding, stride=self.stride)

        self.filters -= learning_rate * dw
        self.b -= learning_rate * db

        return dx

class ReLU:
    def __init__(self):
        self.cache = None

    def forward(self, x):
        self.cache = x
        return np.maximum(0, x)

    def backward(self, dout, learning_rate=None):
        x = self.cache
        dx = dout * (x > 0)
        return dx

class MaxPool:
    def __init__(self, size=2, stride=2):
        self.size = size
        self.stride = stride
        self.cache = None

    def forward(self, x):
        N, C, H, W = x.shape
        H_out = (H - self.size) // self.stride + 1
        W_out = (W - self.size) // self.stride + 1
        
        x_reshaped = x.reshape(N, C, H // self.size, self.size, W // self.size, self.size)
        out = x_reshaped.max(axis=(3, 5))
        
        self.cache = (x, x_reshaped, out)
        return out

    def backward(self, dout, learning_rate=None):
        x, x_reshaped, out = self.cache
        N, C, H, W = x.shape
        
        out_newaxis = out[:, :, :, np.newaxis, :, np.newaxis]
        mask = (x_reshaped == out_newaxis)
        
        dout_newaxis = dout[:, :, :, np.newaxis, :, np.newaxis]
        dx_reshaped = mask * dout_newaxis
        
        dx = dx_reshaped.reshape(N, C, H, W)
        
        return dx

class Dense:
    def __init__(self, input_dim, output_dim):
        self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.b = np.zeros(output_dim)
        self.cache = None

    def forward(self, x):
        self.cache = x
        return x @ self.W + self.b

    def backward(self, dout, learning_rate):
        x = self.cache
        dW = x.T @ dout
        db = np.sum(dout, axis=0)
        dx = dout @ self.W.T
        
        self.W -= learning_rate * dW
        self.b -= learning_rate * db
        
        return dx

class Softmax:
    def forward(self, x):
        exp = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)
