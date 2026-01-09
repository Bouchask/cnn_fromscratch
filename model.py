import numpy as np
from cnn_layers import Conv2D, ReLU, MaxPool, Dense, Softmax

class CNNModel:
    def __init__(self):
        # Input: 28x28x1
        self.conv = Conv2D(n_filters=8, kernel_size=3, padding=0, input_channels=1) 
        # Output: 26x26x8
        self.relu = ReLU()
        self.pool = MaxPool(size=2, stride=2) 
        # Output: 13x13x8
        
        self.flat_dim = 8 * 13 * 13
        self.dense = Dense(self.flat_dim, 10)
        self.softmax = Softmax()

    def forward(self, x):
        out = self.conv.forward(x)
        out = self.relu.forward(out)
        out = self.pool.forward(out)
        
        self.flat_shape = out.shape
        out_flat = out.reshape(out.shape[0], -1)
        
        logits = self.dense.forward(out_flat)
        probas = self.softmax.forward(logits)
        
        return logits, probas

    def backward(self, grad_logits, learning_rate):
        # grad_logits is dL/dz where z are logits
        # Backprop through Dense
        grad_flat = self.dense.backward(grad_logits, learning_rate)
        
        # Reshape back to tensor
        grad_pool = grad_flat.reshape(self.flat_shape)
        
        # Backprop through Pool
        grad_relu = self.pool.backward(grad_pool)
        
        # Backprop through ReLU
        grad_conv = self.relu.backward(grad_relu)
        
        # Backprop through Conv
        self.conv.backward(grad_conv, learning_rate)