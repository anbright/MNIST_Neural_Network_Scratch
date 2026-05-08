# Problem

The MNIST dataset is a handwriting dataset that contains 70k 28x28 grayscale images of a handwritten digit from 0-9 with 60k training and 10k test examples. The goal is to construct a neural network that can take an image (one 28x28 input) and classify it into one of the classes 0-9. To simplify the problem, we will flatten each input image into a (28x28 = 784) vector.

# Neural Network Overview

A neural network is a machine learning method that applies sequential layers to produce an output. Each sequential layer is composed of linear units, each of which takes the input from a previous layer, performs a multiplication using a set of weights and bias, applies a a non-linear transform using an activation function, and produces an output. For the classification problem, the input of a 28x28 image is fed into the network resulting in an output of a single prediction for the class.

## Logistic Regression

For our basic network, we would take a input x = (n, 784) matrix of images where n corresponds to the number of images and 784 is the raw pixel values of the images.

For our network, we can create a basic network with one hidden layer that maps from x to y_hat where y_hat where y_hat is a one-hot matrix corresponding to our prediction for the output. Mathematically, we want to achieve:

```
y_hat = sigmoid(x*h + b)
```

Breaking this down into layers, we want:

```
x = (n, 784)
H = (784, 10) - an input layer that will take a pixel from each input and multiply it by a weight h for each output category 0-9
b = (10) - a bias term that will apply a bias of b to each example

A = x @ H + b - applies the layer to the input. For example, the layer applies for each class
- Class 0: h_1^1 * x_1 + ... + h_784^1 + x_784 + b
- Class 9: h_1^10 * x_1 + ... + h_784^10 + x_784 + b

o = softmax(A) - a non-linear mapping converting the hidden weights into a probability distribution for the class
e.g. 0: 0.05, 1: 0.0, ..., 9: 0.90

Output = argmax(o) - returns a one hot for the highest probability class
e.g. 0: 0, ..., 9: 1
```

Applying this with no hidden layers is equivalent to applying logistic regression.

### Backpropagation

In order to learn the right model, our goal is to minimize the training error or equivalentally, we are looking to maximize the number of correct predictions our model outputs. Thus, our loss is the percentage of incorrect predictions. This is achieved using cross-entropy loss.

```

```
