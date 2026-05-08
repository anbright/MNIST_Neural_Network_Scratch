# Overview

The MNIST dataset is a handwriting dataset that contains 70k 28x28 grayscale images of a handwritten digit from 0-9 with 60k training and 10k test examples. The goal is to construct a neural network that can take an image (one 28x28 input) and classify it into one of the classes 0-9. To simplify the problem, we will flatten each input image into a (28x28 = 784) vector.  

# Neural Network Overview

A neural network is a machine learning method that applies sequential layers to produce an output. Each sequential layer is composed of linear units, each of which takes the input from a previous layer, performs a multiplication using a set of weights and bias, applies a a non-linear transform using an activation function, and produces an output. For the classification problem, the input of a 28x28 image is fed into the network resulting in an output of a single prediction for the class.

## Multi-class Logistic Regression

Our first attempt to solve the problem will be to use multinomial logistic regression, which is a subset of neural networks that has only a single layer.

### Logistic Regression

For a single class logistic regression which models a binary problem, such as classifying whether a digit is `one` or `not_one`, we attempt to find parameters $w_i$ to solve the logistic regression equation: 

$$ \hat{y} = \sigma\!\left(\sum_{i=1}^{d} w_i x_i + b\right) $$

Here, $w_i$ refers to the amount the feature $x_i$ contributes to the overall classification and $b$ is a learned bias parameter. The sigmoid function compresses the result of the linear summation, which can take any arbitrary value, into the space $[0, 1]$, providing a probability estimate for the likelihood of $y_{hat}$
$$
\sigma(z) = \frac{1}{(1+e^{-z})}
$$

Finally, given that we need actually predict a class, our final output will be of the form `argmax(y_hat)` which would be equivalent to predicting 1 if $y_{hat}$ >0.5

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