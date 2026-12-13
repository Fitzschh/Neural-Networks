 # MNIST Neural Networks from First Principles
## Mathematical Foundations, Implementation, and Computational Analysis
### Independent Computational Mathematics and Machine Learning Project

$\qquad \qquad \qquad \qquad$ ![Neural Networks](assets/neural-network-heading.webp)

### Abstract

This project explores the mathematical foundations and computational implementation of a neural networks using a MNIST Handwritten Digit Classifier as a basis problem. Starting from linear algebra, through vectors, matrix, exponentials and logarithms, to calculus, partial derivatives, gradients, and probabilities. The project emphasizes how heavy the role of mathematics is to this field. 

Using a Multilayer Perceptron (MLP), the project was able to successfully implement a working neural network that is able to classify a handwritten digit. The implementation strongly highlights the entire training process, such as forward propagation, backpropagation, and gradient-descent. Moreover, optimization algorithms were also explored; such as: Stochastic Gradient Descent (SGD), SGD with Momentum, RMSProp, and Adam.

Beyond implementation, the project also explored computational analysis, the differences between implementations of pure Python with a NumPy based implementation, computational efficiency, computational and hardware limitations. The project was also able to visualize the implemented network using t-SNE, as well as explore the idea of t-SNE itself.

In conclusion, the project aims to provide a foundational study of neural network mechanics. Starting with mathematical theory up to practical implementation and optimization.


## Overview

### What the project is

Using the MNIST handwritten digit dataset, I built a multilayer neural network to explore forward propagation, backpropagation, activation functions, loss computation, and optimization. The goal isn't simply to classify handwritten digits, but to understand how each mathematical operation contributes to the learning process.

### Motivation

The increasing accessibility of machine learning frameworks has significantly simplified the implementation of neural networks. However, these abstractions can obscure the underlying mathematical operations, particularly for individuals attempting to understand how neural networks learn and optimize their parameters. The whole purpose of the project is to learn the core ideas or the fundamental mathematics of a neural network.

### Methodology

The project serves as a tangible output while learning the fundamental mathematics used for Artificial Intelligence, by building it from the ground up using Pure Python implementation, without using any NumPy and PyTorch or TensorFlow libraries throughout the start. 

The project also encourages the use and need for low level implementations of several functions, such as a summation function made with pure python, or the crucial mathematical functions used in Machine Learning, such as the dot product, softmax and more.

## Table of Contents

- [Chapter I](#chapter-i)
 - [Mathematical Principles](#mathematical-principles)
   - [Linear Algebra](#linear-algebra)
     - [Vectors](#vectors)
     - [Matrices](#matrices)
   - [Neurons](#neurons)
     - [Weights](#weights)
     - [Inputs](#inputs)
     - [Bias](#bias)
   - [Linear Transformations](#linear-transformations)
     - [Scalar to Vector Operations](#scalar-to-vector-operations)
     - [Dot Product](#dot-product)
     - [Dimensions](#dimensions)
- [Chapter II](#chapter-ii)
 - [Mathematical Implementation](#mathematical-implementation)
   - [Problem](#problem)
   - [Neural Network Architecture](#neural-network-architecture)
     - [4 Layered Neural Network](#4-layered-neural-network)
     - [Input Layer](#input-layer)
     - [Hidden Layers](#hidden-layers)
     - [Output Layer](#output-layer)
   - [Forward Propagation](#forward-propagation)
     - [Pre-Activated Neuron](#pre-activated-neuron)
     - [Activation Function ReLU](#activation-function-relu)
     - [Softmax Activation Function](#softmax-activation-function)
     - [Cross-Entropy Loss](#cross-entropy-loss)
   - [Backpropagation](#backpropagation)
     - [Partial Derivatives](#partial-derivatives)
     - [Gradient Descent](#gradient-descent)
   - [The Entire Network](#the-entire-network)
     - [Hyperparameter: Epoch](#hyperparameter-epoch)
     - [Accuracy](#accuracy)
     - [Convergence](#convergence)
 - [Chapter III](#chapter-iii)
  - [Computational Analysis and Research Findings](#computational-analysis-and-research-findings)
    - [Optimization Algorithms](#optimization-algorithms)
      - [Stochastic Gradient Descent](#stochastic-gradient-descent)
      - [Mini-Batch Gradient Descent](#mini-batch-gradient-descent)
      - [SGD with Momentum](#sgd-with-momentum)
      - [Root Mean Square Propagation](#root-mean-square-propagation)
      - [Adam Optimizer](#adam-optimizer)
    - [General Findings](#general-findings)
      - [Computational Efficiency](#computational-efficiency)
      - [Computational Analysis](#computational-analysis)
      - [Altering Architectures](#altering-architectures)
    - [t-SNE](#t-sne)
      - [Dimensionality Reduction](#dimensionality-reduction)
      - [Euclidean Distance](#euclidean-distance)
      - [Probabilities](#probabilities)
      - [Mean and Standard Deviation](#mean-and-standard-deviation)
      - [Gaussian Distribution](#gaussian-distribution)
      - [Gaussian Probabilities in t-SNE](#gaussian-probabilities-in-t-sne)
      - [Perplexity](#perplexity)
      - [Joint Probabilities](#joint-probabilities)
      - [Student's t-distribution](#students-t-distribution)
      - [KL Divergence](#kl-divergence)
      - [Optimization](#optimization)
      - [Applying t-SNE](#applying-t-sne)
    - [Remarks](#remarks)
      - [Conclusion](#conclusion)

## Chapter I

## Mathematical Principles

### <ins>Linear Algebra</ins>

In programming, linear algebra has been widely used especially with game development. What actually is the difference between linear algebra and the traditional and usual algebra we learned during high school and college? And why do we need this for Artificial Intelligence as well?

The core idea is that the algebra we know only solves one problem at a time. What makes linear algebra so special is that it allows multiple calculations to happen all at once. And since we are dealing with multivariable problems when it comes to game development or artificial intelligence, linear algebra is crucial in these cases.

#### <ins>Vectors</ins>

In neural networks, vectors are seen differently than how they are in math and physics. In math, they are seen as arrows, a quantity that has both magnitude and direction. In our case, we refer to it as containers for data. It is an array of numbers where it represents a specific attribute or feature. 

Take this equation for example

$$ \mathbf{x} =  
\begin{bmatrix} 
x_1 \\ 
x_2 \\ 
x_3 
\end{bmatrix} $$

We can say that the whole vector is an object. While $x_1$, $x_2$, $x_3$ is the features of the object. Suppose that object is a chair, we could say that $x_1$ is representing the legs of a chair, then $x_2$ is whether the chair has a backrest or not, and $x_3$ could be if the chair is portable or not.

#### <ins>Matrices</ins>

Like vectors, a matrix is an array of numbers and information that serves as containers for the data that we need in neural networks.

There are two use cases for the matrix:

1.) Containers of data - storing and representing a series of valuable data (an example would be a data set)

2.) Containers of weights - a weight represents the neuron's ability to influence relative to the received input (most common use case)

Consider this equation:

$$
\mathbf{A} = 
\begin{bmatrix}
x_1 & y_1 & z_1 \\
x_2 & y_2 & z_2
\end{bmatrix}
$$

Where $A$ can be a representation of several objects with their own features, take $x_1$ and $x_2$ for example; they are on the same column, which can also be represented as a vector. While $y$ and $z$ also operate on the same idea. They can conceptually mean that, matrix $A$ contains three objects of the same kind with two features for each. This is how matrices are used as data sets. 

As for how matrices is used commonly in neural networks, which are storing weights. It is a bit different than how it is used as data sets.

Consider this matrix $W$:

$$
\mathbf{W} =
\begin{bmatrix}
0.1 & 0.25 & 0.6 & 0.12 \\
0.23 & 0.43 & 0.23 & 0.11 \\
0.54 & 0.68 & 0.13 & 0.25
\end{bmatrix}
$$

On its own, it simply looks like a matrix with a bunch of numbers in it. Unlike data sets, where the values stored in a matrix is a vector whose use and what it represents are something that we inform beforehand. When storing weights, it is entirely different; it is a bunch of digits distributed randomly in each of their place in the matrix. To understand, knowing why weights are randomly initialized first is important.

### <ins>Neurons</ins>

Neural network is based on the biological neurons humans have, although artificial; it somewhat copies the "learning" process of a neuron. So we form a mathematical concept for these neurons in our program. 

Consider this matrix again: 

$$
\mathbf{W} =
\begin{bmatrix}
0.1 & 0.25 & 0.6 & 0.12 \\
0.23 & 0.43 & 0.23 & 0.11 \\
0.54 & 0.68 & 0.13 & 0.25
\end{bmatrix}
$$

Each column, is the weights of a neuron. And the digits inside that weight is what makes a neuron distinguish an input, at least when trained. In this case, or rather, in most case; the weights are initialized in random as a "raw" representation of an untrained neuron. 

#### <ins>The Mathematical Formula of a Neuron</ins>

$$
z = Wx + b
$$

##### This is the most fundamental formula in neural networks

So why is it initialized in random? What exactly are the weights?

#### <ins>Weights</ins>

This is what the matrix $W$ represents on the mathematical formula of a neuron. It is a matrix filled with digits distributed randomly at first. It is random because it crosses out symmetry on the weights. Imagine if all weight values are equal, then the results would be identical as well. This is will make sense later on when the idea of updating the weights is introduced. 

In this matrix: 

$$
\mathbf{W} =
\begin{bmatrix}
0.1 & 0.25 & 0.6 & 0.12 \\
0.23 & 0.43 & 0.23 & 0.11 \\
0.54 & 0.68 & 0.13 & 0.25
\end{bmatrix}
$$

Each digits in a row represents the weights of that neuron. 

#### <ins>Inputs</ins>

This is what $x$ is representing on the mathematical formula of a neuron. Most of the time, it is a vector; but there are cases where it is a matrix as well. But in this project, it is usually a vector containing the features and data of an input. 

Consider this vector:

$$
\mathbf{x} = 
\begin{bmatrix}
0.98 \\
0.45 \\
0.32 \\
0.12 
\end{bmatrix}
$$

This is an example of an input where it has four features. It represents the data of an input mathematically. 

#### <ins>Bias</ins>

For the bias where it represents the $b$ on the neuron formula, the primary reason is purely mathematical. Consider the mathematical formula for the neuron $z = Wx + b$. If we removed $b$, the origin for each would be at (0, 0), making it harder for the network to distinguish patterns and is limited only to that certain origin. By adding a bias, the boundaries can be placed anywhere on the graph, as it "shifts" the equation. Which is why the formula for a neuron is $z = Wx + b$. 

Consider this vector:

$$
\mathbf{b} = 
\begin{bmatrix}
0.2 \\
0.5 \\
0.1 
\end{bmatrix}
$$

One thing you will notice is that the number of rows in a bias is also the same number of rows a weight has. It is because, for each neuron, it has one bias value for each. And we have already established that the number of rows in a matrix containing weights, is the number of neurons there is. 

When combined, the equation eventually looks like this:

$$
z = Wx + b
$$

$$
z = 
\begin{bmatrix}
0.1 & 0.25 & 0.6 & 0.12 \\
0.23 & 0.43 & 0.23 & 0.11 \\
0.54 & 0.68 & 0.13 & 0.25
\end{bmatrix}
\begin{bmatrix}
0.98 \\
0.45 \\
0.32 \\
0.12 
\end{bmatrix} + 
\begin{bmatrix}
0.2 \\
0.5 \\
0.1 
\end{bmatrix}
$$

This is what a neuron operations looks like mathematically. 

You will also notice that the input vector is the only one that isn't symmetrically aligned to both weights and biases. It is the only one with 4 features while the weights and biases only has three. 

### <ins>Linear Transformations</ins>

#### <ins>Scalar to Vector Operations</ins>

Now we will introduce the first fundamental operations in linear algebra that is essential for neural networks and is the key to understanding why the mathematics inside a neural network works.

Consider this equation:

$$
c = 4 \qquad
\mathbf{v} = 
\begin{bmatrix}
0.3 \\
0.2 \\
0.1 
\end{bmatrix}
$$
$$
c(\mathbf{v}) = 
4
\begin{bmatrix}
0.3 \\
0.2 \\
0.1 
\end{bmatrix}
$$
$$
c(\mathbf{v}) = 
\begin{bmatrix}
4(0.3) \\
4(0.2) \\
4(0.1) 
\end{bmatrix}
$$

This is an example of a scalar to vector operations, the scalar multiplies every feature of a vector by itself.

But in neural networks, we aren't dealing with just a single digit, but a lot of them. So we do an operation one step further. 

#### <ins>Dot Product</ins>

We have tackled what scalar to vector operations looks like, but what if it’s a vector to vector, or even a vector to matrix operations? That’s what dot product is. Instead of one value affecting a vector, there are several at once. And knowing how it works and behaves is crucial to understanding how the entire neural network operates without abstraction.

Consider this equation: 

$$
\mathbf{W} = 
\begin{bmatrix}
0.1 & 0.25 & 0.6 & 0.12 \\
0.23 & 0.43 & 0.23 & 0.11 \\
0.54 & 0.68 & 0.13 & 0.25
\end{bmatrix}
\qquad
\mathbf{x} =
\begin{bmatrix}
2 \\
3 \\
1 \\
5
\end{bmatrix}
$$

Let:

$$
\mathbf{Wx} =
\begin{bmatrix}
0.1 & 0.25 & 0.6 & 0.12 \\
0.23 & 0.43 & 0.23 & 0.11 \\
0.54 & 0.68 & 0.13 & 0.25
\end{bmatrix}
\begin{bmatrix}
2 \\
3 \\
1 \\
5
\end{bmatrix}
$$

Unlike scalar to vector where it has one feature, and we only need to multiply that feature to the features inside a vector or a matrix; for a dot product, it is commonly used when a case like vector to vector or vector to matrix happens. 

Take $Wx$ as an example:

$$
\mathbf{Wx} =
\begin{bmatrix}
0.1 & 0.25 & 0.6 & 0.12 \\
0.23 & 0.43 & 0.23 & 0.11 \\
0.54 & 0.68 & 0.13 & 0.25
\end{bmatrix}
\begin{bmatrix}
2 \\
3 \\
1 \\
5
\end{bmatrix}
$$

Multiply the vector $x$ to each corresponding column per neuron in matrix $W$:

$$
\mathbf{Wx} =
\begin{bmatrix}
0.1(2) +& 0.25(3) +& 0.6(1) +& 0.12(5) \\
0.23(2) +& 0.43(3) +& 0.23(1) +& 0.11(5) \\
0.54(2) +& 0.68(3) +& 0.13(1) +& 0.25(5)
\end{bmatrix}
$$

$$
\mathbf{Wx} =
\begin{bmatrix}
2.15 \\
2.53 \\
4.5
\end{bmatrix}
$$

and then sum up the product of each feature into one result per each neuron.

#### <ins>Dimensions</ins>

As you have observed, the result of $Wx$ only has 3 neurons, while the input $x$ has 4 features. That is because the result follows the same dimension as the weights. There are some rules these operations must abide. 

Take a look at this equation:

$$
\mathbf{Wx} =
\begin{bmatrix}
0.1(2) +& 0.25(3) +& 0.6(1) +& 0.12(5) \\
0.23(2) +& 0.43(3) +& 0.23(1) +& 0.11(5) \\
0.54(2) +& 0.68(3) +& 0.13(1) +& 0.25(5)
\end{bmatrix}
$$

$$
\mathbf{Wx} =
\begin{bmatrix}
2.15 \\
2.53 \\
4.5
\end{bmatrix}
$$

We see a 3x4 matrix being converted into a 3x1 vector as a result. 

That is because of this theorem:

$$
\mathbb{ℝ}^{m \times n} \times \mathbb{ℝ}^{n \times 1} \rightarrow \mathbb{ℝ}^{m \times 1}
$$

Where $m$ is the dimension for the rows of a matrix, while $n$ is the dimension for the columns of a matrix. While a vector has $n$ as a number of rows or features a vector has, and 1 as a column.

Thus, we portray the entire equation as:

$$
(m \times n)(n \times 1) = (m \times 1)
$$

In the case of $W$ and $x$, $W$ has dimensions of $(3 \times 4)$ while $x$ has dimensions of $(4 \times 1)$. Notice that in the equation $(m \times n)(n \times 1) = (m \times 1)$, The $n$ of $(m \times n)$ and $(n \times 1)$ has the same value, and in our example; the value is 4. It shows that the number of features a vector must have has to be the same number of columns the matrix has.

## Chapter II

## Mathematical Implementation

### <ins>Problem</ins>

In this project, we have already established that we will be using an MNIST Handwritten Digit Classifier as our sample problem. Since traditional programming cannot determine accurately or in absolute precision what a human's handwritten digit looks like, we must make a computer learn how to think by itself by generalizing a concept or an object through parts, patterns and forms.

As such, we will be constructing a Multilayer Perceptron (MLP) neural network.

### Neural Network Architecture

![Neural Network Architecture](assets/neural-network.jpeg)

Every neuron of each layer is communicating with one another.

#### <ins>4 Layered Neural Network</ins>

This design is suitable enough for a MNIST Handwritten Digit Classifier Network. A neural network consists of several layers, we have the Input Layer, Hidden Layers, and the Output Layer. As they are named, the Input Layer consists the layer where the input is being fed to the network. The Hidden Layers are the extra layers, and is also the layer where "learning" mostly occurs. They can be as many layers as you want, but increasing the number of layers may provide "deep learning" but it doesn't guarantee increase in performance all the time, in fact it could worsen the network when it is forced to do "deep learning" for simple tasks such as recognizing a handwritten digit. And finally, the Output Layer; where the network successfully processes the input and predicts an output.

#### <ins>Input Layer</ins>

To be able to let a network read an image, we must first turn that same image into numerical data. One way to do it would be the color black and white, since we are only dealing with digits; this serves as the best viable approach as of now. We know that black is 0.0 while white is 255.0. We then divide that value by the maximum, which is 255.0 to convert these large whole numbers into numbers lesser than 1 without actually changing their relative proportion, simply we are normalizing the data. Since we are only using Multilayer Perceptron (MLP) as a starting architecture. We turn these numerical data into a flattened vector; making it a 1-D vector with 784 features based on the 28 × 28 pixelated image. 

Take this image as an example:

![Sample Image](images/five_test1.png)

Let us say that this single image of a handwritten digit 5 is a 28 x 28 pixel image. 

We have a total of 784 pixels, so a total of 784 worth of data from a single image.

Instead of reading 28 pixels per row, repeating such process 28 times. A Multilayer Perceptron instead flattens it into a 1-D vectorized data, so the network can read it in one go. 

So it looks like this mathematically:

$$
\begin{bmatrix}
x_1 \\
x_2 \\
\vdots \\
x_{784}
\end{bmatrix}
$$

Where we have a vector input, with 784 features in total.

#### <ins>Hidden Layers</ins>

To further understand what the hidden layers looks like mathematically, we will be visualizing it through a matrix

Layer 1

$$
\begin{bmatrix}
W_{1,1}^1 & W_{1,2}^1 & \cdots & W_{1,m}^1 \\
W_{2,1}^1 & W_{2,2}^1 & \cdots & W_{2,m}^1 \\
\vdots & \vdots & \ddots & \vdots \\
W_{n,1}^1 & W_{n,2}^1 & \cdots & W_{n,m}^1
\end{bmatrix}
$$

Layer 2

$$
\begin{bmatrix}
W_{1,1}^2 & W_{1,2}^2 & \cdots & W_{1,m}^2 \\
W_{2,1}^2 & W_{2,2}^2 & \cdots & W_{2,m}^2 \\
\vdots & \vdots & \ddots & \vdots \\
W_{n,1}^2 & W_{n,2}^2 & \cdots & W_{n,m}^2
\end{bmatrix}
$$

We can see that $W^1$ represents the weights  of Layer 1, while $W^2$ represents the weights of Layer 2. While n represents the number of neurons the layer has. And m is the number of inputs this layer should take as we have discussed previously in dimensions.

#### <ins>Output Layer</ins>

After the entire process, the network ends with a classification vector where it represents the digits the network can choose from as a predicted answer.

It fundamentally looks like this:

$$
\begin{bmatrix}
ŷ_0 \\
ŷ_1 \\
ŷ_2 \\
ŷ_3 \\
ŷ_4 \\
ŷ_5 \\
ŷ_6 \\
ŷ_7 \\
ŷ_8 \\
ŷ_9 \\
\end{bmatrix}
$$

Where each $ŷ_n$ is a class, where $n$ is the digit that they represent. And the network predicts which of these 10 classes they mathematically lean towards and give a predictive answer. 

### <ins>Forward Propagation</ins>

Forward propagation is the process in which the contents of the input vector, is being passed through the network and is affecting how the neurons react to it along the way.

The flow essentially looks like:

$$
x \rightarrow W^1x \rightarrow W^1x + b^1 \rightarrow z^1 \rightarrow ReLU(z^1) \rightarrow a^1 \rightarrow W^2a^1 \rightarrow \cdots \rightarrow z^n \rightarrow Softmax(z^n) \rightarrow ŷ_m \rightarrow \mathcal{L}
$$

Starting from the input vector $x$, multiplied to the weights of the first layer $W^1$, then bias $b^1$ is added, and then results a pre-activated neuron $z^1$, which is plugged into a ReLU function $ReLU(z^1)$, then an activated neuron $a^1$; repeat the process until it reaches the $z^{n^{th}}$ layer of the network, and is activated through a softmax function to classify a digit in the output layer.

#### <ins>Pre-Activated Neuron</ins>

A pre-activated neuron is the result of an input $x$ being processed to a neuron $z = Wx + b$. It is still pre-activated as it hasn't been plugged into an activation function, where it prevents linearity toward the network which allows it to learn more patterns.

This is more of a raw result in a neuron equation, which can either be a negative value or a positive value. Which makes it linear since it still follows the formula $z = Wx + b$, which is highly identical to $y = mx + b$. 

#### <ins>Activation Function ReLU</ins>

ReLU or Rectified Linear Unit, is an activation function used in neural network to determine which neurons must be activated or must not be activated. It is basically the on and off switch for a neuron, allowing it to recognize which value of the input affected which neuron at this specific value. 

The function essentially looks like:

$$
\text{ReLU}(z) = \begin{cases}
z, & \text{if } z > 0 \\
0, & \text{if } z \le 0
\end{cases}
$$

Which by definition, takes pre-activated neurons and flattens every negative value to zero as well as neurons that has values of zero, and accepts values above zero as it is.

For example:

$$
z =
\begin{bmatrix}
2.12 \\
0.90 \\
1.55 \\
-1.20 \\
1.82 \\
-3.50 \\
3.45 \\
0.00 \\
-0.35
\end{bmatrix}
$$

We should be expecting results like:

$$
a =
\begin{bmatrix}
2.12 \\
0.90 \\
1.55 \\
0 \\
1.82 \\
0 \\
3.45 \\
0 \\
0
\end{bmatrix}
$$

As we can clearly observe, the negative values are eliminated.

Since we essentially have pre-activated neurons like this:

$$
z =
\begin{bmatrix}
z_1 \\
z_2 \\
\vdots \\
z_n
\end{bmatrix}
$$

Where $n$ indicates the number of pre-activated neurons this particular layer has produced. 

So we can establish that:

$$
a_i =
\text{ReLU}(z_i) = \begin{cases}
z, & \text{if } z > 0 \\
0, & \text{if } z \le 0
\end{cases}
$$

As both the activated neurons and pre-activated neurons should have the same dimensions of $\mathbb{ℝ}^{n \times 1}$. With each values in $z_i$, must correspond to the activated neurons $a_i$ as a result after activation. These values correspond with one another through the index of $i$. 

#### <ins>Softmax Activation Function</ins>

After successfully passing through several layers, the processed information arrives at the last layer of the network, which is the Output Layer. In our case, the output layer consists of 10 classes for 10 different digits: {0, 1, 2, $\ldots$, 9}. To determine what the answer is, we must only accept one valid answer in our case. To do so, among these 10 digits; we will be combining everything to result with 1. So the main idea is to distribute the information from the network into a single value of 1. 

One mathematical concept that fits well with the means of only one answer is probability. The highest probability among these classes of digit would be the network's answer or predicted answer. So we turn these 10 classes into probabilities, and compare them to other digits to classify which digit is most likely the input is. The core idea would be distributing the information of these logits where the sum to all of them is 1. 

One mathematical idea solves that exact specific problem:

First we will introduce euler's number $e$:

$$
e \approx 2.7183...
$$

Why is it relevant?

It prevents numbers from ever becoming negative, it guarantees that every term is strictly positive $(e^z > 0)$.

Why is it essential?

We introduce the activation function that will turn these 10 logits into a probability based answer from the network.

This is the Softmax activation function:

$$
Softmax = \frac{e^{z_i}}{\sum_{j=0}e^{z_j}}
$$

$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad$ or

$$
ŷ = \frac{e^{z_i}}{\sum_{j=0}e^{z_j}}
$$

Where $ŷ$ is basically the vector containing the probabilities after the activation function. 

If zero exists in this activation function, in the numerator; it becomes zero. In the denominator though, is significantly worse, which would result to undefined or basically just breaks the equation. So $e^x$ exists, where $x$ is the logits $z_i$ where $i$ represents at which index this logit is.

#### <ins>Cross-Entropy Loss</ins>

The network can now successfully predict a digit, but we have no means of determining how confident and accurate it is in its answers or predictions. As such, the Cross-Entropy Loss is introduced; used for determining how confident or how inaccurate the network is. 

Instead of measuring in accuracy, we will be calculating for inaccuracy instead. The lower the loss between the prediction and the real value is, the successful the network has generalized a concept. Although having no loss, wouldn't automatically be better for a network, as in most case it would mean that the network simply memorized the trained material and struggles to process new information or data.

The equation for Cross-Entropy Loss is:

$$
\mathcal{L}(y,ŷ) = - \sum_{i=0}^9y_i\ln(ŷ_i)
$$


To understand, comparison between $ŷ$; the network's predicted outcome, and $y$; the true label of the input.

In our case, it usually is written in a form of:

$$
ŷ =
\begin{bmatrix}
ŷ_0 \\
ŷ_1 \\
ŷ_2 \\
ŷ_3 \\
ŷ_4 \\
ŷ_5 \\
ŷ_6 \\
ŷ_7 \\
ŷ_8 \\
ŷ_9
\end{bmatrix}
$$

while the true label, or the one-hot encoded vector should look like:


$$
y =
\begin{bmatrix}
0 \\
0 \\
0 \\
1 \\
0 \\
0 \\
0 \\
0 \\
0 \\
0 
\end{bmatrix}
$$

Where, $y$ contains a vector with the same feature and dimension as the predicted outcome from the network; indicating the true label, where we can see a single class labeled as 1, while every other number is 0. In our example, we can see that the feature in the vector that is labeled with 1, corresponds to the feature $ŷ_3$ on the vector containing the predicted outcome.

From that, we can establish that the one-hot encoded vector $y$ is a true label for an input indicated as 3; since we start at index 0 from $y_0$, and as we can clearly locate which index in the vector has the label 1, the digit's true label is 3.

As an example, suppose we have the two vectors side by side:

$$
ŷ =
\begin{bmatrix}
0.01 \\
0.00 \\
0.03 \\
0.88 \\
0.00 \\
0.02 \\
0.00 \\
0.02 \\
0.03 \\
0.01
\end{bmatrix}
\qquad \qquad
y =
\begin{bmatrix}
0 \\
0 \\
0 \\
1 \\
0 \\
0 \\
0 \\
0 \\
0 \\
0 
\end{bmatrix}
$$

Observe that the predicted answer $ŷ$, is 88% confident with the answer placed in $ŷ_3$. Compare it with $y$ side by side, we should be able to see that the network was giving a predicted answer $ŷ$, which matches the expected output or true value $y$. 

Now to actually determine the Cross-Entropy Loss for the network's answer:

$$
\mathcal{L}(y,ŷ) = - \sum_{i=0}^9y_i\ln(ŷ_i)
$$

Since every entry for $y_i$ is 0 except for $i = 3$, the result would be 0. For $i = 3$, we get:

$$
\mathcal{L}(y,ŷ) = - y_3\ln(ŷ_3)
$$
$$
\mathcal{L}(y,ŷ) = - (1)\ln(0.88)
$$
$$
\mathcal{L}(y,ŷ) = - \ln(0.88)
$$
$$
\mathcal{L}(y,ŷ) = 0.1278
$$

So now, we have the loss value of $ŷ$. And we can use that to measure and determine how well the network did. Since the network was only 88% confident with its answers, a loss value should be expected. If it was 100% then there would be no loss; that however, isn't viable and suitable for a network. As there is a difference between a program that is able to answer accurately for a concept that is already familiar to it and struggles with new information; and a program that is able to generalize and understand a concept conceptually rather than accuracy, and is able to answer concepts that is slightly unfamiliar. 

### <ins>Backpropagation</ins>

Now that we have a loss value for our network, we can then determine by how right, or how wrong our network may be, based on their predictions. The reason for representing the inaccuracy of our network through numerical means, is to be able to use this value to trace back the network, and determine which parameter is causing this numerical value.

Backpropagation is basically forward propagation, ran backwards. Instead of inputs $x$ being passed through the network, in backpropagation, the loss $L$ is passed back toward the network.

In forward propagation, we started with a flow like:

$$
x \rightarrow Wx + b \rightarrow z \rightarrow ReLU(z) \rightarrow a \rightarrow W_2a + b_2 \rightarrow z_2 \rightarrow ReLU(z_2) \rightarrow a_2 \rightarrow W_3a_2 + b_3 \rightarrow \dots \rightarrow z_n \rightarrow Softmax(z_n) \rightarrow ŷ \rightarrow L
$$

For the backpropagation, it flows the opposite side:

$$
L \rightarrow ŷ \rightarrow Softmax(z_n) \rightarrow z_n \rightarrow W_na_{n-1} + b_n \rightarrow \dots \rightarrow a_2 \rightarrow ReLU(z_2) \rightarrow z_2 \rightarrow W_2a + b_2 \rightarrow a \rightarrow ReLU(z) \rightarrow z \rightarrow Wx + b
$$

Why is backpropagation essential?

- In order to trace which parameter is causing the recorded loss of the network in that specific iteration or runtime, we must pass the information or data currently available to us, which is the loss; then determine which parameters caused such outcome.

One certain mathematical concept should be able to track how a certain variable affects how the results can change. And that is derivatives, or finding the rate of change of this variable with respect to the variable affecting it.

#### <ins>Partial Derivatives</ins>

To understand how we are able to determine which specific parameter is affecting the loss of the network, we must first understand how derivatives work, or how the rate of change can numerically represent the relationship of a certain parameter toward the result or the prediction.

What is the rate of change exactly? 

Suppose we have a function $f(x)$, where:

$$
f(x) = 5x
$$

We know that for each input of x, it is multiplied by 5, starting from $x=1$, then increment $x$ by 1 each time, we can see that the function increases by 5 for each input. 

Why is that? We must first look into what the definition of a derivative is.

Given a continuous function:

$$
y = f(x)
$$

To find the slope:

$$
\frac{\Delta y}{\Delta x} = \frac{f(x + \Delta x) - f(x)}{\Delta x}
$$

Where $f(x + \Delta x) - f(x)$ simply means that, by how much $y$ increases, for each time $x$ moves by a small amount. Since we know that $y =f(x)$ then $f(x + \Delta x)$ would be $y$ when $x$ moves. So, $f(x + \Delta x) - f(x)$ basically says subtract the new $y$ with the old $y$, and that would be the movement in $y$ relative to $x$.

Although there are more modern ways to get the derivatives of a function through a set of rules.

Some of the most common derivative rules are:

1. $$\frac{d}{dx}[c] = 0$$
2. $$\frac{d}{dx}[c \cdot g(x)] = c \cdot \frac{dg}{dx}$$
3. $$\frac{d}{dx}(x^n) = n \cdot x^{n-1}$$
4. $$\frac{d}{dx}[ln(x)] = \frac{1}{x}$$
5. $$\frac{d}{dx}[e^x] = e^x$$

And more, although for our project, these are the only cases we commonly encounter in using.

A partial derivative is basically a derivative of a function, or its rate of change, with respect to a certain variable; while the other variables, are then considered as constant. 

To visualize how it is used, suppose we want to know the rate of change for $L$ with respect to the weights of the first layer $W_{n,m}^1$ - where the superscript indicates which layer of weight it is, while $n$ indicates which neuron, and $m$ for which feature of that neuron this specific weight is.

For an instance that we want to find the rate of change for how $W_{2,24}^1$ affects the final $L$ of the network:

$$
\frac{\partial L}{\partial W_{2,24}^1} = \frac{\partial L}{\partial ŷ} \frac{\partial ŷ}{\partial z_3} \frac{\partial z_3}{\partial a_2} \frac{\partial a_2}{\partial z_2} \frac{\partial z_2}{\partial a_1} \frac{\partial a_1}{\partial z_1} \frac{\partial z_1}{\partial W_{2,24}^1}
$$

Through chain rule, we should be able to determine how a change in $W_{2,24}^1$ could affect the loss $L$ by simply multiplying the rate of change for each variable that connects $L$ down to $W_{2,24}^1$.

Take this partial derivative as an example:

$$
\frac{\partial z_2}{\partial W_{1,1}^2}
$$

We know that $z_2$ came from $z_2 = W^2a_1 + b_2$, so to get the partial derivative of $\frac{\partial z_2}{\partial W_{1,1}^2}$:

$$
\frac{\partial z_2}{\partial W_{1,1}^2} = \frac{\partial}{\partial W_{1,1}^2}[z_2 = W^2a_1 + b_2]
$$

$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad$ so:

$$
\frac{\partial z_2}{\partial W_{1,1}^2} = \frac{\partial z_2}{\partial W_{1,1}^2}[W^2a_1 + b_2]
$$

$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad$ through power rule:

$$
\frac{d}{dx}(x^n) = n \cdot x^{n-1}
$$

$\qquad \qquad \qquad \qquad \qquad \qquad$ since we are finding the derivative with respect to $W_{1,1}^2$:

$$
\frac{\partial z_2}{\partial W_{1,1}^2} = \frac{\partial z_2}{\partial W_{1,1}^2}[(1)(W^2)^{1-1}a_1 + b_2]
$$
$$
\frac{\partial z_2}{\partial W_{1,1}^2} = \frac{\partial z_2}{\partial W_{1,1}^2}[a_1 + b_2]
$$

Since $x^0 = 1$, the result should be $(1)(1)a_1$, now through constant rule:

$$\frac{d}{dx}[c] = 0$$

Since everything aside from $W_{1,1}^2$ is constant.

$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad$ We should get:

$$\frac{\partial z_2}{\partial W_{1,1}^2} = a_1$$

Now we simply apply partial derivatives to each terms, through chain rule; we should be able to get the rate of change of that specific term, to the overall loss.

Basically, we are answering "by how much does this parameter affect the loss?". Through partial derivatives, we were able to answer that exact question.

#### <ins>Gradient Descent</ins>

Now we come to the main question of machine learning and artificial intelligence, how can something "learn"? Or in a broader sense, what is learning holistically?

Think back to how we learn something, we first try to annotate a concept with our own understanding of what it is, and most of the time, it is inaccurate. So what do we do with that inaccuracy? Yes, we correct them. In the first place, our concept of a thing is simply a remodeled version of reality. We see an apple, we categorize it as an apple due to it being red, with a roundish shape, and edible. But in reality, there is a lot more that we can say about that apple, for example, it is merely a clump of atoms being combined altogether, the chemical nature of the inside of an apple, and more. So you can't simply say that the apple you have in your mind is the exact apple you see in reality. It is merely a modeled version of what you see, what's in your mind isn't the reality itself, but a model after it. 

Now we know that learning is a process of relentless iteration between what is correct and incorrect. Recall the concept of Cross-Entropy Loss earlier where we defined the concept of accuracy and inaccuracy in a neural network. Since we have our own concept of "correct" and "incorrect", we should be able to pseudo-replicate "learning". 

Now what is a gradient? Mathematically, it means a combination of partial derivatives of a multivariable function with respect to each of its variables. 

Recall this series of partial derivatives:

$$
\frac{\partial L}{\partial W_{2,24}^1} = \frac{\partial L}{\partial ŷ} \frac{\partial ŷ}{\partial z_3} \frac{\partial z_3}{\partial a_2} \frac{\partial a_2}{\partial z_2} \frac{\partial z_2}{\partial a_1} \frac{\partial a_1}{\partial z_1} \frac{\partial z_1}{\partial W_{n,m}^1}
$$

The gradient should be:

$$
\frac{\partial L}{\partial W_{2,24}^1}
$$

Since it is a combination of partial derivatives starting from the loss, to the weights of the first layer.

Which can also be denoted as:

$$
\nabla L
$$

And since we pay respect to which parameter this combination of rate of change is from, denote the parameter as $\theta$, we should get:

$$
\nabla_{\theta}L
$$

Where we can say that:

$$
\nabla_{\theta}L = \frac{\partial L}{\partial \theta}
$$

is just equally similar, just denoted differently. These are what gradients is, and which we will be using to update the information of the network.

Since we have already established that learning is a relentless process of iteration between "correct" and "incorrect", we must form an equation where it compares both concepts; which we did through [Cross-Entropy Loss](#cross-entropy-loss). And since we have also established how to trace which parameter contributes this certain part of the loss, by how much rate of change can it affect the loss through [Partial Derivatives](#partial-derivatives). We can now use these equations to update our network and make it "learn" mathematically.

Consider this, we have $\theta$ as our parameter, and we have $\nabla_{\theta}L$ as the rate of change towards our loss with respect to parameter $\theta$. What we need is for $\theta$ to be updated and changed by how much it contributes to the loss $L$. But simply doing it directly would be too much, we must also introduce our first hyperparameter for this project.

##### Hyperparameter - $\eta$ The Learning Rate

Since we have all this, the purpose of learning rate is simply to adjust at what rate should the network adjust? If we decided that $\eta = 1$ the network might learn too fast and simply just memorize the correct answers instead of learning how to generalize a concept. And if we decide that $\eta = 0.00000001$, the network might be too slow to learn and could potentially cost a lot of computing power by simply just learning something that could've been done with fewer iterations. So, hyperparameters are simply the parameters we need to adjust ourselves to see which hyperparameter the network performs best with this specific problem. There are more of these that will be introduced later on. 

Now to form the equation of Gradient Descent, where we update parameters based on their contribution towards the loss:

$$
\theta_{new} = \theta_{old} - \eta\nabla_{\theta}L
$$

$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad$ or 

$$
\theta_{new} = \theta_{old} - \eta\frac{\partial L}{\partial \theta}
$$

Whatever notation you want your gradient to be, both works the same way. 

The equation simply translates that, the new parameter $\theta_{new}$ is updated by subtracting $\theta_{old}$ with the gradient $\nabla_{\theta}L$ multiplied with the learning rate $\eta$.

Why subtraction? Suppose we have a resulting gradient of $\nabla_{\theta}L = 4$. And we have a learning rate of $\eta = 0.01$, calculating the equation where our parameter $\theta = 0.45$.

Observe:

$$
\theta_{new} = \theta_{old} - \eta\nabla_{\theta}L
$$
$$
\theta_{new} = (0.45) - 0.01(4)
$$
$$
\theta_{new} = (0.45) - 0.04
$$
$$
\theta_{new} = 0.41
$$

Now we have a new value or the updated value of the parameter $\theta = 0.41$. A straightforward interpretation for this calculation would be that the old parameter is affecting the loss positively, meaning the parameter is bigger than intended. So, as a result, the network adjusts this specific parameter to be adjusted downward, hence the subtraction.

Now this works for when a parameter is bigger, but what if it is smaller? Here lies the beauty of this equation, if the weights were affecting the loss negatively, basically saying that the weights of that neuron is simply smaller than expected; the resulting gradient would be negative.

Suppose we have $\nabla_{\theta}L = -4$ instead:

$$
\theta_{new} = \theta_{old} - \eta\nabla_{\theta}L
$$
$$
\theta_{new} = (0.45) - 0.01(-4)
$$
$$
\theta_{new} = (0.45) - (-0.04)
$$
$$
\theta_{new} = (0.45) + (0.04)
$$
$$
\theta_{new} = 0.49
$$

Now the parameter's value is increased instead, which is committed to our interpretation earlier, where the parameter is affecting the loss negatively, therefore the parameter is smaller than expected; as such, the network must adjust this parameter to increase to reduce the loss.

### <ins>The Entire Network</ins>

Now that we have established everything we need for the neural networks to be formed as a whole. The only thing left would be to assemble it. 

The entire process is simply just forward propagation, where we propagate the information and data of the inputs, then we calculate the loss, do backpropagation to trace which parameters is affecting the loss and by how much; we then use that calculated loss and find the gradients of each parameters, then finally perform gradient descent to each parameter and update it per iteration.

Notice that "per iteration" is mentioned, and if you recall, we also mentioned that there are more hyperparameters to be discussed. As such, we will be discussing the second hyperparameter to be introduced.

#### <ins>Hyperparameter: Epoch</ins>

Now the network can learn and adjust its parameters in one runtime, but is one runtime enough for a network to learn how to generalize a concept? As such, we introduce **epochs**. Where we will let the network run for several iterations and update itself relative to the inputs it receives. 

To understand, in our MNIST Handwritten Digits MLP (Multilayer Perceptron), we will be using 60,000 worth of sample images for training the network. The network will be learning 60,000 images in one runtime. For reference, one image is an input of 28 by 28 pixels, with our architecture; we flatten this into a 784 feature vector. So the network sees an image, adjust the parameters based on this image and its labels, then another image goes in, and performs the same process for each images; which, will be done for each of the 60,000 sample images we will be using to train our network. So what is an epoch? An epoch is basically by how many iterations should the network run. We have established that the network will be learning a total of 60,000 images for our project, this will be considered as one iteration; so if we say we will be running the network for 5 Epochs, then it would be repeating 60,000 images worth of training 5 times.

Observe how this usually goes:

At first epoch:

$$
60,000 \rightarrow MLP \rightarrow 60,000 \times MLP_{total(\theta_{new})}
$$

So in just first epoch, the network is already doing 60,000 parameter updates to the total parameter of a network.

For reference, since we have a $784 \rightarrow 128 \rightarrow 64 \rightarrow 10$ architecture for our MLP (Multilayer Perceptron). We should have a total of $(128 \times 784) + (64 \times 128) + (10 \times 64)$ weights in total for the two hidden layers and the output layer. Then also add $128 + 64 + 10$ bias in total, we should be getting a total of $109,386$ maximum parameters that can be updated in one image; notice that maximum is mentioned, since there are some neurons that could've been inactive with that input, so it is not guaranteed that all parameters will be updated. And since we have 60,000 images to train the network with, it would be $60,000 \times 109,386$. And since we will be training it with 5 Epochs, the network is updating at $5 \times (60,000 \times 109,386)$.

So at second epoch, we should be getting:

$$
60,000 \rightarrow MLP \rightarrow 60,000 \times MLP_{total(\theta_{new})} + {}^{1^{st}}Epoch_{updates}
$$

So for 2nd epoch we should be getting:

$$
120,000 \times MLP_{total(\theta_{new})}
$$

and so on...

#### Accuracy

Now earlier, we calculated inaccuracies of the network to trace which parameter is contributing to the loss. Now we calculate the accuracy of the network to determine how well it performs with sample images it hasn't been trained before. 

In this project, we used 60,000 images to be used for training the network. Another 10,000 sample images will be used to test it; and this 10,000 images of handwritten digits is uniquely different than the trained 60,000 images. These sample images came from MNIST Handwritten Digits Dataset.

Now to calculate accuracy, the approach is pretty straightforward.

Instead of training the network, we only need it to predict or answer a digit from the image that it currently sees. So backpropagation and parameter update is unnecessary in this case. Instead, we train the network first with 60,000 images; save or store the updated or trained weights and biases into datasets, use that dataset to be the fixed weights and biases of a network that only performs forward propagation and gives a prediction or answer based on the input.

In our code `neural-networks/evaluating_model.py`, it looks like this:

```
from model_io import load_model
from training import predict
from functions import image_to_vector

input = image_to_vector("images/sample_image_no1.jpeg")

M, b, M2, b2, OL, b3 = load_model("model3.2")

pred, y = predict(M, b, input, M2, b2, OL, b3)
print(f"Prediction: {pred}")
print(f"Probabilities: {y}")
```

We get the accuracy through the formula:

$$
Accuracy = \frac{correct \quad predictions}{total \quad number \quad of \quad images} \times 100 \%
$$

#### <ins>Convergence</ins>

Since we mentioned epoch as one of our hyperparameters, we might assume that more training or iterations would give us better results. In fact, this is completely inaccurate; there is a concept in machine learning called **overfitting** where the network performs worse with examples that it haven't seen before. Why is that? when you overtrain a network, the network simply just adjusts its parameters to only recognize or memorize the materials it has been trained on, which results to a network that isn't able to perform relatively well with newer examples. 

As such, when we try to train the network with high values of epochs such as: 500 Epochs, 700 Epochs, or even 1000 Epochs. A possibility of overfitting should be expected. But before that, there is an area where the network simply just reaches its limitations. This is called **convergence** where the network's performance steadily stabilizes at one point for several epochs.

Take this graph for example:

![200 Epoch vs Accuracy](graphs/Epoch_vs_Accuracy_20_to_200.png)


After reaching a certain epoch, the network's performance converged. And in theory, after forcing more epochs into the network; once convergence has already occurred, the network may be approaching overfitting afterwards.

## Chapter III

## Computational Analysis and Research Findings

### <ins>Optimization Algorithms</ins>

Notice earlier where we established that the network processes 60,000 sample images for training. There are several ways to do the processing with a few architectural tweaks.

These are called **Optimization Algorithms**, where the network is optimized to perform relatively well or perform in a specific manner. These are used when you want your network to perform better and generalize highly complex systems or concepts. Some algorithms also optimizes the network for learning speed, or steadier or much stable performance. 

So far we have established in our network that it processes 60,000 sample images, and reads each image one after another. And we will be introducing that baseline architecture as our first optimizer in this project.

#### <ins>Stochastic Gradient Descent</ins>

Now to introduce our first optimizer, built by defining mathematical concepts step by step; the Stochastic Gradient Descent or SGD best describes a network where it processes each input one by one until the entire dataset has been fully processed. The same as what we have established earlier, where our network uses 60,000 sample images for training; but the network only processes one image at a time. 

In our implementation, the process looks like this:

From [commit `c60594d`](https://github.com/Fitzschh/Neural-Networks/commits/c60594d) in `main.py`
```
from functions import image_to_vector, label_to_vector
from training import train, predict
from inputs import M, b, M2, b2, OL, b3, n, t2

file = open("images/t10k-images-idx3-ubyte", "rb")
data = file.read(16)

file2 = open("images/t10k-labels-idx1-ubyte", "rb")
data = file2.read(8)


images = []
labels = []
#Read images and labels
for i in range(100):
    image = file.read(784)
    label = file2.read(1)

    images.append(image)
    labels.append(label[0])

#Training
for epoch in range(10):

    for i in range(len(images)):

        target = label_to_vector(labels[i])
        print(target)
        pixels = list(images[i])
        inputs = []
                
        for pixel in pixels:
            inputs.append(pixel / 255)

        M, b, M2, b2, OL, b3 = train(M, b, inputs, M2, b2, OL, b3, target, labels[i], n, 1)

#Prediction Only
for i in range(10):
    image = file.read(784)
    label = file2.read(1)

    label = label[0]
    target = label_to_vector(label)
    print(f"Actual label: {label}")
    pixels = list(image)

    inputs = []

    for pixel in pixels:
        inputs.append(pixel / 255)

    predict(M, b, inputs, M2, b2, OL, b3)
```

We can see that this architecture uses `for i in range()` - which is consistent with our definition of the stochastic gradient descent in which it processes each image one by one until every sample images has been successfully processed by the network.

#### <ins>Mini-Batch Gradient Descent</ins>

Now we arrive into one of the fundamental optimizer when it comes to efficient training and effective learning with our network. It is called the Mini-Batch Gradient Descent. Where it splits the entire dataset into smaller pieces or batches and trains each of them one after another. 

In comparison to Stochastic Gradient Descent where the network processes each image of the dataset one by one until none is left. Mini-Batch Gradient Descent instead, creates small batches out of the 60,000 images we are using to train our network. Now we introduce another one of the hyperparameters along with the learning rate $\eta$ and the Epoch count. 

##### <ins>Hyperparameter</ins> - <ins>Batch Size</ins>

Suppose we have a batch size of 32, what happens next is that the original 60,000 sample images will be divided with 32 images per batch. 

Therefore, we get:

$$
\text{total batches} = \frac{N}{B}
$$

Where $N$ is the total number of images in the dataset, while $B$ is the batch size:

$$
\text{total batches} = \frac{60,000}{32}
$$
$$
\text{total batches} = 1,875
$$

So we should have a total of 1,875 batches serving as an input to the network instead of 60,000 individual inputs.

Although there still is a problem though. Inside each of those batches, there is still 32 individual images to be processed, so in total; the network still processes 60,000 images in total. What actually changed? What we will be changing is the parameter updates. 

In Stochastic Gradient Descent, we update each parameter for each image individually, supposing we have around 80,000 to 90,000 parameter updates for a single image; and we have 32 images being processed, the result would be 2,560,000 to 2,880,000 parameter updates in just 32 images. That takes a lot of computing power to calculate millions of calculations and updating them one by one. Especially in our time where efficiency is sought after, this is just a very painful and long process for training a network to learn, when our biological brain can do the same thing instantaneously. 

So in order to make the calculations more efficient, instead of updating each individual parameters with each of their individual gradients per images. The network instead makes an average of the gradients and then use that average to update each parameter. As a result, instead of millions of parameter updates, it comes down to 80,000 to 90,000 of averaged gradients to be updated to each parameter in one batch.

So the main formula is simply:

$$
ḡ = \frac{\sum_{i=1}^Bg_i}{B}
$$

Where the batch size is represented as $B$, indicating how many images is inside a single batch. While $g$ indicates which gradient it is and at which index $i$. 

So you can also denote the gradient as:

$$
ḡ{\theta}_i = \nabla L
$$

$\qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad \qquad$ or 

$$
ḡ{\theta}_i = \frac{\partial L}{\partial \theta}
$$

Now we can get averaged gradients for each parameters in a single batch; as an example, if we have a batch size of 32 images in a single batch, it means the gradient of a parameter is averaged into one gradient, which will be used to update that specific parameter for all 32 images through gradient descent. So instead of 32 individual calculation for parameter updates, we get one calculation update for all 32 images.

For reference,

On [commit `92d497c`](https://github.com/Fitzschh/Neural-Networks/commits/92d497c) in `experiment.py`.

```
from functions import image_to_vector, label_to_vector
from training import train, predict, batch_gradient, batch_descent
from inputs import M, b, M2, b2, OL, b3, n, t2
import matplotlib.pyplot as plt
import time
import random

random.seed(42)

file = open("images/train-images-idx3-ubyte", "rb")
data = file.read(16)

file2 = open("images/train-labels-idx1-ubyte", "rb")
data2 = file2.read(8)

file3 = open("images/t10k-images-idx3-ubyte", "rb")
data3 = file3.read(16)

file4 = open("images/t10k-labels-idx1-ubyte", "rb")
data4 = file4.read(8)

images = []
labels = []
epochs = []
avg_loss = []
accuracy_list = []
training_times = []

training_images = 1000
batch_size = 32

for j in range(training_images):
    image = file.read(784)
    label = file2.read(1)

    images.append(image)
    labels.append(label[0])


n = 0.01

training_start = time.perf_counter()

for epoch in range(10):

    total_loss = 0

    #Shuffling images and labels
    indices = list(range(len(images)))

    random.shuffle(indices)

    for start in range(0, len(images), batch_size):

        batch_indices = indices[start:start + batch_size]

        W_gradient_list = []
        b_gradient_list = []
        W2_gradient_list = []
        b2_gradient_list = []
        OL_gradient_list = []
        b3_gradient_list = []

        for i in batch_indices:

            target = label_to_vector(labels[i])
            #print(target)
            pixels = list(images[i])
            inputs = []
                    
            for pixel in pixels:
                inputs.append(pixel / 255)

            dLdW, dLdb, dLdW2, dLdb2, dLdOL, dLdb3, loss = batch_gradient(M, b, M2, b2, OL, b3, inputs, labels[i], target, 1)
            total_loss += loss
            W_gradient_list.append(dLdW)
            b_gradient_list.append(dLdb)
            W2_gradient_list.append(dLdW2)
            b2_gradient_list.append(dLdb2)
            OL_gradient_list.append(dLdOL)
            b3_gradient_list.append(dLdb3)

        #Averaging the gradients of W
        avg_gradient_W = []

        for row in range(128):

            avg_row = []

            for col in range(784):

                gradient_sum = 0

                for g in W_gradient_list:
                    gradient_sum += g[row][col]

                average = gradient_sum / len(W_gradient_list)

                avg_row.append(average)

            avg_gradient_W.append(avg_row)

        #Averaging the gradients of b
        avg_gradient_b = [sum(g[i] for g in b_gradient_list) / len(b_gradient_list) for i in range(128)]

        avg_gradient_W2 = []

        for row in range(64):

            avg_row = []

            for col in range(128):

                gradient_sum = 0

                for g in W2_gradient_list:
                    gradient_sum += g[row][col]

                average = gradient_sum / len(W2_gradient_list)

                avg_row.append(average)

            avg_gradient_W2.append(avg_row)

        avg_gradient_b2 = [sum(g[i] for g in b2_gradient_list) / len(b2_gradient_list) for i in range(64)]

        avg_gradient_OL = []

        for row in range(10):
            
            avg_row = []

            for col in range(64):

                gradient_sum = 0

                for g in OL_gradient_list:
                    gradient_sum += g[row][col]

                average = gradient_sum / len(OL_gradient_list)

                avg_row.append(average)

            avg_gradient_OL.append(avg_row)

        avg_gradient_b3 = [sum(g[i] for g in b3_gradient_list) / len(b3_gradient_list) for i in range(10)]

        #Updating weights and biases
        M, b, M2, b2, OL, b3 = batch_descent(M, b, M2, b2, OL, b3, avg_gradient_W, avg_gradient_b, avg_gradient_W2, avg_gradient_b2, avg_gradient_OL, avg_gradient_b3, n)

    n = n * 0.95

    average_loss = total_loss / len(images)

    print(f"Epoch {epoch + 1} --- Average Loss: {average_loss}")
    avg_loss.append(average_loss)
    epochs.append(epoch + 1)

training_time = time.perf_counter() - training_start
training_times.append(training_time)

print(f"Training time for {training_images} images: {training_time:.2f} seconds")

correct_pred = []
#Prediction Only
num_of_images = 10000

file3.seek(16)
file4.seek(8)

for i in range(num_of_images):
    image = file3.read(784)
    label = file4.read(1)

    label = label[0]
    target = label_to_vector(label)
    #print(f"Actual label: {label}")
    pixels = list(image)

    inputs = []

    for pixel in pixels:
        inputs.append(pixel / 255)

    p = predict(M, b, inputs, M2, b2, OL, b3)
    if p == label:
        correct_pred.append(1)

accuracy = (sum(correct_pred) / num_of_images) * 100
accuracy_list.append(accuracy)
print(f"Accuracy: {accuracy}%")
```

Now, instead of updating each parameter image by image; the network can update multiple images at once and enhance the network's capability to generalize a concept rather than memorize it.

A subtle note for Stochastic Gradient Descent, is that it can be categorized as a Mini-Batch Gradient Descent; only with a batch size of 1.

#### <ins>SGD with Momentum</ins>

Now we introduce another optimizer, which is; directly related to the earlier optimizer we have established earlier. In Stochastic Gradient Descent or Mini-Batch Gradient Descent, the parameter updates heavily relies with the existing gradient for each parameter. Basically, it doesn't give regard to what was updated earlier, and by how much it was updated.

Now instead of blindly updating the network with the current gradients available; the network learns how to adjust the parameters based on the previous update in parameter and with the current gradient. 

With plain SGD, it only updates using only the current gradient:

$$
\theta_{new} = \theta_{old} - \eta g_i
$$

or with Mini-Batch Gradient Descent:

$$
\theta_{new} = \theta_{old} - \etaḡ
$$

If the gradient is:

$$
ḡ = 0.4
$$

then Stochastic Gradient Descent or Mini-Batch Gradient Descent moves in the negative direction:

$$
\theta_{t+1} = \theta_{t} - \eta(0.4)
$$

If the next batch gives:

$$
ḡ_{t+1} = -0.3
$$

It immediately moves or changes to a different direction:

$$
\theta_{t+2} = \theta_{t+1} - \eta(-0.3)
$$

So the update direction can flip back and forth from batch to batch.

This is where Momentum is essential.

Momentum introduces a new variable, which is $v_t$. You can think of $v_t$ as a running velocity. So, instead of moving according to the current gradient only. The network learns to move according to the current gradient, but also keep some of the previous motion. This introduces a very crucial concept in our network; a memory, although not the same "context memory" that we see in LLMs. 

That gives us the equation:

$$
v_t = \beta v_{t - 1} + g_t
$$

$\qquad \qquad \qquad \qquad$ Then the parameter update becomes:

$$
\theta_{t+1} = \theta_t - \eta v_t
$$

$\qquad \qquad \qquad \qquad$ The key term is:

$$
\beta v_{t-1}
$$

$\qquad \qquad \qquad \qquad$ That is the memory.

Suppose we have $\beta = 0.9$.

Then:

$$
v_t = 0.9v_{t-1} + g_t
$$

That can be interpreted as keep 90% of the previous velocity, then add the new gradient.

Now let's see what happens when the gradients keep agreeing.

Suppose:

$$
g_1 = 1
$$

$\qquad \qquad \qquad \qquad$ and initially:

$$
v_0 = 0
$$

Then:

$$
v_1 = 0.9(0) + 1
$$

$\qquad \qquad \qquad \qquad$ so:

$$
v_1 = 1
$$

Now proceed with the next gradient:

$$
g_2 = 1.5

Then:

$$
v_2 = 0.9(1) + 1 \\
v_2 = 1.9
$$

We then get a new increase in velocity on the same direction, which is on the positive side.

Now suppose we go further with $g_3 = 1$.

Then:

$$
v_3 = 0.9(1.9) + 1 \\
v_3 = 2.71
$$

and so on...

Notice what is happening, the gradient itself is always only $1$. But Momentum builds $1, 1.9, 2.71, 3.439, \dots$

So repeated agreement causes velocity to accumulate, that is why Momentum can move faster in a direction that keeps reinforced. 

Now compare that with alternating gradients:

$$
+1, -1, +1, -1, \dots
$$

Start with:

$$
v_0 = 0
$$

First:

$$
v_1 = 1
$$

Second:

$$
v_2 = 0.9(1) - 1 \\
v_2 = -0.1
$$

Third:

$$
v_3 = 0.9(-0.1) +1 \\
v_3 = 0.91
$$

Fourth:

$$
v_4 = 0.9(0.91) - 1 \\
v_4 = -0.181
$$

So instead of velocity growing:

$$
1, 1.9, 2.71, \dots
$$

it keeps getting knocked back:

$$
1, -0.1, 0.91, -0.181, \dots
$$

That is the mechanism behind the smoothing effect. If a gradient component keeps switching sign, Momentum suppresses it. If a gradient component keeps pointing the same way, Momentum strengthens it.

This is why we often summarize Momentum as doing two things:

$$
\text{accelerate consistent directions}
$$

$\qquad \qquad \qquad \qquad$ and

$$
\text{dampen oscillating directions}
$$

Now we can derive why this happens:

Start with:

$$
v_t  \beta v_{t-1} + g_t
$$

While:

$$
v_{t-1} = \beta v_{t-2} + g_{t-1}
$$

Substitute:

$$
v_t = \beta(\beta v_{t-2} + g_{t-1}) + g_t
$$

Expand:

$$
v_t = \beta^2(v_{t-2}) + \beta g_{t-1}) + g_t
$$

Now expand again:

$$
v_{t-2} = \beta v_{t-3} + g_{t-2}
$$

$\qquad \qquad \qquad \qquad$ so,

$$
v_t = \beta^3 v_{t-3} + \beta^2 g_{t-2} + \beta g_{t-1} + g_t
$$

Continuing this process and assuming that:

$$
v_0 = 0
$$

$\qquad \qquad$ you eventually get:

$$
v_t = g_t + \beta g_{t-1} + \beta^2 g_{t-2} + \beta^3 g_{t-3} + \dots
$$

This equation reveals what Momentum really is. It is not storing "the previous gradient". It stores a weighted history of many previous gradients.

The newest gradient gets weight:

$$
1
$$

The previous one gets:

$$
\beta
$$

The one before that gets:

$$
\beta^2
$$

Then:

$$
\beta^3
$$

and so on...

For:

$$
\beta = 0.9
$$

$\qquad \qquad \qquad \qquad$ those weights are:

$$
1, 0.9, 0.81, 0.729, ...
$$

So older gradients still matter, but their influence fades. That is what gives Momentum memory.

Now connect this to the instability observed.

Suppose that:

$$
\beta = 0.9
$$

and initially kept:

$$
\eta \approx 0.1
$$

If the gradients stay roughly constant:

$$
g_t = g
$$

$\qquad \qquad \qquad \qquad$ then:

$$
v_t
$$

approaches the geometric series:

$$
g + \beta g + \beta^2 g + ...
$$

Factor out g:

$$
v_t \approx g(1 + \beta + \beta^2 + \dots)
$$

For:

|\beta| < 1

$\qquad \qquad \qquad \qquad$ the geometric series sums to:

$$
\frac{1}{1 - \beta}
$$

For:

$$
\beta = 0.9
$$

that becomes:

$$
v_t \approx \frac{g}{0.1} = 10g
$$

So your update becomes:

$$
\theta_{t+1} = \theta_t - \eta(10g)
$$

If:

$$
\eta = 0.1
$$

$\qquad \qquad \qquad \qquad$ then:

$$
\theta_{t+1} = \theta_t - 1.0g
$$

Compare that to plain SGD:

$$
\theta_{t+1} = \theta_t - 0.1g
$$

So the Momentum version could become roughly ten times more aggressive under sustained gradients.

That is exactly why the old learning rate caused exploding logits and overflow.

Once you reduced the learning rate to around:

$$
0.01,
$$

then:

$$
0.01(10g) = 0.1g
$$

Now the effective step scale becomes much closer to the old SGD.

This is the clean theoretical explanation for what you observed experimentally. And that also explains why $\beta$ and $\eta$ cannot really be tuned independently.

A larger:

$$
\beta
$$

means longer memory and potentially larger accumulated velocity. So the learning rate has to reflect that.

Now to prove how $v_t \approx \frac{1}{1 - \beta}$ formed using **Maclaurin Series**.

We start with:

$$
S = 1 + \beta + \beta^2 + \beta^3 + \dots
$$

since we have:

$$
v_t = g_t + \beta g_{t-1} + \beta^2 g_{t-2} + \beta^3 g_{t-3} + \dots
$$

Suppose $g_t$ is constant:

$$
g_t \approx g
$$

$\qquad \qquad \qquad \qquad$ so,

$$
v_t = g + \beta g + \beta^2 g + \beta^3 g + \dots
$$

$\qquad \qquad \qquad \qquad$ then:

$$
v_t = g(1 + \beta + \beta^2 + \beta^3 + \dots)
$$

So:

$$
S = 1 + \beta + \beta^2 + \beta^3 + \dots
$$

Multiply with $\beta$:

$$
S\beta = \beta + \beta^2 + \beta^3 + \beta^4 + \dots
$$

$\qquad \qquad \qquad \qquad$ then:

$$
S - \beta S
$$
$$
S = 1 + \beta + \beta^2 + \beta^3 + \dots
$$
$$
\beta S = \beta + \beta^2 + \beta^3 + \dots 
$$
$$
S - \beta S = 1 \Rightarrow S(1 - \beta) = 1
$$

So:

$$
S = \frac{1}{1 - \beta} \qquad \qquad \qquad \qquad \text{if} |\beta| < 1
$$

Since:

$$
v_t = g(1 + \beta + \beta^2 + \beta^3 + \dots)
$$
$$
v_t g(S) \\
$$
$$
v_t = g(\frac{1}{1 - \beta})
$$
$$
v_t = \frac{g}{1 - \beta}
$$

So for $\beta = 0.9$:

$$
v_t = \frac{g}{1 - 0.9} \Rightarrow v_t = \frac{g}{0.1}
$$
$$
v_t = 10(\frac{g}{0.1})
$$
$$
v_t = 10g
$$

Using Maclaurin Series:

Consider the function:

$$
f(x) = \frac{1}{1 - x}. \qquad \qquad \qquad \qquad \text{where } x = 0
$$

General form:

$$
f(x) = f(0) + f'(0)x + \frac{f''(0)}{2!}x^2 + \frac{f'''(0)}{3!}x^3 + \cdots
$$
Let:
$$
f(x) = (1 - x)^{-1}
$$
$$
f(0) = 1
$$
$$
f'(x) = (1 - x)^{-2}
$$
$$
f'(0) = 1
$$
$$
f''(x) = 2(1 - x)^{-3}
$$
$$
f''(0) = 2
$$

Since the Maclauring coefficient is:

$$
\frac{f''(0)}{2!} = \frac{2}{2} = 1
$$

$\qquad \qquad \qquad \qquad$ as such,

f''(0) = 2

Then continue with $f'''(x)$:

$$
f'''(x) = 6(1 - x)^{-4}
$$
$$
f'''(0) = 6
$$

$\qquad \qquad \qquad \qquad$ and:

$$
\frac{f'''(0)}{3!} = \frac{6}{6} = 1
$$

Hence,

$$
\frac{1}{1 - x} = 1 + x + x^2 + x^3 + \cdots
$$

Substitute:

$$
x = \beta
$$

then:

$$
\frac{1}{1 - \beta} = 1 + \beta + \beta^2 + \beta^3 + \cdots
$$

As such we are able to prove the equation through Maclaurin series. 

Note that:

$$
\Rightarrow \text{Different directions in the loss landscape can have very different curvature.}
$$

That sounds abstract, so start with one dimension.

Suppose the loss near some regions looks like:

$$
L(\theta) = \frac{1}{2}a\theta^2
$$

Then its gradients is:

$$
\frac{\partial L}{\partial \theta} = a\theta
$$

The constant $a$ controls how sharply the curve bends.

If:

$$
a = 1
$$

then:

$$
L(\theta) = \frac{1}{2}\theta^2
$$

If:

$$
a = 100
$$

then:

$$
L(\theta) = 50\theta^2
$$

The second one is much steeper.

At the same parameter value, say:

$$
\theta = 1
$$

the gradients are:

$$
g = 1
$$

for the first curve.

but:

$$
g = 100
$$

for the second.

So even though the parameter displacement is the same, the gradient scale is completely different.

$\qquad \qquad$ That is what curvature does.

For a quadratic function:

$$
L(\theta) = \frac{1}{2}a\theta^2
$$

$\qquad \qquad$ the second derivative is:

$$
\frac{d^2 L}{d\theta^2} = a
$$

The second derivative measures curvature.

So:

$$
\text{larger } a \Rightarrow \text{higher curvature}
$$

and therefore, at the same displacement:

$$
\text{large curvature} \Rightarrow \text{larger gradient}
$$

Now move to two dimensions:

$\qquad \qquad$ Suppose:

$$
L(\theta_1, \theta_2) = \frac{1}{2}(100 \theta_1^2 + \theta_2^2)
$$

then:

$$
\frac{\partial L}{partial \theta_1} = 100 \theta_1 \quad \text{   and   } \quad \frac{\partial L}{\partial \theta_2} = \theta^2 
$$

So the gradient vector is:

$$
\nabla L = \begin{bmatrix} 
100\theta_1 \\
\theta_2 
\end{bmatrix}
$$

Now suppose:

$$
\theta_1 = 1, \qquad \qquad \theta_2 = 1.
$$

then:

$$
\nabla L = \begin{bmatrix} 
100 \\
1 
\end{bmatrix}
$$

Notice the problem.

$\qquad \quad$ One direction naturally produces gradients about:

$$
100 \times
$$

$\qquad \quad$ larger than the other.

But plain SGD uses one global learning rate:

$$
\eta
$$

So:

$$
\theta_{1,t+1} = \theta_{1,t} - \eta(100)
$$

and:

$$
\theta_{2,{t+1} = \theta_{2,t} - \eta(1)}
$$

If you choose $\eta = 0.01$, then the first update is $-1$, while the second is only $-0.01$.

So basically,

$$
\text{The steep direction moves enormously.}
$$

$\qquad \qquad \qquad \qquad$ while

$$
\text{The shallow direction barely moves.}
$$

If you choose a large learning rate so that the shallow direction moves faster, the steep direction may explode.

If you choose a small learning rate so that the steep direction stays safe, the shallow direction becomes painfully slow.

That is the core problem:

$$
\Rightarrow \text{One learning rate has to serve directions with very different gradient scales.}
$$

To see the implementation in code.

Observe in `adam_implementation.py` on [commit `80de08a`](https://github.com/Fitzschh/Neural-Networks/commits/80de08a)

Where we initialized the vectors like $v_t = 0$ initially:

```
m_M = np.zeros_like(M)
m_b = np.zeros_like(b)
m_M2 = np.zeros_like(M2)    
m_b2 = np.zeros_like(b2)
m_OL = np.zeros_like(OL)
m_b3 = np.zeros_like(b3)
```

and the updated gradient descent relative to Momentum.

```
  #Actual SGD with momentum mathematics

        m_M = beta1 * m_M + dLdM
        m_b = beta1 * m_b + dLdb
        m_M2 = beta1 * m_M2 + dLdM2
        m_b2 = beta1 * m_b2 + dLdb2
        m_OL = beta1 * m_OL + dLdOL
        m_b3 = beta1 * m_b3 + dLdb3

        M = M - n * m_M
        b = b - n * m_b
        M2 = M2 - n * m_M2
        b2 = b2 - n * m_b2
        OL = OL - n * m_OL
        b3 = b3 - n * m_b3
```

After implementing this optimizer algorithm, the network's overall performance was able to show better stability as it approaches convergence.

![Momentum Graph](graphs/SGD+Momentum_Accuracy_vs_Epoch_20_to_200_Epochs.png)

As expected, the network is now more stable as we have established momentum to be able to effectively trace which direction does it go despite the changes. Compared with plain Stochastic Gradient Descent where changes of the same scale or nearly the same scale would just cancel each other out, which causes volatile movement in performance. 

#### <ins>Root Mean Square Propagation</ins>

Now we move to another optimizer algorithm called **Root Mean Square Propagation** commonly known as **RMSProp**. What we have established so far is that plain SGD or Stochastic Gradient Descent doesn't give regards to which parameter was adjusted earlier and by how much was it adjusted with. Then we introduced Momentum prior to this, which introduced memory based updating. So instead of blindly updating the network based only with current gradients, the network now accounts for how much has the network changed before updating it with current gradients.

We now know which direction each updates happens, when the changes keeps on agreeing on the same direction, it gets progressively fast, while changes that keeps on disagreeing with each other, gets progressively slow, like a tug of war between two directions; hence why it was called Momentum. 

But what of its magnitude? we know that it moves in this direction. But not by how much did it actually move in that instant. Which is why RMSProp is introduced. This is what answers the problem that one learning rate has to serve directions with very different gradient scales.

This is where RMSProp is useful.

$$
\Rightarrow\text{What if each parameter could effectively have its own adaptive step size?}
$$

Suppose one parameter consistently has huge gradients:

$$
10, 12, 9, 11, \dots
$$

$\qquad \qquad$ while another consistently has small gradients:

$$
0.1, 0.2, 0.1, 0.15, \dots
$$

RMSProp keeps a memory of squared gradients:

$$
v_t = \beta v_{t-1} + (1 - \beta)g_t^2
$$

Why square them?

Because we want to measure:

$$
\text{magnitude}
$$

$\qquad \qquad$ not direction.

If:

$$
g = +10
$$

$\qquad \qquad$ then:

$$
g^2 = 100
$$

If:

$$
g = -10
$$

$\qquad \qquad$ then:

$$
g^2 = 100
$$

So both large positive and large negative gradients contribute equally to the estimate of the scale. 

Then RMSProp divides the current gradient by approximately:

$$
\sqrt{v_t}
$$

The update becomes:

$$
\theta_{t+1} = \theta_t - \eta\frac{g_t}{\sqrt{v_t} + \epsilon}
$$

Now imagine the typical gradient magnitude is about:

$$
10
$$

Then:

$$
v_t \approx 100
$$

$\qquad \qquad$ so:

Then:

$$
\frac{g_t}{\sqrt{v_t}} = \frac{10}{10} = 1
$$

But suppose another parameter usually has gradients:

$$
0.1
$$

Then:

$$
v_t \approx 0.01 
$$

So:

$$
\sqrt{v_t} \approx 0.1
$$


Then:

$$
\frac{0.1}{0.1} = 1 
$$

The key idea is:

The raw gradients differed by a factor of 100. 

But after normalization, their effective update scales can become much more comparable.

So RMSProp is essentially trying to say:

$$
\text{large-gradient directions} \Rightarrow \text{smaller effective step}
$$

$\qquad \qquad \qquad$ and:

$$
\text{small-gradient directions} \Rightarrow \text{relatively larger different step}
$$

Notice there exists $\epsilon$ in the equation, what it basically does is prevent the equation to fall unto an undefined trap, which is dividing by zero. So $\epsilon$ is basically a very small number added to the result of $\sqrt{v_t}$ to prevent dividing by zero. The value itself is so small it is deemed insignificant to the actual calculated value. 

That is why RMSProp is called an adaptive learning-rate method.

The global $\eta$ still exists, but every parameter gets scaled differently by its own:

$$
\sqrt{v_t}
$$

That is why Adam`(which will be introduced later on)` has both:

$$
m_t
$$

$\qquad \qquad \qquad$ and:

$$
v_t
$$

On [commit `179bf9b`](https://github.com/Fitzschh/Neural-Networks/commits/179bf9b) at `RMSProp_implementation.py`

Where it is initialized as:

```
v_M = np.zeros_like(M)
v_b = np.zeros_like(b)
v_M2 = np.zeros_like(M2)
v_b2 = np.zeros_like(b2)
v_OL = np.zeros_like(OL)
v_b3 = np.zeros_like(b3)
```

then the parameter update becomes:

```

        v_M = beta1 * v_M + (1 - beta1) * (dLdM ** 2)
        v_b = beta1 * v_b + (1 - beta1) * (dLdb ** 2)
        v_M2 = beta1 * v_M2 + (1 - beta1) * (dLdM2 ** 2)
        v_b2 = beta1 * v_b2 + (1 - beta1) * (dLdb2 ** 2)
        v_OL = beta1 * v_OL + (1 - beta1) * (dLdOL ** 2)
        v_b3 = beta1 * v_b3 + (1 - beta1) * (dLdb3 ** 2)

        M = M - n * m_M
        b = b - n * m_b
        M2 = M2 - n * m_M2
        b2 = b2 - n * m_b2
        OL = OL - n * m_OL
        b3 = b3 - n * m_b3

    # Learning-rate decay
    n = n * 0.985

```

Based on:

$$
v_t = \beta v_{t-1} + (1 - \beta)g_t^2
$$

After implementing this optimizer, the network was able to converge much earlier although; it is quite noisy and volatile. 

![RMSProp Graph](graphs/RMSProp_Accuracy_vs_Epoch_20_to_200.png)

Now we have successfully implemented an algorithm that tracks the change on the network by magnitude. Momentum tracks direction, RMSProp tracks magnitude. 

#### <ins>Adam Optimizer</ins>

As for this project's last optimizer algorithm, we introduce **Adam Optimizer**, where it basically stands for **Adaptive Moment Estimation**. Notice earlier, we mentioned that Adam has both $m_t$ and $v_t$, now we will tackle why this optimizer has both.

So basically, Adam is an optimizer with a combination of both first-moment memory and the second moment memory with bias correction.

But there is an important correction to keep in mind, Adam does not literally use your classical Momentum recurrence. Adam uses an exponential moving average of the gradients.

Start with the gradient at optimization step $t$:

$$
g_t
$$

Adam creates two memories.

$\qquad \qquad \qquad$ The first is:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t
$$

This tracks the signed gradient tendency.

$\qquad \qquad \qquad$ The second is:

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2
$$

This tracks the squared gradient tendency.

So conceptually:

$$
m_t \Rightarrow \text{where have gradients tended to point?}
$$

$\qquad \qquad \qquad$ and:

$$
v_t \Rightarrow \text{how large have gradients tended to be?}
$$

You have already implemented both:

For example,

$\qquad \qquad$ If:

$$
\beta_1 = 0.9
$$

$\qquad \qquad$ then:

$$
m_t = 0.9m_t + 0.1g_t
$$

If the gradients repeatedly point positively.

$$
+, +, +, +
$$

$\qquad \qquad$ then $m_t$ becomes positive.

If they alternate:

$$
+, -, +, -
$$

$\qquad \qquad$ they partially cancel.

So this gives Adam directional smoothing. 

But notice the difference from the classical Momentum being implemented.

In classical Momentum:

$$
v_t = \beta v_{t-1} + g_t
$$

$\qquad \qquad$ versus:

In Adam first moment:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t
$$

The factor:

$$
1 - \beta_1
$$

is crucial.

It makes $m_t$ behave like a weighted average, rather than an accumulating velocity whose scale can approach:

$$
\frac{g}{1 - \beta}
$$

Now the second memory is essentially the RMSProp mechanism being implemented:

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2
$$

$\qquad \qquad$ typical Adam values are:

$$
\beta_1 = 0.9
$$

$\qquad \qquad$ and:

$$
\beta_2 = 0.999
$$

So $m_t$ adapts relatively quick, while $v_t$ changes much more slowly.

That already makes intuitive sense:

$$
\Rightarrow \text{direction can change relatively quick.}
$$
$$
\Rightarrow \text{gradient scale should usually be estimated more smoothly.}
$$

Then Adam combines them:

$$
\theta_{t+1} = \theta_t - \eta \frac{m_t}{\sqrt{v_t} + epsilon}
$$

We have introduced this earlier, now to understand what it actually is.

Ignoring bias correcting first, look what this says.

The numerator:

$$
m_t
$$

$\qquad \qquad$ provides a smoothed direction.

The denominator:

$$
\sqrt{v_t}
$$

$\qquad \qquad$ rescales that direction according to recent gradient magnitude.

So:

$$
\text{directional memory divided with magnitude memory}
$$

gives an adaptive, smoothed update.

And as we have explained earlier, $\epsilon$ exists solely for the purpose of preventing the equation into breaking, where it prevents it from dividing by zero, which is undefined. 

Recall that:

Momentum answered $\Rightarrow$ which directions are consistently useful?

while 

RMSProp answered $\Rightarrow$ how large are gradients for each parameter?

Now Adam asks:

$$
\Rightarrow \text{Can we use both pieces of information at once?}
$$

However, there is a new mathematical problem.

At initialization:

$$
m_0 = 0
$$

$\qquad \qquad \qquad$ and:

$$
v_0 = 0
$$

Suppose the first gradient is:

$$
g_1 = 0.5
$$

$\qquad \qquad \qquad$ with:

$$
\beta_1 = 0.9
$$

$\qquad \qquad \qquad$ we get:

$$
m_1 = 0.9(0) + 0.1(0.5)
$$

So:

$$
m_1 = 0.05
$$

But the gradient itself was:

$$
0.5
$$

Our moving average is initially much too small because it began from zero.

The same thing happens to the second moment.

With:

$$
\beta_2 = 0.999
$$
$$
v_1 = 0.999(0) + 0.001(0.5^2)
$$

Since:

$$
0.5^2 = 0.25
$$

$\qquad \qquad \qquad$ we get:

$$
v_1 = 0.00025
$$

Again, this is strongly pulled toward zero.

This phenomenon is called:

$$
\text{initialization bias toward zero.}
$$

and this is where Adam introduces something RMSProp normally doesn't require in this form:

$$
\text{bias correction}
$$

Adam computes:

$$
\hat{m_t} = \frac{m_t}{1 - \beta_1^t}
$$

$\qquad \qquad \qquad$ and:

$$
\hat{v_t} = \frac{v_t}{1 - \beta_2^t}
$$

$\qquad \quad$ then the actual Adam update is:

$$
\theta_{t+1} = \theta_t - \eta \frac{\hat{m_t}}{\sqrt{\hat{v_t}} + \epsilon}
$$

That is the complete Adam optimizer algorithm.

Now why does Adam use:

$$
1 - \beta_1^t
$$

$\qquad \qquad \qquad$ and:

$$
1 - \beta_2^t
$$

for the bias correction.

Start only with the first moment:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t
$$

and initialize:

$$
m_0 = 0
$$

Now expand the first few steps:

At $t=1$:

$$
m_1 = \beta_1 m_0 + (1 - \beta_1)g_1
$$

since:

$$
m_0 = 0
$$

$\qquad \qquad$ we get:

$$
m_1 = (1 - \beta_1)g_1
$$

So immediately we can see the problem:

If:

$$
\beta_1 = 0.9
$$

then:

$$
m_1 = 0.1g_1
$$

$\qquad \qquad$ the estimate is only 10% of the first gradient.

Now go to:

$$
t = 2
$$

we have:

$$
m_2 = \beta_1 m_1 + (1 - \beta_1)g_2
$$

Substitute:

$$
m_1 = (1 - \beta_1)g_1
$$

then:

$$
m_2 = \beta_1(1 - \beta_1)g_1 + (1 - \beta_1)g_2
$$

Factor out:

$$
1 - \beta_1
$$

So:

$$
m_2 = (1 - \beta_1)(\beta_1 g_1 + g_2).
$$

Now at t = 3:

$$
m_3 = \beta_1 m_2 + (1 - \beta_1)g_3
$$

Substitute the expression for $m_2$:

$$
m_3 = \beta_1 (1 - \beta_1)(\beta_1 g_1 + g_2) + (1 - \beta_1)g_3
$$

Expand:

$$
m_3 = (1 - \beta_1)(\beta_1^2g_1 + \beta_1g_2 + g_3)
$$

So the general pattern is:

$$
m_t = (1 - \beta_1)(\beta_1^{t-1}g_1 + \beta_1^{t-2}g_2 + \cdots + g_t)
$$

Now, what do all those weights add up to?

The weights are:

$$
(1 - \beta_t)(\beta_1^{t-1} + \beta_1^{t-2} + \cdots + 1)
$$

Inside the parenthesis is a finite geometric series:

$$
1 + \beta_1 + \beta_1^2 + \cdots + \beta_1^{t-1}
$$

Its sum is:

$$
\frac{1 - \beta_1^t}{1 - \beta_1}
$$

Multiply by the outside factor:

$$
1 - \beta_1
$$

Then:

$$
(1 - \beta_1)\frac{1 - \beta_1^t}{1 - \beta_1} = 1 - \beta_1^t
$$

The total weight assigned to actual observed gradients after 1 steps is not yet:

$$
1
$$

It is only:

$$
1 - \beta_1^t
$$

The missing weight:

$$
\beta_1^t
$$

$\qquad \qquad$ is effectively still attached to the initial value:

$$
m_0 = 0
$$

That is why the estimate is biased toward zero.

So Adam corrects it by dividing by the total weight that has actually accumulated:

$$
\hat{m_t} = \frac{m_t}{1 - \beta_1^t}
$$

Now the effective weights sum to:

$$
1
$$

That is the entire logic of first-moment bias correction. 

$\qquad \qquad$ For example, with:

$$
\beta_1 = 0.9
$$

$\qquad \qquad \qquad \qquad$ at:

$$
t = 1
$$

$\qquad \qquad$ the accumulated weight is:

$$
1 - 0.9^1 = 0.1
$$

$\qquad \qquad \qquad$ So:

$$
\hat{m_1} = \frac{0.1g_1}{0.1} = g_1
$$

At $t = 2$:

$$
1 - 0.9^2 = 1 - 0.81 = 0.19
$$

So Adam divides:

$$
m_2
$$

$\qquad \qquad \qquad \qquad$ by:

$$
0.19
$$

At later steps:

$$
\beta_1^t \Rightarrow 0
$$

$\qquad \qquad \qquad \qquad$ so:

$$
1 - \beta_1^t \Rightarrow 1
$$

Therefore bias correction gradually becomes irrelevant.

That is also why Adam only needs this correction strongly at the beginning.

Exactly the same logic applies to the second moment:

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2
$$

Because:

$$
v_0 = 0
$$

$\qquad \qquad \qquad$ the total accumulated weight after $t$ steps is:

$$
1 - \beta_2^t
$$

so:

$$
\hat{v_t} = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2
$$

Because:

$$
v_0 = 0
$$

$\qquad \qquad$ the total accumulated weight after $t$ steps is:

$$
1 - \beta_2^t
$$

So:

$$
\hat{v_t} = \frac{v_t}{1 - \beta_2^t}
$$

That effect is even more dramatic for:

$$
\beta_2 = 0.999
$$

At the first step:

$$
1 - \beta_2 = 0.001
$$

So the raw second moment is extremely small initially:

$$
v_1 = 0.001g_1^2
$$

Bias correction gives:

$$
\hat{v_1} = \frac{0.001g_1^2}{0.001}g_1^2
$$

So both corrected estimates recovers sensible scales immediately.

This also explains what $t$ means in Adam. 

It is not:

$$
\text{epoch number}
$$

It is:

$$
\text{optimizer update number}
$$

Every mini-batch update increases:

$$
t \rightarrow t+1
$$

For instance, we have a batch size of:

$$
12
$$

$\qquad \qquad \qquad$ and:

$$
60,000
$$

$\qquad \qquad$ training images, you perform:

$$
\frac{60,000}{12} = 5,000
$$

$\qquad \qquad$ optimizer updates per epoch.

So after only one epoch:

$$
t = 5,000
$$

That means:

$$
\beta_1^{5000}
$$

$\qquad \qquad \qquad$ and:

\beta_2^{5000}

$\qquad \qquad$ are already dramatically smaller than at initialization. 

The complete Adam sequence is therefore:

$$
g_t
$$

then:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t
$$

then:

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2
$$

then correct both:

$$
\hat{m_t} = \frac{m_t}{1 - \beta_1^t}
$$
$$
\hat{v_t} = \frac{v_t}{1 - \beta_2^t}
$$

and finally:

$$
\theta_{t+1} = \theta_t - \eta\frac{\hat{m_t}}{\sqrt{\hat{v_t}} + \epsilon}
$$

The important conceptual point is:

$$
\text{bias correction does not add new information}
$$

It simply compensates for the fact that both moving averages started artificially at zero.

To clarify:

$\qquad \qquad$ call the finite sum

$$
S = 1 + \beta_1 + \beta_1^2 + \cdots + \beta_1^{t-1}
$$

Now multiply every term by $\beta_1$:

$$
\beta_1 S = \beta_1 + \beta_1^2 + \beta_1^3 + \cdots + \beta_1^t
$$

Notice what happened to the last power. Originally the last term was 

$$
\beta_1^{t-1}
$$

Multiplying it by another \beta_1 gives:

\beta_1 \times \beta_1^{t-1} = \beta_1^t

Now place the two expressions underneath each other:

$$
S = 1 + \beta_1 + \beta_1^2 + \cdots + \beta_1^{t-1}
$$
$$
\beta_1S = \beta_1 + \beta_1^2 + \cdots + \beta_1^{t-1} + \beta_1^t
$$

Subtract the second equation from the first:

$$
S - \beta_1S
$$

On the right-hand side, almost everything cancels:

$$
(1 + \beta_1 + \beta_1^2 + \cdots + \beta_1^{t-1}) - (\beta_1 + \beta_1^2 + \cdots + \beta_1^{t-1} + \beta_1^t)
$$

The $\beta_1$'s cancel
The $\beta_1^2$'s cancel

All the way through

$$
\beta_1^{t-1}
$$

What remains is:

$$
1 - \beta_1^t
$$

So now we have:

$$
S - \beta_1S = 1 - \beta_1^t
$$

Factor $S$ on the left:

$$
S(1 - \beta_1) = 1 - \beta_1^t
$$

$\qquad \qquad$ Now we want $S$ alone.

So we divide both sides by

$$
1 - \beta_1
$$

That gives:

$$
S = \frac{1 - \beta_1^t}{1 - \beta_1}
$$

Now that we know:

$$
(1 + \beta_1 + \beta_1^2 + \cdots + \beta_1^{t-1}) = \frac{1 - \beta_1^t}{1 - \beta_1}
$$

then:

$\qquad \quad$ From:

$$
(1 - \beta_1)(1 + \beta_1 + \beta_1^2 + \cdots + \beta_1^{t-1})
$$

$\qquad \qquad$ to:

$$
= (1 - \beta_1)\frac{1 - \beta_1^t}{1 - \beta_1}
$$
$$
= 1 - \beta_1^t
$$

The first moment memory is:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t
$$

$\qquad \qquad \qquad$ with

$$
m_0 = 0
$$

When we expand it, we get:

$$
m_t = (1 - \beta_1)(\beta_1^{t-1}g_1 + \beta_1^{t-2}g_2 + \cdots + g_t)
$$

So $m_t$ is the weighted combination of all gradients seen so far.

The important questions is:

$$
\Rightarrow \text{Do all those weights add up to 1?}
$$

We just proved that they add up to

$$
1 - \beta_1^t
$$

That means:

$$
\text{the gradient weights initially sum to less than 1}
$$

For example, with:

$$
\beta_1 = 0.9
$$

$\qquad \qquad$ at the first step,

$$
1 - \beta_1^1 = 1 - 0.9 = 0.1
$$

So the actual gradients currently have only 10% of the total possible weight.

$\qquad \qquad$ Where did the other 90% go?

It is effectively attached to the initial condition:

$$
m_0 = 0
$$

That is the source of the bias.

$\qquad \qquad$ So:

$$
\hat{m_t} = \frac{m_t}{1 - \beta_1^t}
$$

Rescales the weighted average so that the effective weights sum to 1.

$\qquad \qquad$ For the first step:

$$
m_1 = 0.05
$$

$\qquad \qquad$ and:

$$
1 - \beta_1^1 = 0.1
$$

Therefore:

$$
\hat{m_t} = \frac{0.05}{0.1} = 0.5
$$

And that recovers:

$$
g_1 = 0.5
$$

So bias correction is not inventing a larger gradient.

It is saying:

$$
\Rightarrow \text{Our moving average is artificially small because it started at zero. Divide out the missing accumulated weight.}

$\qquad \qquad$ The exact same issue happens with the second moment:

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2
$$

$\qquad \qquad$ with:

$$
v_0 = 0
$$

Its gradient-squared weights sum to:

$$
1 - \beta_2^t
$$

So Adam corrects it using:

$$
\hat{v_t} = \frac{v_t}{1 - \beta_2^t}
$$

This correction is especially important for the second moment because Adam commonly uses:

$$
\beta_2 = 0.999
$$

$\qquad \qquad$ At $t = 1$:

$$
1 - \beta_2 = 0.001
$$

So without correction, the first second-moment estimate contains only:

$$
0.1%
$$

$\qquad \qquad$ actual gradient squared weight.

Suppose again:

$$
g_1 = 0.5
$$

$\qquad \qquad$ Then:

$$
g_1^2 = 0.25
$$

Raw second moment:

$$
v_1 = 0.999(0) + 0.001(0.25)
$$
$$
v_1 = 0.00025
$$

That looks tiny compared with the actual squared gradient:

$$
0.25
$$

Bias correction gives:

$$
\hat{v_1} = \frac{0.00025}{1 - 0.999}
$$
$$
\hat{v_1} = \frac{0.00025}{0.001}
$$
$$
\hat{v_1} = 0.25
$$

Again, we recover the proper scale.

So the full reason Adam needs bias correction is:

$$
m_0 = v_0 = 0
$$

$\qquad \qquad$ causes the early moving averages to contain an artificial contribution from zero.

$\qquad \qquad \qquad$ That makes:

$$
m_t
$$

$\qquad \qquad$ and:

$$
v_t
$$

$\qquad \qquad$ too small during the early optimization steps.

The missing accumulated weight is exactly:

$$
\beta_1^t
$$

$\qquad \qquad$ for the first moment and:

$$
\beta_2^t
$$

$\qquad$ for the second moment.

Therefore the actual observed-gradient weight is:

$$
1 - \beta_1^t
$$

$\qquad \qquad$ and:

$$
1 - \beta_2^t
$$

So Adam normalizes by those quantities:

$$
\hat{m_t} = \frac{m_t}{1 - \beta_1^t}
$$

$$
\hat{v_t} = \frac{v_t}{1 - \beta_2^t}
$$

$\qquad \qquad$ and then uses:

$$
\theta_{t+1} = \theta_t - \eta\frac{\hat{m_t}}{\sqrt{\hat{v_t}} + \epsilon}
$$

The important conceptual chain is:

$$
\text{initialize memory at zero}
$$
$$
\downarrow
$$
$$
\text{early moving averages are pulled toward zero}
$$
$$
\downarrow
$$
$$
\text{their weights sum to } 1 - \beta^t \text{instead of} 1
$$
$$
\downarrow
$$
$$
\text{divide by } 1 - \beta^t
$$
$$
\downarrow
$$
$$
\text{restore the correct scale.}
$$

For the implementation on [commit `cb3256f`](https://github.com/Fitzschh/Neural-Networks/commits/cb3256f) in `adam_implementation.py`

```
n = 0.001
beta1 = 0.9
beta2 = 0.999
t = 0
epsilon = 1e-8

m_M = np.zeros_like(M)
m_b = np.zeros_like(b)
m_M2 = np.zeros_like(M2)    
m_b2 = np.zeros_like(b2)
m_OL = np.zeros_like(OL)
m_b3 = np.zeros_like(b3)

v_M = np.zeros_like(M)
v_b = np.zeros_like(b)
v_M2 = np.zeros_like(M2)
v_b2 = np.zeros_like(b2)
v_OL = np.zeros_like(OL)
v_b3 = np.zeros_like(b3)
```

The following hyperparameters were initialized, along with the initial state of the memory at zero.

Then the complete Adam implementation:

```

        t += 1

        #Actual Adam implementation mathematics

        m_M = beta1 * m_M + (1 - beta1) * dLdM
        m_b = beta1 * m_b + (1 - beta1) * dLdb
        m_M2 = beta1 * m_M2 + (1 - beta1) * dLdM2
        m_b2 = beta1 * m_b2 + (1 - beta1) * dLdb2
        m_OL = beta1 * m_OL + (1 - beta1) * dLdOL
        m_b3 = beta1 * m_b3 + (1 - beta1) * dLdb3

        v_M = beta2 * v_M + (1 - beta2) * (dLdM ** 2)
        v_b = beta2 * v_b + (1 - beta2) * (dLdb ** 2)
        v_M2 = beta2 * v_M2 + (1 - beta2) * (dLdM2 ** 2)
        v_b2 = beta2 * v_b2 + (1 - beta2) * (dLdb2 ** 2)
        v_OL = beta2 * v_OL + (1 - beta2) * (dLdOL ** 2)
        v_b3 = beta2 * v_b3 + (1 - beta2) * (dLdb3 ** 2)

        #Bias correction equations
        m_M_hat = m_M / (1 - beta1 ** t)
        m_b_hat = m_b / (1 - beta1 ** t)
        m_M2_hat = m_M2 / (1 - beta1 ** t)
        m_b2_hat = m_b2 / (1 - beta1 ** t)
        m_OL_hat = m_OL / (1 - beta1 ** t)
        m_b3_hat = m_b3 / (1 - beta1 ** t)

        v_M_hat = v_M / (1 - beta2 ** t)
        v_b_hat = v_b / (1 - beta2 ** t)
        v_M2_hat = v_M2 / (1 - beta2 ** t)
        v_b2_hat = v_b2 / (1 - beta2 ** t)
        v_OL_hat = v_OL / (1 - beta2 ** t)
        v_b3_hat = v_b3 / (1 - beta2 ** t)


        #Parameter updates for Adam

        M = M - n * m_M_hat / (np.sqrt(v_M_hat) + epsilon)
        b = b - n * m_b_hat / (np.sqrt(v_b_hat) + epsilon)
        M2 = M2 - n * m_M2_hat / (np.sqrt(v_M2_hat) + epsilon)
        b2 = b2 - n * m_b2_hat / (np.sqrt(v_b2_hat) + epsilon)
        OL = OL - n * m_OL_hat / (np.sqrt(v_OL_hat) + epsilon)
        b3 = b3 - n * m_b3_hat / (np.sqrt(v_b3_hat) + epsilon)

    # Learning-rate decay
    #n = n * 0.985
```

Notice that the decaying learning rate $\eta \times 98.5%$ is commented out on the code, that is because Adam scales the parameter updates adaptively.

After testing the newly implemented optimizer algorithm, the network has come to a point where it is much stable in performance.

![Adam Graph](graphs/Adam_Implementation_Epoch_vs_Accuracy_20_to_200.png)

Now the overall performance is stabler and less volatile than how RMSProp and Momentum did as a standalone. 

### <ins>General Findings</ins>

#### <ins>Computational Efficiency</ins>

So far, we have only been dealing with the implementation of the network. Which we discovered just how numerically large a network is even with a simple Multilayer Perceptron (MLP) for a Handwritten Digit Classifier problem. It takes at least hundred of thousands parameters to be able to implement it, and takes multiple of these hundred of thousands parameter updates when training the network. Now how much more when we are dealing with Large Language Models (LLMs)? How much computing power does it actually consume?

For comparison, our MLP has over a hundred thousand parameters, early versions of LLMs has over millions of parameter inside it. And benchmarking models as of today has billions of parameter inside. Which is why it needs the strongest computing device we currently have, or the most efficient algorithm we have ever proposed.

Now we ask, why can't a neural network simply be built with pure Python language only? In fact, it can be; it is simple and straightforward. So why does PyTorch and TensorFlow exists? It exists mainly for speed, or computational efficiency.

Let us first confirm.

On [commit `52a55bc`](https://github.com/Fitzschh/Neural-Networks/commits/52a55bc)

In `experiment.py`:

```
from functions import image_to_vector, label_to_vector
from training import train, predict, batch_gradient, batch_descent
from inputs import M, b, M2, b2, OL, b3, n, t2
import matplotlib.pyplot as plt
import time
import random

random.seed(42)

file = open("images/train-images-idx3-ubyte", "rb")
data = file.read(16)

file2 = open("images/train-labels-idx1-ubyte", "rb")
data2 = file2.read(8)

file3 = open("images/t10k-images-idx3-ubyte", "rb")
data3 = file3.read(16)

file4 = open("images/t10k-labels-idx1-ubyte", "rb")
data4 = file4.read(8)

images = []
labels = []
epochs = []
avg_loss = []
accuracy_list = []
training_times = []

training_images = 60000
batch_size = 32

for j in range(training_images):
    image = file.read(784)
    label = file2.read(1)

    images.append(image)
    labels.append(label[0])


n = 0.1

training_start = time.perf_counter()

for epoch in range(70):

    total_loss = 0

    #Shuffling images and labels
    indices = list(range(len(images)))

    random.shuffle(indices)

    for start in range(0, len(images), batch_size):

        batch_indices = indices[start:start + batch_size]

        W_gradient_list = []
        b_gradient_list = []
        W2_gradient_list = []
        b2_gradient_list = []
        OL_gradient_list = []
        b3_gradient_list = []

        for i in batch_indices:

            target = label_to_vector(labels[i])
            #print(target)
            pixels = list(images[i])
            inputs = []
                    
            for pixel in pixels:
                inputs.append(pixel / 255)

            dLdW, dLdb, dLdW2, dLdb2, dLdOL, dLdb3, loss = batch_gradient(M, b, M2, b2, OL, b3, inputs, labels[i], target, 1)
            total_loss += loss
            W_gradient_list.append(dLdW)
            b_gradient_list.append(dLdb)
            W2_gradient_list.append(dLdW2)
            b2_gradient_list.append(dLdb2)
            OL_gradient_list.append(dLdOL)
            b3_gradient_list.append(dLdb3)

        #Averaging the gradients of W
        avg_gradient_W = []

        for row in range(128):

            avg_row = []

            for col in range(784):

                gradient_sum = 0

                for g in W_gradient_list:
                    gradient_sum += g[row][col]

                average = gradient_sum / len(W_gradient_list)

                avg_row.append(average)

            avg_gradient_W.append(avg_row)

        #Averaging the gradients of b
        avg_gradient_b = [sum(g[i] for g in b_gradient_list) / len(b_gradient_list) for i in range(128)]

        avg_gradient_W2 = []

        for row in range(64):

            avg_row = []

            for col in range(128):

                gradient_sum = 0

                for g in W2_gradient_list:
                    gradient_sum += g[row][col]

                average = gradient_sum / len(W2_gradient_list)

                avg_row.append(average)

            avg_gradient_W2.append(avg_row)

        avg_gradient_b2 = [sum(g[i] for g in b2_gradient_list) / len(b2_gradient_list) for i in range(64)]

        avg_gradient_OL = []

        for row in range(10):
            
            avg_row = []

            for col in range(64):

                gradient_sum = 0

                for g in OL_gradient_list:
                    gradient_sum += g[row][col]

                average = gradient_sum / len(OL_gradient_list)

                avg_row.append(average)

            avg_gradient_OL.append(avg_row)

        avg_gradient_b3 = [sum(g[i] for g in b3_gradient_list) / len(b3_gradient_list) for i in range(10)]

        #Updating weights and biases
        M, b, M2, b2, OL, b3 = batch_descent(M, b, M2, b2, OL, b3, avg_gradient_W, avg_gradient_b, avg_gradient_W2, avg_gradient_b2, avg_gradient_OL, avg_gradient_b3, n)

    n = n * 0.95

    average_loss = total_loss / len(images)

    print(f"Epoch {epoch + 1} --- Average Loss: {average_loss}")
    avg_loss.append(average_loss)
    epochs.append(epoch + 1)

training_time = time.perf_counter() - training_start
training_times.append(training_time)

print(f"Training time for {training_images} images: {training_time:.2f} seconds")

correct_pred = []
#Prediction Only
num_of_images = 10000

file3.seek(16)
file4.seek(8)

for i in range(num_of_images):
    image = file3.read(784)
    label = file4.read(1)

    label = label[0]
    target = label_to_vector(label)
    #print(f"Actual label: {label}")
    pixels = list(image)

    inputs = []

    for pixel in pixels:
        inputs.append(pixel / 255)

    p = predict(M, b, inputs, M2, b2, OL, b3)
    if p == label:
        correct_pred.append(1)

accuracy = (sum(correct_pred) / num_of_images) * 100
accuracy_list.append(accuracy)
print(f"Accuracy: {accuracy}%")
```

The whole implementation is purely Python.

As stated, a whole 60,000 images worth of dataset is trained for around 21 hours and 29 minutes with only 70 Epochs.

It takes almost a day of calculations with this implementation.

Now by changing it into a NumPy implementation or to be specific a vectorized calculation:

```
from functions import image_to_vector, label_to_vector
from training import train, predict, batch_gradient, batch_descent
from inputs import M, b, M2, b2, OL, b3, n
import matplotlib.pyplot as plt
import time
import random
import numpy as np

random.seed(42)

file = open("images/train-images-idx3-ubyte", "rb")
data = file.read(16)

file2 = open("images/train-labels-idx1-ubyte", "rb")
data2 = file2.read(8)

file3 = open("images/t10k-images-idx3-ubyte", "rb")
data3 = file3.read(16)

file4 = open("images/t10k-labels-idx1-ubyte", "rb")
data4 = file4.read(8)

images = []
labels = []
epochs = []
avg_loss = []
accuracy_list = []
training_times = []

training_images = 60000
batch_size = 32

for j in range(training_images):
    image = file.read(784)
    label = file2.read(1)

    images.append(image)
    labels.append(label[0])

x_train = np.frombuffer(b''.join(images), dtype=np.uint8).astype(np.float32) / 255
x_train = x_train.reshape(training_images, 784)

n = 0.1

training_start = time.perf_counter()

for epoch in range(70):

    total_loss = 0

    #Shuffling images and labels
    indices = list(range(len(images)))

    random.shuffle(indices)

    for start in range(0, len(images), batch_size):

        batch_indices = indices[start:start + batch_size]

        W_gradient_list = []
        b_gradient_list = []
        W2_gradient_list = []
        b2_gradient_list = []
        OL_gradient_list = []
        b3_gradient_list = []

        for i in batch_indices:
            target = label_to_vector(labels[i])
            #print(target)
            inputs = x_train[i]

            dLdW, dLdb, dLdW2, dLdb2, dLdOL, dLdb3, loss = batch_gradient(M, b, M2, b2, OL, b3, inputs, labels[i], target, 1)
            total_loss += loss
            W_gradient_list.append(dLdW)
            b_gradient_list.append(dLdb)
            W2_gradient_list.append(dLdW2)
            b2_gradient_list.append(dLdb2)
            OL_gradient_list.append(dLdOL)
            b3_gradient_list.append(dLdb3)

        #Averaging the gradients of W
        avg_gradient_W = np.mean(W_gradient_list, axis=0)

        #Averaging the gradients of b
        avg_gradient_b = np.mean(b_gradient_list, axis=0)

        avg_gradient_W2 = np.mean(W2_gradient_list, axis=0)

        avg_gradient_b2 = np.mean(b2_gradient_list, axis=0)

        avg_gradient_OL = np.mean(OL_gradient_list, axis=0)

        avg_gradient_b3 = np.mean(b3_gradient_list, axis=0)

        #Updating weights and biases
        M, b, M2, b2, OL, b3 = batch_descent(M, b, M2, b2, OL, b3, avg_gradient_W, avg_gradient_b, avg_gradient_W2, avg_gradient_b2, avg_gradient_OL, avg_gradient_b3, n)

    n = n * 0.95

    average_loss = total_loss / len(images)

    print(f"Epoch {epoch + 1} --- Average Loss: {average_loss}")
    avg_loss.append(average_loss)
    epochs.append(epoch + 1)

training_time = time.perf_counter() - training_start
training_times.append(training_time)

print(f"Training time for {training_images} images: {training_time:.2f} seconds")

correct_pred = []
#Prediction Only
num_of_images = 10000

file4.seek(8)

for i in range(num_of_images):
    image = file3.read(784)
    label = file4.read(1)

    label = label[0]
    target = label_to_vector(label)
    #print(f"Actual label: {label}")
    pixels = list(image)

    inputs = np.frombuffer(image, dtype=np.uint8).astype(np.float32) / 255

    p = predict(M, b, inputs, M2, b2, OL, b3)
    if p == label:
        correct_pred.append(1)

accuracy = (sum(correct_pred) / num_of_images) * 100
accuracy_list.append(accuracy)
print(f"Accuracy: {accuracy}%")
```

It now only takes around 12 minutes and 37 seconds of training time.

What exactly happened? 

It stems mostly on which language did the calculation happen or occur.

In pure Python implementation, the flow looks like this:

$$
\text{Python} \rightarrow \text{Interpreter} \rightarrow \text{C/C++} \rightarrow{Compiler}
$$

and so on until it reaches the machine language itself, which is basically binary.

The thing that takes most of the time in this case would be the Interpreter. So pure Python implementation has to be interpreted first before passing it through C/C++.

But NumPy is basically just Python, since it is a Python library; that itself is right. The difference it made is that, the mathematical process runs on C/C++ so it doesn't need to be interpreted. So the interpreter only translates the flow of the network, and then pass the numerical calculations through C/C++.

Which is why NumPy along with PyTorch and TensorFlow, is highly recommended when it comes to ML/AI work flows. In our case however, the project settled with NumPy implementation only to state how computing power is essential in this field.

#### <ins>Computational Analysis</ins>

On [commit `e07e69c`](https://github.com/Fitzschh/Neural-Networks/commits/e07e69c)

Where it is quoted that after testing with two different computers:

$$
\text{Macbook Air M1}
$$

$\qquad \qquad$ and:

$$
\text{HP EliteDesk 705 G4 DM}
$$

the difference is notable for training and calculating efficiency.

To reduce the RAM usage of HP EliteDesk as it is notably outdated to current demand towards ML/AI learning, and allocate enough RAM for the calculations itself. Debian Linux was used and implemented as the device's operating system. 

In comparison, the MacBook Air was able to calculate and update the parameters in 4 minutes and 13 seconds, while HP EliteDesk was able to calculate the same calculations in 18 minutes and 50 seconds. It took the MacBook Air 77.60% less training time than the time HP EliteDesk calculated. Although both comparisons are totally unfair and are generations in gap, it is still a very notable difference to know why most modern computers are in demand for ML/AI work loads. 

![MacBook vs HP PC Graph](graphs/MacBook_vs_HPPC_training_time_graph.png)

To break it down further:

<ins>**Architecture and Memory**</ins>

Apple Silicon (MacBook Air M1) uses unified memory and different execution capabilities than an older desktop CPU like the HP EliteDesk 705 G4 DM

<ins>**OS Overhead and Memory Allocation**</ins>

Using Debian Linux on the older HP machine helps lower desktop/background RAM usage so more RAM can be allocated for the training. Although older hardware still faces memory bandwidth and computing limits.

<ins>**Unfair Comparison**</ins>

Comparing a newer laptop architecture against an older machine tests why newer devices is often preferred when it comes to tasks that requires large numerical computing work loads such as training a neural network.

It also explains why modern AI or benchmarking LLMs requires data centers, as data centers store several supercomputers that could calculate astronomically faster than the MacBook Air M1 we tested the network with. 

#### <ins>Altering Architectures</ins>

The best way to find out which model or architecture performs the best with that specific type of problem is by experimenting with it. One way to exploring these results is by altering how the network reads or generalizes the data itself. There are several tests you can do, such as: Rotating the image datasets dimensionally, Turning off neurons on purpose, Shifting the images left and right. In this case, we will be implementing a change in layers.

In order to do so, we'll have to add another layer to the network, for deeper learning.

On [commit `8317b30`](https://github.com/Fitzschh/Neural-Networks/commits/8317b30)

in `5layer_test.py`:

```
from functions import image_to_vector, label_to_vector, activation, batch_softmax, softmax
from training import save_model, train, predict, batch_gradient, batch_descent
from inputs import M, b, M2, b2, M3, b3, OL, b4, n
from model_io import save_model, load_model, five_layer_save_model
import matplotlib.pyplot as plt
import time
import random
import numpy as np

random.seed(42)

file = open("images/train-images-idx3-ubyte", "rb")
data = file.read(16)

file2 = open("images/train-labels-idx1-ubyte", "rb")
data2 = file2.read(8)

file3 = open("images/t10k-images-idx3-ubyte", "rb")
data3 = file3.read(16)

file4 = open("images/t10k-labels-idx1-ubyte", "rb")
data4 = file4.read(8)

images = []
labels = []

avg_loss = []
training_times = []

# Stores the epochs where accuracy was measured
epoch_points = []

# Stores accuracy measured at those epochs
accuracy_list = []

training_images = 60000
batch_size = 12

for j in range(training_images):
    image = file.read(784)
    label = file2.read(1)

    images.append(image)
    labels.append(label[0])

x_train = np.frombuffer(b''.join(images),dtype=np.uint8).astype(np.float32) / 255

x_train = x_train.reshape(training_images, 784)

labels = np.array(labels)

n = 0.0999999

training_start = time.perf_counter()

for epoch in range(24):

    total_loss = 0

    # Shuffling images and labels
    indices = list(range(len(images)))

    random.shuffle(indices)

    for start in range(0, len(images), batch_size):

        batch_indices = indices[start:start + batch_size]

        inputs = x_train[batch_indices]

        batch_labels = labels[batch_indices]

        target = np.zeros((batch_size, 10))
        target[np.arange(batch_size), batch_labels] = 1

        z = inputs @ M.T + b

        a = activation(z)

        z2 = a @ M2.T + b2

        a2 = activation(z2)

        z3 = a2 @ M3.T + b3

        a3 = activation(z3)

        z4 = a3 @ OL.T + b4

        y = batch_softmax(z4)

        correct_prob = y[np.arange(batch_size), batch_labels]

        batch_loss = -np.sum(np.log(correct_prob + 1e-12))

        total_loss += batch_loss

        dLdz4 = y - target

        dLdz4 = dLdz4 / batch_size

        dLdOL = dLdz4.T @ a3

        dLdb4 = np.sum(dLdz4, axis=0)

        dLda3 = dLdz4 @ OL

        da3dz3 = (z3 > 0).astype(float)

        dLdz3 = dLda3 * da3dz3

        dLdM3 = dLdz3.T @ a2

        dLdb3 = np.sum(dLdz3, axis=0)

        dLda2 = dLdz3 @ M3

        da2dz2 = (z2 > 0).astype(float)

        dLdz2 = dLda2 * da2dz2

        dLdM2 = dLdz2.T @ a

        dLdb2 = np.sum(dLdz2, axis=0)

        dLda = dLdz2 @ M2

        dadz = (z > 0).astype(float)

        dLdz = dLda * dadz

        dLdM = dLdz.T @ inputs

        dLdb = np.sum(dLdz, axis=0)

        M = M - n * dLdM
        b = b - n * dLdb
        M2 = M2 - n * dLdM2
        b2 = b2 - n * dLdb2
        M3 = M3 - n * dLdM3
        b3 = b3 - n * dLdb3
        OL = OL - n * dLdOL
        b4 = b4 - n * dLdb4

    # Learning-rate decay
    n = n * 0.98

    average_loss = total_loss / len(images)

    print(f"Epoch {epoch + 1} --- Average Loss: {average_loss}")

    avg_loss.append(average_loss)

correct_pred = []
#Prediction only
num_of_images = 10000

file4.seek(8)

for i in range(num_of_images):

    image = file3.read(784)
    label = file4.read(1)

    label = label[0]

    inputs = np.frombuffer(image, dtype=np.uint8).astype(np.float32) / 255

    z = inputs @ M.T + b
    
    a = activation(z)
    
    z2 = a @ M2.T + b2
    
    a2 = activation(z2)
    
    z3 = a2 @ M3.T + b3

    a3 = activation(z3)

    z4 = a3 @ OL.T + b4
    
    y = softmax(z4)

    prediction = np.argmax(y)

    if prediction == label:
        correct_pred.append(1)

accuracy = (sum(correct_pred) / num_of_images) * 100

training_time = time.perf_counter() - training_start

training_times.append(training_time)

print(f"Training time for {training_images} images over {epoch + 1} epochs: {training_time:.2f} seconds")
print(f"Accuracy: {accuracy:.2f}%")

while True:
    choice = input("Save trained model? (y/n): ").lower()
    if choice == "y":
        model_name = input("Enter model name: ")
        five_layer_save_model(M, b, M2, b2, M3, b3, OL, b4, model_name)
        break
    elif choice == "n":
        break
    else:
        print("Invalid input")
```

After testing the 5 layered network, it was able to reach 98.29% in accuracy. Although it is still significantly worse than what the 4 layered network was able to achieve.

The architecture of this particular 5 layered network is:

$$
784 \rightarrow 128 \rightarrow 64 \rightarrow 32 \rightarrow 10
$$

With 1 Input Layer, 3 Hidden Layers, and an Output Layer.

Now simply adding a layer isn't enough to dictate about its result. We can also adjust how many neurons should that specific layer contain.

As such we will be testing a new architecture of the network.

Instead we implement this:

$$
784 \rightarrow 128 \rightarrow 64 \rightarrow 64 \rightarrow 10
$$

Then on [commit `6c331a4`](https://Fitzschh/Neural-Networks/commits/6c331a4)

After repeated experimentation with the 5 layered network, there has been no significant improvements over its performance. As such, we can conclude that deeper learning and more layers does not necessarily mean it can improve the network. In fact, it can even worsen it if a badly chosen architecture is used for a network designed for solving a specific problem.

One way of interpreting this experiment is simply that, the problem the network aims to solve or perform is way too simple for a deeper network to be necessary. Which is why sticking to a 4 layer network is essentially better than forcing a deeper network for such a simple task.

### <ins>t-SNE</ins>

t-SNE is a visualization technique commonly used to visualize high dimension data into smaller ones, which are mostly 2-D's and 3-D's. This fits with our project as we are mostly dealing with high-dimensional data. Through this, we should be able to visualize our high-dimensional network into a simple 3-D or 2-D visualization of it.

#### <ins>Dimensionality Reduction</ins>

Recall that we have a 784-dimensional vector in our input.

$$
x = \begin{bmatrix}
x_1 \\
x_2 \\
\vdots \\
x_{784}
\end{bmatrix}
$$

Therefore:

$$
x \in \mathbb{R}^{784}
$$

We call it a 784-dimensional vector because it contains 784 independent coordinates.

Now suppose we want to visualize 1,000 sample images.

We should be getting:

$$
X \in \mathbb{R}^{1000\times784}
$$

That means we have 1,000 images, each described by 784 features.

Our objective is to transform this into:

$$
1,000 \times 3
$$

Why $3$?

Because we want to represent the entire thing in 3-D. Imagine having to see a 784-D visualization of the network, it is incomprehensible visually; but it makes sense mathematically.

As such, we introduce **Dimensionality Reduction**. By reducing high dimensional data into 2-D or 3-D representations of it. 

Each image now has three corrdinates:

$$
(x,y,z)
$$

These coordinates allow us to position the image in 3-D space.

Now we can simply strip off the data of 781 individual coordinates just to have 3 dimensions remaining. That by itself doesn't make sense, and loses the entire data or information about the 784-dimensional vector we initially had.

Now suppose we want to retain most information or data that the original 784-dimensional vector we initially had contains.

What we need to do is to understand the relationships between such points and potentially replicate it at a smaller scale. 

#### <ins>Euclidean Distance</ins>

What is next would be to understand how t-SNE determines which images are similar to one another.

We start with understanding distance in a multidimensional space.

So what does distance mean mathematically?

Imagine two points on a two-dimensional coordinate system:

$$
A(2, 1) \qquad and \qquad B(5, 3)
$$

We can calculate the distance between two points using the Euclidean distance formula:

$$
d(A, B) = \sqrt{(x_2 - x_1)^2+(y_2 - y_1)^2}
$$

For our example:

$$
A = (2, 1), \qquad \qquad B = (5, 3)
$$

Substituting:

$$
d(A, B) = \sqrt{(5 - 2)^2+(3 - 1)^2}
$$
$$
= \sqrt{3^2 + 2^2}
$$
$$
= \sqrt{13} \approx 3.606
$$

So the distance between A and B is approximately 3.606 units.

So what happens when we have more dimensions?

For three dimensions:

$$
d(A, B) = \sqrt{(x_2 - x_1)^2+(y_2 - y_1)^2+(z_2 - z_1)^2}
$$

For 784 dimensions, we simply extend the summation:

$$
d(A, B) = \sqrt{\sum_{i=1}^{784}(A_i - B_i)^2}
$$

The fundamental idea of distance haven't changed. We have only increased the number of coordinates involved.

Now does this mean we can represent the relationship of points through their respective distances? Could be, but not in this case. Imagine if a slightly shifted image is presented with the same classification as the first one. Despite being the same number, there exists a relatively noticeable gap between them. 

Which is why we want to lean towards t-SNE rather than simply calculating Euclidean distances and plot them accordingly.

t-SNE attempts to preserve **local neighborhood relationships** when mapping high-dimensional data into a lower-dimensional space.

Basically:
- It examines which samples are similar to one another.
- It represents those similarities as probabilities.
- It constructs a lower-dimensional representation that attempts to preserve those relationships.

If we were to represent how distance correlates to similarity, suppose we have:

Suppose we have three images of points $A$, $B$, and $C$.

And they have distances of:

$$
A \text{ and }B \qquad \rightarrow 2
$$
$$
A \text{ and }C \qquad \rightarrow 15
$$

We can say that $A$ and $B$ is relatively close than $A$ and $C$ simply based on their Euclidean distance.

The smaller the Euclidean distance, the more similar the vectors are according to this particular distance measure.

However, this does not necessarily mean they represent the same handwritten digit.

#### <ins>Probabilities</ins>

Yet again, we rely with probability for visualizing our data as well. Just like how the decision is determined in a network through Softmax. 

Now instead of knowing how far apart are these two images, we eventually get how likely is another image to be one of its nearest neighbors.

That change is fundamental to t-SNE.

Recall where we have established that Euclidean distance gives us a way to compare the relative similarity of image representations. We have been using distances as numerical measurements. t-SNE takes this a step further by converting distances into probabilities.

To further understand:

Imagine we have image $A$ as our reference image.

We want to express how likely $B$, $C$, and $D$ are to be neighbors of $A$.

We have distances of:

$$
B \qquad \rightarrow \qquad 2
$$
$$
C \qquad \rightarrow \qquad 5
$$
$$
D \qquad \rightarrow \qquad 12
$$

We can express this conceptually as:

$$
P(B|A) > P(C|A) > P(D|A)
$$

Here, $P(B|A)$ means the conditional probability of selecting B as a neighbor when $AA$ is the reference image.

Now suppose we assign these illustrative probabilities:

$$
B \qquad \rightarrow \qquad 0.70
$$
$$
C \qquad \rightarrow \qquad 0.25
$$
$$
D \qquad \rightarrow \qquad 0.05
$$

Their overall sum would be:

$$
0.70 + 0.25 + 0.05 = 1.00
$$

This needs to result to 1, since we are distributing the entire probability across the three possible neighbors.

Now we can represent that $B$ is $70%$ most likely to be a neighbor of $A$. Now we have made a meaningful description of the relationship between two points. 

#### <ins>Mean and Standard Deviation</ins>

To further progress in understanding t-SNE, understanding what **mean** is as well as **standard deviation** is essential. 

To start, a mean is simply an average of a certain series of data.

Suppose we have five measurements:

$$
X = {2, 4, 6, 8, 10}
$$

The mean is calculated by adding all observations and dividing by the number of observations.

$$
\mu = \frac{\sum_{i=1}^nx_i}{n}
$$

Substituting:

$$
\mu = \frac{2+4+6+8+10}{5}
$$
$$
\mu = 6
$$

The mean is our central reference point.

Now for standard deviation, it basically measures how far an individual observation is from the mean.

Now find the deviations for each index $i$:

$$
d_i = x_i - \mu
$$

From our dataset:

| Observation | Mean | $\qquad$ Deviation |
|:---|:---:|---:|
|2|6|-4|
|4|6|-2|
|6|6|0|
|8|6|2|
|10|6|4|

Notice that deviations can be negative, positive, or zero.

Now variance is introduced, which is basically measuring the spread.

Remember our deviations:

$$
-4, -2, 0, +2, +4
$$

If we simply add them:

$$
-4 -2 + 0 +2 +4 = 0
$$

We get zero.

That doesn't mean our observations have no spread. The negative and positive deviations cancel each other.

To solve this, we square each deviation before calculating their average.

For population variance:

$$
\sigma^2 = \frac{\sum_{i=1}^n(x_i - \mu)^2}{n}
$$

Applying it, we would get:

$$
\sigma^2 = \frac{16+4+0+4+16}{5}
$$
$$
\sigma^2 = 8
$$

The variance is 8 squared units.

Now back to standard deviation, it is simply the square root of variance

$$
\sigma = \sqrt{\sigma^2}
$$

Since variance involves squaring the deviations. Consequently, its units are squared. Taking the square root returns the measurement to the original units of the data.

So the standard deviation of our example earlier is:

$$
\sqrt{\sigma^2}
$$
$$
\sqrt{8}
$$
$$
\sigma \approx 2.8284
$$

Now we have the standard deviation of 2.8284

#### Gaussian Distribution

Now we introduce **Gaussian Distribution**, it is a continuous probability distribution characterized by two important parameters:

- **Mean($\mu$)**: determines the center of the distribution.
- **Standard deviation($\sigma$)**: determines how spread out the distribution is.

![Gaussian Distribution Sample Image](assets/gaussian_distribution_sample_img.jpeg)

The bell-shaped curve describes how probability density is distributed around the mean.

A smaller standard deviation means observations are concentrated closer to the mean.

A larger standard deviation means observations are more spread out around the mean.

The total area under either probability density curve remains 1, representing 100% probability.

That total area comes from integrating the normal probability density function over all real values:

$$
\int_{-\infty}^{\infty} \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}\,dx = 1
$$

No need to go deeper into this, it simply explains why the curve is scaled so the total area under it stays 1.

Now for the actual Gaussian Distribution formula.

The Gaussian probability density function:

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x - \mu)^2}{2\sigma^2}}
$$

It describes how values are distributed around a central value (the mean).

A familiar example is measurement error. If we repeatedly measure the same physical quantity using an instrument with small random errors, the measurements may approximately follow a Gaussian distribution.

For example, suppose:

$$
\mu = 50, \qquad \qquad \sigma = 10
$$

The distribution is centered at 50, with a standard deviation of 10.

The mean does not have to be zero, and the standard deviation does not have to be one.

<ins>**Understanding the 68-95-99.7 rule**</ins>

For a Gaussian distribution, approximately:

| Interval | $\qquad \qquad$ Percentage of observations |
|:---|---:|
| $\mu - \sigma$ to $\mu + \sigma$ | 68% |
| $\mu - 2\sigma$ to $\mu + 2\sigma$ | 95% |
| $\mu - 3\sigma$ to $\mu + 3\sigma$ | 99.7% |

Let us use our example:

$$
\mu = 50, \qquad \qquad \sigma = 10
$$

Therefore:

- Within one standard deviation: 40 to 60.
- Within two standard deviation: 30 to 70.
- Within three standard deviations: 20 to 80.

These percentages describe the probability contained within those intervals, assuming the data follows a Gaussian distribution.

Now to actually understand the formula:

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x - \mu)^2}{2\sigma^2}}
$$

Let us first isolate the exponent:

$$
-\frac{(x - \mu)^2}{2\sigma^2}
$$

This is the part that determines how the density changes as $x$ moves away from the mean.

Understanding the exponent

Consider:

$$
\mu = 100, \qquad \qquad \sigma = 15
$$

Let's evaluate the exponent at three different values:

Case A: $x = 100$

$$
-\frac{(100 - 100)^2}{2(15)^2} = 0
$$

Case B: $x = 115$

$$
-\frac{(115 - 100)^2}{2(15)^2} = -\frac{225}{450} = -0.5
$$

Case C: $x = 130$

$$
-\frac{(130 - 100)^2}{2(15)^2} = -\frac{900}{450} = -2
$$

Notice the pattern:

- At the mean, the exponent is zero
- One standard deviation away, it is -0.5
- Two standard deviations away, it is -2.

As the distance from the mean increases, the exponent becomes more negative.

This causes the exponential term to decrease.

Now for the exponential function itself:

$$
e^{-\frac{(x - \mu)^2}{2\sigma^2}}
$$

The constant $e$ is approximately:

$$
e \approx 2.71828
$$

It is the base of the natural exponential function.

From our previous examples:

| Position | $\qquad$ Exponent $\qquad$ | $\qquad \qquad$ Exponential value |
|:---|:---:|---:|
|$x = 100$| 0 | 1 |
|$x = 115$| -0.5 | 0.6065 |
|$x = 130$| -2 | 0.1353 |

As we move farther from the mean, the exponential value decreases.

So if the exponent becomes increasingly negative, the exponential value approaches zero.

Now for the normalization factor:

$$
\frac{1}{\sigma\sqrt{2\pi}}
$$

Its purpose is to ensure that the total area under the Gaussian probability density curve equals exactly 1.

Recall probabilities from earlier:

$$
P(\text{all possible outcomes}) = 1
$$

The Gaussian distribution follows the same principle.

Why is this necessary? Imagine increasing the standard deviation. The Gaussian curve becomes wider and flatter. If we only changed its width without adjusting its height, the total area under the curve would change. The normalization factor compensates for this.

Let's examine its components

$$
\frac{1}{\sigma\sqrt{2\pi}}
$$

- $\sigma$: standard deviation.
- $\pi$: approximately 3.14159
- $\sqrt{2\pi}$: approximately 2.50663

For example, if:

$$
\sigma = 15
$$

Then:

$$
\frac{1}{15\sqrt{2\pi}} \approx 0.02660
$$

This determines the scaling of the Gaussian probability density.

Remember what we established earlier:

- Smaller standard deviation $\rightarrow$ narrower and taller curve.
- Larger standard deviation $\rightarrow$ wider and flatter curve.

The normalization factor controls the height at the mean.

At $x = \mu$, the exponent is zero, so the exponential term equals 1. Consequently, the density at the mean is exactly the normalization factor.

This is why the normalization factor decreases as the standard deviation increases.

Now to form the entire Gaussian equation:

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x - \mu)^2}{2\sigma^2}}
$$

Let's summarize their responsibilities:

- $x - \mu \qquad \qquad \rightarrow \qquad \qquad$ Measures displacement from the mean.
- $(x - \mu)^2 \qquad \qquad \rightarrow \qquad \qquad$ Removes the sign and measures squared displacement.
- $2\sigma^2 \qquad \qquad \rightarrow \qquad \qquad$ Scales the displacement according to the spread.
- $e \qquad \qquad \rightarrow \qquad \qquad$ Makes density decrease away from the mean.
- $\frac{1}{\sigma\sqrt{2\pi}} \qquad \qquad \rightarrow \qquad \qquad$ Normalizes the distribution.$

Note that:

$f(x)$ is a probability density, not the probability of obtaining exactly $x$. Probabilities are calculated from areas under the curve.

#### <ins>Gaussian Probabilities in t-SNE</ins>

Now we understand the role of Gaussian distribution in t-SNE itself.

The central idea is:

$$
\text{t-SNE uses Gaussian-shaped functions to measure how strongly one data point is associated with its neighboring data points.}
$$

Let us first start with one reference image.

Imagine we have three MNIST images:

- A: (reference image)
- B: (another image that is identical to A)
- C: (an image that is numerically farther from A)

For simplicity, suppose their Euclidean distances from A are:

| Image | $\qquad \qquad \qquad$ Distance from A |
|:---|---:|
| B | 2 |
| C | 5 |

We want to convert these distances into similarity values.

A Gaussian function gives us a way to do that:

$$
s_{j|i} = e(-\frac{d(x_i,x_j)^2}{2\sigma_i^2})
$$

Here:

- $x_i$: reference image A.
- $x_j$: another image, B or C.
- $d(x_i, x_j)$: Euclidean distance.
- $\sigma_i$: Gaussian bandwidth for reference image A
- $s_{j|i}$: unnormalized similarity.

We are not calculating the full Gaussian probability density function anymore.

We are using only its exponential component.

For this first example, let's choose:

$$
\sigma_i = 2
$$

This is our chosen Gaussian bandwidth.

Now to calculate the similarities.

For image B, the distance is 2:

$$
s_{B|A} = e(-\frac{2^2}{2(2)^2})
$$
$$
= e^{-\frac{4}{8}} = e^{-0.5}
$$
$$
s_{B|A} \approx 0.6065
$$

For image C, the distance is 5:

$$
s_{C|A} = e^{-\frac{5^2}{2(2)^2}}
$$
$$
= e^{-\frac{25}{8}} = e^{-3.125}
$$
$$
s_{C|A} \approx 0.04394
$$

B has a much higher similarity than C because it is closer to A.

For them to represent a probability distribution over these two candidate neighbors, we must normalize them.

That means dividing each similarity by their total:

So:

$$
0.6065 + 0.04394 = 0.65044
$$

$$
p_{B|A} = \frac{0.6065}{0.65044}
$$
$$
p_{C|A} = \frac{0.04394}{0.65044}
$$

This gives approximately:

$$
p_{B|A} = 0.9324
$$
$$
p_{C|A} = 0.0676
$$

Now these are conditional probabilities.

Interpretation: Given reference image A, B receives approximately 93.24% of the probability among these two candidate neighbors.

#### <ins>Perplexity</ins>

Now how do we choose the Gaussian bandwidth $\sigma_i$?

- A small bandwidth makes the Gaussian narrow, emphasizing very close neighbors.
- A large bandwidth makes it wider, giving more distant neighbors meaningful similarity.

t-SNE addresses this using a parameter called perplexity.

Before introducing its mathematical definition, I want to establish one intuition:

If we increase the Gaussian bandwidth while keeping the distance fixed, what happens to the similarities of more distant points?

t-SNE needs a way to choose an appropriate Gaussian bandwidth for each reference point.

It uses **perplexity**.

Perplexity can be understood intuitively as the effective number of neighbors that t-SNE considers important around a particular point.

For example:

- Perplexity 5: a relatively small neighborhood.
- Perplexity 30: a broader neighborhood.
- Perplexity 50: a broader neighborhood still.

These are illustrative settings, not exact counts of neighbors that will be retained.

Imagine two MNIST images:

- Image A is surrounded by many similar handwritten digits.
- Image B is relatively isolated, with only a few nearby images.

Using exactly the same Gaussian bandwidth for both might not describe their local neighborhoods equally well.

Instead, t-SNE adjusts the bandwidth for each point to achieve a specified perplexity. It does this using a numerical search, commonly binary search.

Mathematically it is:

$$
Perp(P_i) = 2^{H(P_i)}
$$

where H(P_i) is the Shannon entropy of the conditional probability distribution around point $i$.

To understand, suppose we have two reference images.

Image A - Probability distributed among 10 neighbors

For simplicity, assume each neighbor has an equal probability:

$$
p_j = 0.1
$$

All 10 neighbors contribute equally to the neighborhood.

Image B - Probability concentrated on 2 neighbors

Suppose two neighbors have probabilities of 0.5 each, while the remaining neighbors have probabilities close to zero.

Most of the probability is concentrated on just two neighbors.

Therefore:

- Image A has a broader effective neighborhood.
- Image B has a narrower effective neighborhood.

<ins>**Introducing Entropy**</ins>

This is precisely what Shannon entropy measures: how spread out or concentrated a probability distribution is.

$$
H(P_i) = -\sum_jp_{j|i}log_2(p_{j|i})
$$

We use base-2 logarithms here, so entropy is measured in bits. Let's calculate it for Image A.

Since all 10 probabilities equal to 0.1:

$$
H(P_A) = -10(0.1log_20.1)
$$

Given:

$$
log_2(0.1) \approx -3.3219
$$

Therefore:

$$
H(P_A) \approx 3.3219
$$

And its perplexity is:

$$
Perp(P_A) = 2^{3.3219}
$$
$$
Perp(P_A) \approx 10
$$

This is why perplexity is interpreted as the effective number of neighbors.

What this means for t-SNE

Consider this table:

| Probability distribution $\qquad \qquad$ | Entropy | Perplexity |
|:---|:---:|---:|
| 10 equally likely neighbors | 3.322 | 10 |
| 4 equally likely neighbors | 2 | 4 |
| 2 equally likely neighbors | 1 | 2 |

The more evenly probability is distributed across neighbors, the higher the entropy and perplexity.

The more concentrated it is on a few neighbors, the lower the entropy and perplexity.

Note that perplexity is an effective neighborhood size, not a strict limit on how many points t-SNE considers.

What do we do when we want to get higher perplexity? Simply increase the Gaussian bandwidth $(\sigma_i)$.

The reasoning is simple:
1. Increasing $\sigma_i$ makes the Gaussian wider.
2. More distant points retain higher similarity values.
3. After normalization, probability becomes less concentrated among only the closest neighbors.
4. The effective neighborhood generally becomes broader.
5. Entropy and perplexity increase.

The relationship we're establishing is:

$$
\sigma_i \uparrow \quad \Rightarrow H(P_i) \uparrow \quad \Rightarrow Perp(P_i) \uparrow
$$

This is the general behavior for a fixed set of distances.

#### <ins>Joint Probabilities</ins>

Now we need to understand that, the conditional probability $p_{j|i}$ is not necessarily equal to $p_{i|j}$.

1. Conditional probabilities are directional

Suppose we have two MNIST images, $A$ and $B$.

We calculate:

$$
p_{B|A} = 0.8
$$

This means that, given $A$ as our reference image, $B$ has a high probability of being selected as its neighbor.

But suppose:

$$
p_{A|B} - 0.2
$$

This means that, when $B$ is the reference image, $A$ has a much lower probability of being selected.

These values can differ because each reference image has its own Gaussian bandwidth $\sigma_i$, adjusted to achieve the desired perplexity. We want a symmetric relationship between these two images.

2. Symmetrization

t-SNE achieves this by combining the two conditional probabilities

$$
p_{ij} = \frac{p_{j|i} + p_{i|j}}{2N}
$$

Here:

- $p_{j|i}$: probability of B given A.
- $p_{i|j}$: probability of A given B.
- N: total number of data points.
- p_{ij}: joint probability assigned to the pair.

Let's use a small example with $N = 100$.

Given:

$$
p_{B|A} = 0.8
$$
$$
p_{A|B} = 0.2
$$

Substitute:

$$
p_{AB} = \frac{0.8 + 0.2}{2(100)}
$$

Notice that:

$$
p_{AB} = p_{BA}
$$

The relationship is now symmetric.

Note that the division by $2N$ is part of the global normalization used in standard t-SNE. It ensures that all joint probabilities across distinct pairs sum to 1.

#### <ins>Student's t-distribution</ins>

Instead of using a Gaussian distribution to calculate similarities in the reduced space, t-SNE uses a Student's t-distribution with one degree of freedom.

This is also known as the Cauchy distribution

Its similarity function is:

$$
q_{ij} = \frac{(1 + ||y_i - y_j||^2)^{-1}}{\sum_{k \neq l}(1 + ||y_k - y_l||^2)^{-1}}
$$

Familiarize:

- $y_i$: position of point $i$ in 3D.
- $y_j$: position of another point in 3D
- $||y_i - y_j ||^2$: squared Euclidean distance between them.
- $q_{ij}$: normalized similarity in the reduced space.

Notice that the Gaussian exponential has been replace with:

$$
(1 + d^2)^{-1}
$$

This is the heavy-tailed similarity function.

The important difference is how quickly similarity decreases as distance increases.

Let's compare the two functions:

$$
\text{Gaussian: }e^{\frac{-d^2}{2}}
$$
$$
\text{Student's t: }\frac{1}{1 + d^2}
$$

For illustration, we'll use the same distance values.

Consider this table:

| $\qquad \qquad$ Distance $d$ | $\qquad \qquad$ Gaussian | $\qquad \qquad$ Student's t|
|:---|:---:|---:|
|0|1.0000|1.0000|
|1|0.6065|0.5000|
|2|0.1353|0.2000|
|3|0.0111|0.1000|
|5|0.000004|0.0385

Notice that at larger distances, Student's t-distribution retains considerably higher similarity values.

This allows points to spread farther apart in the reduced space, helping alleviate crowding.

Note that this does not mean t-SNE forces every point apart. The final arrangement depends on the optimization process and the original similarities.

#### <ins>KL Divergence</ins>

Recall the two probability distributions we've constructed:

- P: similarities between images in the original 64-dimensional space
- Q: similarities between their positions in the reduced 3-D space.

Notice that we used 64-dimensional space this time. We are simply going to visualize the information on the third layer of the network.

Where:

$$
784 \rightarrow 128 \rightarrow 64 \rightarrow 10
$$

64 is the dimensions of the output in the third layer.

We use KL divergence, formally known as Kullback-Leibler divergence. KL divergence measures how different two probability distributions are.

$$
D_{KL}(P||Q) = \sum_{i \neq j} p_{ij} log(\frac{p_{ij}}{q_{ij}})
$$

Where it is interpreted as:

$$
\text{t-SNE wants to minimize the difference between the original neighborhood relationships and the relationships in the 3-D visualization.}
$$

If the two distributions match perfectly:

$$
P = Q
$$

then:

$$
D_{KL}(P||Q) = 0
$$

Suppose we have two neighboring images, $A$ and $B$.

In the original 64-dimensional space, their joint probability is:

$$
p_{AB} = 08
$$

After placing them in 3-D, suppose their joint probability becomes:

$$
q_{AB} = 0.2
$$

The original space considers these images strongly associated, but the 3-D representation does not.

This is a discrepancy that t-SNE should try to correct. The KL divergence measures such discrepancies across all pairs of points.

Consider the formula:

$$
D_{KL}(P||Q) = \sum_{i \neq j}p_{ij}log(\frac{p_{ij}}{q_{ij}})
$$

Where:

- $p_{ij}$ - Original-space joint probability
- $q_{ij}$ - 3-D space joint probability
- $\frac{p_{ij}}{q_{ij}}$ - How different the two probabilities are
- $log(\frac{p_{ij}}{q_{ij}})$ - Logarithmic measure of that difference
- $\sum$ - Accumulates discrepancies across all pairs

An important property of this particular KL divergence is that it penalizes cases where $P$ assigns high probability to a pair but $Q$ assigns it low probability.

This is why t-SNE emphasizes preserving nearby relationships.

Let's calculate one contribution to the KL divergence.

Given:

$$
p_{AB} = 0.8
$$
$$
q_{AB} = 0.2
$$

The contribution is:

$$
p_{AB}log(\frac{p_{AB}}{q_{AB}})
$$

Substitute:

$$
= 0.8log(\frac{0.8}{0.2})
$$
$$
= 0.8log(4)
$$

Using the natural logarithm:

$$
= 0.8(1.3863)
$$
$$
\approx 1.1090
$$

Now what happens if $p_{AB} = q_{AB}$?

Suppose we have:

$$
p_{AB} = 0.5, \qquad \text{and} \qquad q_{AB} = 0.5
$$

Then calculate:

$$
p_{AB}log(\frac{p_{AB}}{q_{AB}})
$$
$$
p_{AB}log(\frac{0.5}{0.5})
$$
$$
p_{AB}log(1)
$$

Since:

$$
log(1) = 0
$$

we get $0$ when both $p_{AB}$ and $q_{AB}$ are equal.

It can be interpreted as the original and reduced representations assign exactly the same probability to this pair. Therefore, this pair contributes nothing to the KL divergence.

So the smaller the KL divergence, the closer the two distributions are in this sense.

Note that a zero contribution from one pair does not necessarily mean the entire KL divergence is zero. The complete divergence is zero only when the two probability distributions match across all pairs.

#### <ins>Optimization</ins>

What exactly are we trying to optimize?

Let us recall that we already have:

- $P$: represents similarities observations in the original high-dimensional space.
- $Q$: represents similarities between observations in the reduced, low-dimensional space.

We measure their difference using KL divergence:

$$
C = D_{KL}(P||Q)
$$

Here, $C$ is our cost function.

Optimization is the process of finding values for certain variables that minimize or maximize a mathematical function.

In our case, we want to minimize $C$.

Basically:

$$
\text{Find coordinates that minimize }D_{KL}(P||Q) 
$$

We are not changing the original MNIST images, the neural network weights, or the 64-dimensional activation vectors.

We are changing the coordinates of the observations in the new three-dimensional space.

For example, suppose we have three observations:

$$
Y = \begin{bmatrix}
1 && 2 && 3 \\
4 && 5 && 6 \\
7 && 8 && 9
\end{bmatrix}
$$

Each row represents one observation's 3-D coordinates.

We simple need to find better coordinates:

$$
Y_{initial} \rightarrow Y_{optimized}
$$

As those coordinates change, the distance between observations change. Consequently, their similarities and the distribution $Q$ change too.

The original distribution $P$, however, stays fixed.

Now how do we find better coordinates?

We use gradient descent.

Recall that we want:

$$
C = D_{KL}(P||Q)
$$

- $P$ contains the similarities between MNIST observations in the original 64-dimensional space.
- $Q$ contains the similarities between those same observations in the reduced 3-D space
- $Y$ contains the 3-D coordinates that we want to optimize.

We want to find the coordinates $Y$ that makes $Q$ resemble $P$ as closely as possible.

In t-SNE, we calculate how the KL divergence changes with respect to each point's coordinates:

$$
\frac{\partial C}{\partial y_i} = 4 \sum_j (p_{ij} - q_{ij})\frac{y_i - y_j}{1 + ||y_i - y_j||^2}
$$

- $p_{ij}$: Similarity between points in the original space
- $q_{ij}$: Similarity between points in the reduced space
- $p_{ij} - q_{ij}$: Difference between the two similarities
- $y_i - y_j$: Direction and displacement between points in 3-D
- $1 + ||y_i - y_j||^2$: Student-t distance adjustment

The gradient combines these differences across the other observations to determine how a point should move.

Let's isolate one pair off observations first, $i$ and $j$.

There are two important cases.

Case A: $p_{ij} > q_{ij}$

The original space considers these observations more similar than the 3-D space does.

For example:

$$
p_{ij} = 0.08, \qquad \qquad q_{ij} = 0.02
$$

The difference is positive.

The gradient-descent update pushes the observations toward each other, increasing their low-dimensional similarity.

Case B: $p_{ij} < q_{ij}$

The 3-D space considers these observations more similar than the original space does.

For example:

$$
p_{ij} = 0.01, \qquad \qquad q_{ij} = 0.06
$$

The difference is negative.

The update pushes the observations away from each other, decreasing their low-dimensional similarity.

This is the central intuition behind t-SNE optimization: it adjusts the coordinates to correct the differences between $P$ and $Q$.

The update follows the same principles as updating the weights in the neural network itself:

$$
Y^{(t+1)} = Y^{(t)} - \eta \nabla_{Y}C
$$

- $Y^{t}$ is the current set of 3-D coordinates.
- $\nabla_{Y}C$ contains the gradients for all coordinates.
- $\eta$ is the learning rate.
- $Y^{(t+1)}$ is the updated set of coordinates.

This process repeats:

1. Calculate distances between the 3-D points.
2. Calculate the low-dimensional similarities $Q$.
3. Compare $Q$ with the fixed similarities $P$.
4. Calculate gradients.
5. Update the coordinates.
6. Repeat until the optimization stopping condition is reached.

The points are not optimized independently. Each point's gradient depends on its relationships with the other points.

#### <ins>Applying t-SNE</ins>

Now to actually apply the concept altogether. We start with the 64-dimensional vector in `a2`.

The neural network architecture that we had is:

$$
784 \rightarrow 128 \rightarrow 64 \rightarrow 10
$$

The second hidden layer calculates:

$$
z_2 = aW_2 + b_2
$$
$$
a_2 = ReLU(z_2)
$$

Recall that ReLU is:

$$
ReLU(x) = max(0,x)
$$

It replaces negative activation values with zero.

For every MNIST image, the network produces a vector containing 64 activation values.

Let's call four observations A, B, C and D.

For simplicity, our illustrative vectors have only three nonzero components. The remaining 61 components are zero.

$$
A = \begin{bmatrix} 0.2, \\ 0.1, \\ 0, \\ 0, \\ \dots, \\ 0 \end{bmatrix}
$$
$$
B = \begin{bmatrix} 0.3, \\ 0.1, \\ 0, \\ 0, \\ \dots, \\ 0 \end{bmatrix}
$$
$$
C = \begin{bmatrix} 1.2, \\ 1.0, \\ 0, \\ 0, \\ \dots, \\ 0 \end{bmatrix}
$$
$$
D = \begin{bmatrix} 1.3, \\ 1.0, \\ 0, \\ 0, \\ \dots, \\ 0 \end{bmatrix}
$$

We can combine these vectors into a matrix:

$$
X = \begin{bmatrix}
A \\
B \\
C \\
D
\end{bmatrix}
$$

Its dimensions are:

$$
X \in \mathbb{R}^{4 \times 64}
$$

Four observations, each described by 64 features.

Now to Euclidean distance, we know that:

$$
d(A, B) = \sqrt{\sum_{k=1}^{64}(A_k - B_k)^2}
$$

This is the 64-dimensional extension of the Pythagorean theorem.

Let's calculate the distance between $A$ and $B$.

$$
d(A, B) = \sqrt{(0.2-0.3)^2+(0.1-0.1)^2+0^2+\cdots+0^2}
$$
$$
= \sqrt{(-0.1)^2 + 0^2}
$$
$$
= 0.1
$$

Now compare $A$ and $C$:

$$
d(A, C) = \sqrt{(0.2 - 1.2)^2+(0.1 - 1.0)^2}
$$
$$
= \sqrt{1 + 0.81}
$$
$$
= 1.3454
$$

Now suppose we have these results:

| Pair $\qquad \qquad \qquad \qquad$ | $\qquad \qquad \qquad$ Euclidean distance |
|:---|---:|
| A-B |0.1000|
| A-C |1.3454|
| A-D |1.4213|
| B-C |1.2728|
| B-D |1.3454|
| C-D |0.1000|

Notice that $A$ and $B$ are close, and $C$ and $D$ are close. 

We have discovered two pairs of nearby observations.

Now for Gaussian distribution, we know that:

$$
w_{j|i} = e(-\frac{||x_i - x_j||^2}{2\sigma_i^2})
$$

Remember that a larger $\sigma_i$ makes the Gaussian distribution wider. This means distant observations retain more similarity.

While a smaller $\sigma_i$ makes the distribution narrower, emphasizing nearby observations.

For this numerical demonstration, we'll use:

$$
\sigma = 0.5
$$

This is a fixed illustrative bandwidth. Actual t-SNE chooses an individual bandwidth for each observation using a binary search to match a target perplexity. 

Calculating Gaussian similarity

For $A$ and $B$:

$$
d(A, B) = 0.1
$$

Substitute:

$$
w_{B|A} = e(-\frac{0.1^2}{2(0.5)^2})
$$
$$
= e(-\frac{0.01}{0.5})
$$
$$
= e(-0.02)
$$
$$
w_{B|A} = 0.9802
$$

Now $A$ and $C$:

$$
w_{C|A} = e(-\frac{1.3454^2}{0.5})
$$
$$
= e(-3.62)
$$
$$
w_{C|A} = 0.0268
$$

Compare:

| Pair | Distance | $\qquad \qquad$ Gaussian similarity |
|:---|:---:|---:|
| A-B |0.1000|0.9802|
| A-C |1.3454|0.0268|

The nearby observation receives a much more higher similarity.

Now the conditional probabilities, what we only have is simple the similarities, not the probabilities yet.

For a particular reference observation A, we need the probabilities of finding its neighbors.

The equation is:

$$
p_{j|i} = \frac{w_{j|i}}{\sum_{k \neq i}w_{k|i}}
$$

The denominator adds the similarities between $A$ and every other observation.

For $A$, our Gaussian weights are:

$$
\begin{bmatrix} 0.980199, \\ 0.026783, \\ 0.017597 \end{bmatrix}
$$

Their sum is:

$$
0.980199 + 0.026783 + 0.017597 = 1.024579
$$

Now divide each weight by that sum.

$$
p_{B|A} = \frac{0.980199}{1.024579}
$$
$$
p_{B|A} = 0.956684
$$

Similarly:

$$
p_{C|A} = 0.026140
$$
$$
p_{D|A} = 0.017175
$$

Therefore:

$$
P_A = \begin{bmatrix} 0.956684, \\ 0.026140, \\ 0.017175 \end{bmatrix}
$$

Check the sum:

$$
0.956684 + 0.026140 + 0.017175 \approx 1
$$

Each observation has its own conditional probability distribution, and each distribution sums to one. 

Now for Shannon entropy, we need to measure how spread out the probability is:

$$
H(P_i) = -\sum_j p_{j|i} log_2 (p_{j|i})
$$

Entropy measures uncertainty or spread in a probability distribution.

For observation $A$:

$$
H(P_A) = -\sum_j p_{j|A}log_2(p_{j|A})
$$

Substitute:

$$
H(P_A) = -\begin{bmatrix} 0.956684 log_2(0.956684) + 0.026140 log_2(0.026140) + 0.017175 log_2(0.017175)\end{bmatrix}
$$
$$
H(P_A) = 0.299260 \text{ bits}
$$

This is relatively low because most of the probability is concentrated on $B$.

Now comes perplexity, which will interpret the entropy as an effective neighborhood size.

$$
Perp(P_i) = 2^{H(P_i)}
$$

For A:

$$
Perp(P_A) = 2^{0.299260}
$$
$$
Perp(P_A) = 1.230513
$$

This means the distribution has an effective neighborhood size of approximately 1.23 observations.

Now for joint probabilities, where it makes the relationships symmetric.

Since we already have conditional probabilities, in which we arrive toward the problem of:

$$
p_{B|A} \neq p_{A|B}
$$

We therefore introduce symmetry to these probabilities:

$$
p_{ij} = \frac{p_{j|i} + p_{i|j}}{2N}
$$

Here, $N = 4$, because our demonstration has four observations.

For $A$ and $B$:

$$
p_{AB} = \frac{0.956684 + 0.936962}{2(4)}
$$
$$
= \frac{1.893646}{8}
$$
$$
p_{AB} = 0.236706
$$

Now the result is symmetric:

$$
p_{AB} = p_{BA}
$$

Now we have:

Joint probability matrix $P$

$$
P \approx \begin{bmatrix}
0 && 0.236706 && 0.006468 && 0.004294 \\
0.236706 && 0 && 0.009359 && 0.006468 \\
0.006468 && 0.009359 && 0 && 0.236706 \\
0.004294 && 0.006468 && 0.236706 && 0 
\end{bmatrix}
$$

This is our reference distribution. We call it P, and it stays fixed during t-SNE optimization. 

Now we get to Student-t distribution, where we will calculate similarities in 3-D.

This is where dimensionality reduction comes in. We need to represent the same four observations using three coordinates instead of 64.

Let's initialize some illustrative 3-D coordinates:

$$
Y = \begin{bmatrix}
0 && 0 && 0 \\
0.2 && 0.1 && 0 \\
1.0 && 0.7 && 0.2 \\
1.2 && 0.8 && 0.1
\end{bmatrix}
$$

Each row is one observation's position in 3-D

Notice that these are not the original activations. They are new coordinates that t-SNE will optimize. 

For the low-dimensional space, t-SNE uses:

$$
s_{ij} = \frac{1}{1 + ||y_i - y_j||^2}
$$

Then normalizes:

$$
q_{ij} = \frac{s_{ij}}{\sum_{k \neq l}s_{kl}}
$$

Calculating the similarity between $A$ and $B$.

$$
y_A = \begin{bmatrix} 0, \\ 0, \\ 0, \end{bmatrix}
$$
$$
y_B = \begin{bmatrix} 0.2, \\ 0.1, \\ 0, \end{bmatrix}
$$

The squared distance is:

$$
||y_A - y_B||^2 = (-0.2)^2 + (-0.1)^2
$$
$$
= 0.04 + 0.01 = 0.05
$$

Therefore:

$$
s_{AB} = \frac{1}{1 + 0.05}
$$
$$
s_{AB} = 0.952381
$$

After normalization:

$$
q_{AB} = 0.135866
$$

Compare this with the original joint probability:

$$
p_{AB} = 0.236706
$$
$$
q_{AB} = 0.135866
$$

The 3-D representation currently assigns less probability to the A-B relationship than the original representation does.

Now finally, we get to KL divergence; where it measures how different $P$ and $Q$ are

Since we already have $P$ and $Q$, we need a mathematical measure of their difference.

$$
D_{KL}(P||Q) = \sum_{i \neq j}p_{ij}log(\frac{p_{ij}}{q_{ij}})
$$

Let's use the A-B pair to understand one contribution.

$$
p_{AB} = 0.236706
$$
$$
q_{AB} = 0.135866
$$

Its contribution to the KL divergence is:

$$
0.236706 log(\frac{0.236706}{0.135866})
$$
$$
\approx 0.1317
$$

This is one contribution. The complete KL divergence adds the contributions from all ordered pairs.

For our four-point example:

$$
D_{KL}(P||Q) = 0.415899
$$

We want to reduce this value.

t-SNE uses $D_{KL}(P||Q)$, which particularly penalizes cases where an original-space neighbor receives too little probability in the reduced space.

Then optimization, where we correct the 3-D coordinates.

$$
C = D_{KL}(P||Q)
$$

We want to minimize $C$.

What we want to get is:

$$
\frac{\partial C}{\partial y_i} = 4 \sum_j(p_{ij} - q_{ij})\frac{y_i - y_j}{1 + ||y_i - y_j||^2}
$$

This is basically the same process as our backpropagation in our neural network itself which updates its own parameters.

Now if $p_{ij} > q_{ij}$; the original space considers the observations more similar. the update attracts them. While if $p_{ij} < q_{ij}$; the 3-D space considers them more similar, and pushes them apart.

Using the values from our example, the gradient for $A$ is:

$$
\nabla_{y_{A}}C = \begin{bmatrix}
0.067141 \\
0.060196 \\
0.021205
\end{bmatrix}
$$

Then use gradient-descent:

$$
y_A^{new} = y_A^{old} - \eta \nabla_{y_{A}}C
$$

Supposing that $\eta = 0.5$:

$$
y_A^{new} = \begin{bmatrix}
-0.033570 \\
-0.060196 \\
-0.021205
\end{bmatrix}
$$

Then repeat the entire process until the adjustments slowly replicates the relationship of the high dimensional data into a smaller one.


On [commit `0bde012`](https://github.com/Fitzschh/Neural-Networks/commits/0bde012) in `tsne_visualization.py`.

The entire code for the visualization:

```
import numpy as np
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE

from model_io import load_model


M, b, M2, b2, OL, b3 = load_model("model3.2")

with open("images/t10k-images-idx3-ubyte", "rb") as file:
    images = np.frombuffer(file.read(), dtype=np.uint8, offset=16)

with open("images/t10k-labels-idx1-ubyte", "rb") as file:
    labels = np.frombuffer(file.read(), dtype=np.uint8, offset=8)

num_images = 1000

images = images[:num_images * 784]
labels = labels[:num_images]

images = images.astype(np.float32) / 255.0

images = images.reshape(num_images, 784)

z = images @ M.T + b

a = np.maximum(0, z)

z2 = a @ M2.T + b2

a2 = np.maximum(0, z2)

tsne = TSNE(n_components=3, perplexity=30, learning_rate="auto", init="pca", max_iter=1000, random_state=42)

X_embedded = tsne.fit_transform(a2)

fig = plt.figure(figsize=(12, 9))

ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(X_embedded[:, 0], X_embedded[:, 1], X_embedded[:, 2], c=labels, cmap="tab10", s=12, alpha=0.7)

ax.set_title("MNIST 3D t-SNE Visualization")

ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.set_zlabel("t-SNE Dimension 3")

legend = ax.legend(*scatter.legend_elements(), title="Digit")

ax.add_artist(legend)

plt.tight_layout()

plt.savefig("graphs/mnist_tsne_3d_a2_model3.2.png", dpi=300)

plt.show()
```

As for the visualization:

Starting with Model 3.2 with 10k Images

![Model 3.2 10k](graphs/mnist_tsne_3d_a2_model3.2_10k_images.png)

As we can see the digits have grouped themselves into specific areas after forward propagation.

Now we also observe the graphs of Model 3.2 with 5k and 1k Images instead.

![Model 3.2 5k](graphs/mnist_tsne_3d_a2_model3.2_5k_images.png) ![Model 3.2 1k](graphs/mnist_tsne_3d_a2_model3.2.png)

Obviously, we can see a clear difference between a t-SNE representation with lesser sample images than the one with greater sample images.


Now we should also do a side by side comparison with Model 3.2 and Model 1.1

![Model 3.2 10k](graphs/mnist_tsne_3d_a2_model3.2_10k_images.png) ![Model 1.1 10k](graphs/mnist_tsne_3d_a2_model1.1_10k_images.png)

As you can see, there is a clear difference between the two, even with a small difference in accuracy in terms of performance; there is significant change depending on how the network was trained.

To finalize the project

Here is a comparison of both a raw input t-SNE representation and a processed digit t-SNE representation in Model 3.2

![Model 3.2 10k](graphs/mnist_tsne_3d_a2_model3.2_10k_images.png) ![Model 3.2 10k](graphs/mnist_tsne_3d_images_model3.2_10k_images_raw_inputs.png)


Some might expect raw inputs to be scattered around randomly, which is valid. But it should be noted that, despite raw inputs; they still form distinct shapes that could classify them into groups, just most of the time the incorrect ones. Which is why we need the network to generalize the similarities of the digits. 

### <ins>Remarks</ins>

#### <ins>Conclusion</ins>

After the painstaking derivation of the mathematics behind artificial intelligence. We have successfully created a program, to think. Although not entirely the same, which is why it is still called artificial intelligence. We have reached a milestone in the field of computer science, and we have learned the fundamental frameworks of modern ML/AI workflows. The field is still deep enough for you to dive, the concepts stated in this project are simply the introduction to what benchmarking models in LLMs can do. 

We have confirmed the mathematics in which artificial intelligence runs, and also understood why ML/AI needs such computing power for efficiency and productivity in terms of calculations.

