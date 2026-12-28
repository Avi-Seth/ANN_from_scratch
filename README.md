# ANN From Scratch
Attempt at understanding and replicating a neural network by building one completely from scratch in pure Python, without ANY libraries (including AI libraries or math libraries). e^x is approximated with a 30-term Taylor series and evaluated using synthetic division. The goal of the project is to learn, not to produce a practical industry tool.

## How it works

```python
net = CSN_NeuralNetwork("baseline", [5, 4, 3, 2], ["A", "B"])
net.train(batch, labels, 0.1)   # one gradient descent step
net.test([0, 0, 1, 1, 1])       # forward pass, returns activations + label
```

- Layers are defined by a list of sizes
- Weights and biases are nested Python lists
- Training uses backpropagation with MSE
- Run the demo with `python3 nn.py`

## Does it learn?

Yes, on a small example (the 9 samples in `nn.py`). The sample `[1, 0, 0, 0, 1]` belongs to A. Before training, the network scores A and B the same (0.95 each). After 300 training steps with step size 0.1, it scores A 1.00 and B 0.00. This sample is part of the training data, so it shows that the training works, not that the network handles new data.

## Known limitations and bugs

I am aware of a few things that are broken or limited here. I might not fix them, because the goal was to understand the math, not to ship polished software:

- My Taylor series sigmoid falls apart for inputs below about -8
- The hidden layers have no activation function, so the network is strictly a linear model.
- All weights start at 0.5, so hidden neurons are identical clones of each other and stay that way.
- Pure Python loops, so it is slow. Do not use heavy datasets.
- `test()` crashes when the predicted label is not the first one, and it cannot report ties.

## Contributions and AI use

I wrote all the code in this repository (nn.py) myself, without AI assistance. This README was drafted with help from Claude Opus (Anthropic), fully checked and edited by me for correctness.

## License

GPL-3.0
