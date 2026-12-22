// Portfolio project (course 'dl'): handwritten-digit classifier from scratch, with augmentation and a deployable inference function.
export default {
  id: 'proj-image-classifier',
  course: 'dl',
  title: 'Handwritten digit classifier: from a numpy network to a deployable model',
  domain: 'technology',
  level: 'Intermediate',
  minutes: 150,
  roles: ['Machine learning engineer', 'Computer vision engineer', 'Data scientist'],
  skills: [
    'Implementing softmax, cross-entropy and backpropagation by hand',
    'Verifying gradients numerically before trusting a training loop',
    'Mini-batch stochastic gradient descent',
    'Data augmentation and robustness testing',
    'Benchmarking against simple baselines',
    'Confusion-matrix error analysis',
    'Packaging a model with metadata and validated inference',
  ],
  trend: `Image classification sits inside document processing, quality inspection, retail shelf monitoring and medical imaging triage. Most teams now fine-tune a pretrained network rather than train from zero, but interviews and code reviews still expect you to know what the framework does underneath, and the surrounding work (augmentation, baselines, error analysis, input validation) is the same at any scale.`,
  brief: `You join the document-automation team of a logistics company. Delivery drivers photograph handwritten forms, and a pilot wants to read one handwritten digit per box before moving to full forms. Priya, the engineering manager, gives you a scoped brief:

1. Build a classifier for 8×8 greyscale digit images and show it beats simple baselines.
2. Show that it still works when the digit is not perfectly centred, because real crops never are.
3. Explain where it fails, with a confusion matrix, so the product team knows which mistakes to expect.
4. Hand over an **inference function** that the backend team can call safely: it validates its input, returns a confidence, and flags low-confidence images for a person to check.

You will write the network in numpy so that every gradient is visible, then compare it with scikit-learn. In a real job you would build the same pipeline in PyTorch: an nn.Module in place of forward(), autograd in place of backward(), a DataLoader with torchvision transforms in place of augment(), and, for real photographs, a pretrained backbone such as a ResNet with a new final layer (transfer learning). Nothing you do here is wasted; it is what those tools automate.

**Deliverable:** the code, a table of test accuracy for each model on centred and shifted digits, the three most common confusions with a sentence on each, and the exported model with its inference function.`,
  data: `scikit-learn's bundled digits dataset (load_digits): 1,797 images of handwritten digits 0 to 9, each 8×8 pixels with intensities from 0 to 16, flattened to 64 features. It ships with the library, so nothing is downloaded. You divide by 16 so inputs lie in [0, 1], and make a stratified 75/25 split with random_state=0: 1,347 training and 450 test images, with every digit in the same proportion in both.`,
  steps: [
    { h: 'Step 1: Load, scale and split', md: `Write **load_split(seed=0)** that loads the digits, divides the pixel values by 16, and returns train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed), that is (X_train, X_test, y_train, y_test). Write **one_hot(y, k=10)** that turns integer labels into an (n, k) matrix with a single 1 per row. Create the four arrays at the top level.

Why stratify? With ten classes and 450 test images, an unlucky random split can leave one digit under-represented, and its accuracy then swings by several points from seed to seed. A senior reviewer checks that the class counts in the test set match the full data before reading any accuracy number.`,
      starter: `import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def load_split(seed=0):
    pass

def one_hot(y, k=10):
    pass

X_train, X_test, y_train, y_test = load_split()
`,
      tests: `import numpy as np
assert X_train.shape == (1347, 64) and X_test.shape == (450, 64), (X_train.shape, X_test.shape)
assert X_train.max() <= 1.0 and X_train.min() >= 0.0 and X_train.max() == 1.0, 'divide by 16'
assert np.bincount(y_test).min() >= 43 and np.bincount(y_test).max() <= 46, 'stratify on y'
Y = one_hot(np.array([3, 0, 9]))
assert Y.shape == (3, 10) and Y[0, 3] == 1 and Y[2, 9] == 1 and Y.sum() == 3
assert one_hot(np.array([1, 2]), k=4).shape == (2, 4)
print('All tests passed!')
`,
    },
    { h: 'Step 2: Softmax network, forward pass and loss', md: `The network is 64 → 64 → 10: one ReLU hidden layer and a softmax output that turns ten scores into ten probabilities.

~~~text
z1 = X W1 + b1      a1 = ReLU(z1)        (n, 64)
z2 = a1 W2 + b2     probs = softmax(z2)  (n, 10)
loss = mean over rows of −log probs[i, y_i]
~~~

Write:

- **init_params(sizes=(64, 64, 10), seed=0)**: He initialisation, W_i from rng.normal(0, sqrt(2 / fan_in), (fan_in, fan_out)) with one generator, layer by layer; zero biases. Keys 'W1', 'b1', 'W2', 'b2'.
- **softmax(Z)**: subtract each row's maximum before exponentiating. Mathematically this changes nothing; numerically it stops exp(1000) from overflowing to infinity.
- **forward(P, X)**: returns (probs, cache) with cache = (X, z1, a1).
- **cross_entropy(probs, y)**: the mean negative log-probability of the true class, adding 1e-12 inside the log.

Sanity check that reviewers ask for: an untrained 10-class model should have a loss near log(10) ≈ 2.30. If your first loss is 15 or NaN, something is wrong before training even starts.`,
      starter: `def init_params(sizes=(64, 64, 10), seed=0):
    pass

def softmax(Z):
    return Z

def forward(P, X):
    pass

def cross_entropy(probs, y):
    pass
`,
      tests: `import numpy as np
P = init_params()
assert P['W1'].shape == (64, 64) and P['W2'].shape == (64, 10) and np.all(P['b1'] == 0)
assert abs(P['W1'].std() - np.sqrt(2 / 64)) < 0.02, 'He initialisation'
S = softmax(np.array([[1000.0, 1000.0, 0.0], [1.0, 2.0, 3.0]]))
assert np.all(np.isfinite(S)) and np.allclose(S.sum(axis=1), 1)
assert np.allclose(S[0], [0.5, 0.5, 0.0]) and np.allclose(S[1], np.exp([1, 2, 3]) / np.exp([1, 2, 3]).sum())
probs, cache = forward(P, X_train)
assert probs.shape == (1347, 10) and len(cache) == 3 and cache[1].shape == (1347, 64)
l0 = cross_entropy(probs, y_train)
assert 2.0 < l0 < 3.2, l0
assert abs(cross_entropy(np.eye(3), np.array([0, 1, 2]))) < 1e-9
print('All tests passed!')
`,
    },
    { h: 'Step 3: Backpropagation, gradient check and training', md: `For softmax with cross-entropy the output error is simply probs − one_hot(y), divided by n because the loss is a mean. From there:

~~~text
d2 = (probs − Y) / n
dW2 = a1ᵀ d2        db2 = column sums of d2
d1 = (d2 W2ᵀ) * [z1 > 0]
dW1 = Xᵀ d1         db1 = column sums of d1
~~~

Write **backward(P, cache, probs, y)** returning a dict of gradients with the same keys and shapes as P. The tests compare it with finite differences, (loss(w + ε) − loss(w − ε)) / 2ε. Never skip this check on hand-written gradients: a wrong sign still lets the loss move, and the bug hides for days.

Then write **train(X, y, epochs=30, batch_size=32, lr=0.1, hidden=64, seed=0)**: initialise with init_params((X.shape[1], hidden, 10), seed); use a second generator np.random.default_rng(seed + 1) to permute the rows each epoch; step through mini-batches applying P[k] −= lr · grad[k]; after each epoch append the full-data training loss to a history list. Return (P, history). Also write **accuracy(P, X, y)**.

Expect about 97% test accuracy. Mini-batches matter here for the same reason they matter on a GPU cluster: many cheap, noisy steps beat a few exact ones.`,
      starter: `def backward(P, cache, probs, y):
    return {k: np.zeros_like(v) for k, v in P.items()}

def train(X, y, epochs=30, batch_size=32, lr=0.1, hidden=64, seed=0):
    P = init_params((X.shape[1], hidden, 10), seed)
    return P, []

def accuracy(P, X, y):
    return 0.0
`,
      tests: `import numpy as np
P = init_params((64, 8, 10), seed=3)
Xs, ys = X_train[:6], y_train[:6]
probs, cache = forward(P, Xs)
g = backward(P, cache, probs, ys)
assert set(g) == set(P) and all(g[k].shape == P[k].shape for k in P)
eps = 1e-5
for k, idx in [('W1', (10, 2)), ('W1', (30, 5)), ('b1', (3,)), ('W2', (4, 7)), ('b2', (9,))]:
    old = P[k][idx]
    P[k][idx] = old + eps; lp = cross_entropy(forward(P, Xs)[0], ys)
    P[k][idx] = old - eps; lm = cross_entropy(forward(P, Xs)[0], ys)
    P[k][idx] = old
    num = (lp - lm) / (2 * eps)
    assert abs(num - g[k][idx]) < 1e-6 + 1e-4 * abs(num), (k, idx, num, g[k][idx])
P, hist = train(X_train, y_train)
assert len(hist) == 30 and hist[-1] < 0.25 * hist[0], hist[:3]
acc = accuracy(P, X_test, y_test)
assert acc > 0.95, acc
P2, h2 = train(X_train, y_train)
assert np.allclose(P2['W1'], P['W1']), 'training must be reproducible for a fixed seed'
print('All tests passed!')
`,
    },
    { h: 'Step 4: Augmentation and a robustness test', md: `Clean test accuracy says little about real crops. Shift every test digit by one pixel and an MLP trained on centred digits typically falls from about 97% to under 50%: it has learned "ink at pixel 27", not "a loop on top of a stroke". Convolutional networks are less sensitive by design, but they are still trained with augmentation in practice.

Write:

- **shift(X, dx, dy)**: reshape rows to 8×8 images and move the content dx pixels right (negative: left) and dy pixels down (negative: up), filling the uncovered edge with zeros. Content pushed past the edge is lost.
- **SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]** and **augment(X, y)**: stack shift(X, dx, dy) for every pair in SHIFTS and repeat y to match, giving five times the rows.
- **shifted_accuracy(P, X, y)**: mean accuracy over the four non-zero shifts.

Train one model on the original rows and one on the augmented rows (15 epochs is enough, since each epoch is five times longer). Augment only the training set. A reviewer will reject a pull request that augments before splitting, because shifted copies of a test image would then sit in training.`,
      starter: `SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]

def shift(X, dx, dy):
    return X

def augment(X, y):
    return X, y

def shifted_accuracy(P, X, y):
    return accuracy(P, X, y)
`,
      tests: `import numpy as np
img = np.zeros((1, 64)); img[0, 2 * 8 + 3] = 1.0
assert shift(img, 1, 0).reshape(8, 8)[2, 4] == 1 and shift(img, 1, 0).sum() == 1
assert shift(img, 0, 1).reshape(8, 8)[3, 3] == 1
assert shift(img, -1, -1).reshape(8, 8)[1, 2] == 1
edge = np.zeros((1, 64)); edge[0, 7] = 1.0
assert shift(edge, 1, 0).sum() == 0, 'content pushed past the edge is lost'
assert np.array_equal(shift(X_test, 0, 0), X_test)
Xa, ya = augment(X_train, y_train)
assert Xa.shape == (5 * 1347, 64) and np.array_equal(ya[:1347], y_train) and np.array_equal(ya[1347:2694], y_train)
P, _ = train(X_train, y_train)
Pa, _ = train(Xa, ya, epochs=15)
plain, robust = shifted_accuracy(P, X_test, y_test), shifted_accuracy(Pa, X_test, y_test)
assert plain < 0.65, plain
assert robust > 0.88, robust
assert accuracy(Pa, X_test, y_test) > 0.95
print('All tests passed!')
`,
    },
    { h: 'Step 5: Baselines and error analysis', md: `A neural network has to earn its place. Write **compare_models(X_train, y_train, X_test, y_test, P)** returning a dict of test accuracies: 'numpy_mlp' (your trained P), 'logreg' (LogisticRegression(max_iter=2000)) and 'sklearn_mlp' (MLPClassifier(hidden_layer_sizes=(64,), solver='lbfgs', max_iter=500, random_state=0)).

On centred 8×8 digits all three land within about two points of each other, and logistic regression is a strong baseline. That is a real finding, not a failure: if the product only ever saw centred digits, the simplest model would win on cost and explainability. Your augmented network wins on shifted inputs, which is the case the product actually faces.

Then write **top_confusions(cm, k=3)**: given a confusion matrix (rows are true labels, columns predictions), return the k largest off-diagonal cells as (true, predicted, count) tuples, largest count first, ties broken by smaller true label and then smaller predicted label.

Look at the images behind the top cells. Typical pairs on this dataset involve 8, 1, 9 and 3, digits whose strokes overlap at this resolution. Error analysis decides the next action: more data for those classes, a higher review threshold, or a better model.`,
      starter: `from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix

def compare_models(X_train, y_train, X_test, y_test, P):
    return {}

def top_confusions(cm, k=3):
    return []
`,
      tests: `import numpy as np
cm = np.array([[5, 2, 0], [0, 6, 3], [2, 0, 4]])
assert top_confusions(cm, k=3) == [(1, 2, 3), (0, 1, 2), (2, 0, 2)], top_confusions(cm)
assert top_confusions(np.eye(3, dtype=int)) == []
P, _ = train(X_train, y_train)
r = compare_models(X_train, y_train, X_test, y_test, P)
assert set(r) == {'numpy_mlp', 'logreg', 'sklearn_mlp'}
assert all(v > 0.93 for v in r.values()), r
assert abs(r['numpy_mlp'] - accuracy(P, X_test, y_test)) < 1e-12
cm = confusion_matrix(y_test, forward(P, X_test)[0].argmax(axis=1))
top = top_confusions(cm)
assert len(top) == 3 and top[0][2] == max(cm[i, j] for i in range(10) for j in range(10) if i != j)
print('All tests passed!')
`,
    },
    { h: 'Step 6: Export the model and a safe inference function', md: `The backend team will not import your notebook. They need an artifact and a function with a contract.

Write **export_model(P, version='1.0.0')** returning a JSON-serialisable dict: 'version', 'input_shape' [8, 8], 'pixel_max' 16.0, 'classes' [0, ..., 9] and 'params' (each array converted with .tolist()). Storing the preprocessing constant with the weights is the point: the most common production bug in image models is a mismatch between training and serving preprocessing.

Write **predict_digit(model, image, review_below=0.6)**. It accepts raw pixel values 0 to 16, as a flat list of 64 or an 8×8 nested list, and:

1. raises ValueError if the shape is not (64,) or (8, 8), if any value is NaN or infinite, or if any value is outside 0 to pixel_max;
2. scales by pixel_max, runs forward(), and returns {'label', 'confidence', 'needs_review', 'version'}, where needs_review is True when the confidence is below review_below.

A senior engineer checks three things in review: that bad input fails loudly with a clear message instead of returning a confident wrong answer, that the version travels with every prediction so a complaint can be traced to a model, and that a JSON round trip gives identical predictions.`,
      starter: `import json

def export_model(P, version='1.0.0'):
    return {}

def predict_digit(model, image, review_below=0.6):
    return {'label': 0, 'confidence': 1.0, 'needs_review': False, 'version': '0'}
`,
      tests: `import json, numpy as np
Xa, ya = augment(X_train, y_train)
Pa, _ = train(Xa, ya, epochs=15)
m = json.loads(json.dumps(export_model(Pa, version='2.1.0')))
assert m['pixel_max'] == 16.0 and m['input_shape'] == [8, 8] and m['classes'] == list(range(10))
expected = forward(Pa, X_test)[0].argmax(axis=1)
got = [predict_digit(m, X_test[i] * 16)['label'] for i in range(50)]
assert got == list(expected[:50]), 'round trip must not change predictions'
r = predict_digit(m, (X_test[0] * 16).reshape(8, 8).tolist())
assert r['label'] == expected[0] and r['version'] == '2.1.0' and 0 < r['confidence'] <= 1
assert bool(predict_digit(m, X_test[0] * 16, review_below=1.01)['needs_review']) is True
for bad in [np.zeros(63), np.full(64, np.nan), np.full(64, 20.0), -np.ones(64), np.zeros((4, 16))]:
    try:
        predict_digit(m, bad); raise AssertionError(f'should reject {bad.shape}')
    except ValueError:
        pass
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Shows the gradient check passing and explains why a hand-written backward pass is not trusted without it.',
    'Reports test accuracy for all three models on centred and on shifted digits in one table, and draws a cost-aware conclusion rather than "the neural network wins".',
    'Augments only the training data and explains why augmenting before the split leaks test images into training.',
    'Names the top three confusions, shows example images, and proposes a concrete next action for each.',
    'Documents the inference contract: accepted input, preprocessing, errors raised, the review threshold and the model version.',
    'Explains how each step maps to PyTorch (nn.Module, autograd, DataLoader, torchvision transforms) and when transfer learning from a pretrained backbone would replace training from scratch.',
  ],
  stretch: [
    'Add a 3×3 convolution layer by hand (or with numpy stride tricks) and compare shifted accuracy with the augmented MLP.',
    'Choose review_below from a validation set so that the auto-accepted predictions reach 99.5% accuracy, and report the share of images sent to a person.',
    'Rebuild the pipeline in PyTorch on your own machine: an nn.Module, torchvision RandomAffine for augmentation, and a pretrained ResNet-18 fine-tuned on 28×28 MNIST or real form crops.',
    'Serve the exported model behind a FastAPI endpoint with a request schema, and export a PyTorch version to ONNX for a CPU-only runtime.',
  ],
  tools: ['PyTorch', 'torchvision', 'ONNX Runtime', 'FastAPI', 'MLflow', 'Weights & Biases'],
};
