# Topic 2: Graph neural networks

## What you will learn

By the end of this topic you can:

- describe data as nodes and edges, and store them as a matrix or an edge list
- calculate one round of message passing by hand, and write it in a few lines of code
- choose between sum, mean and max, and show two graphs that no such network can tell apart
- explain over-smoothing with eigenvalues, and separate it from other reasons why depth fails
- decide with a simple test whether the graph helps at all
- compare graph models fairly

**What you need first:** matrix products (Module 1, Topic 2), residual connections (Module 5, Topic 3), attention (Module 7, Topic 1), measuring properly (Module 3, Topic 6). New mathematics: eigenvalues, explained where we need them.

## The idea in plain words

A picture is a grid. A sentence is a line. Many things are neither: atoms joined by bonds, people joined by payments, papers joined by citations. The connections carry information, and they have no natural order and no fixed number.

A graph neural network lets every node ask its neighbours: "What do you know?" It mixes the answers into its own vector. After one round, a node knows about its neighbours. After two rounds, it knows about the neighbours of its neighbours.

**An everyday comparison.** Think of news in a village. Each day everyone speaks with their neighbours. After a few days you know what is happening three houses away.

**Where the comparison stops being true.** People remember who said what. In a simple graph network, the messages are added up, and the sender is forgotten. And if the village talks for too many days, everybody has the same average opinion. That is exactly the main weakness of this method.

## Formal definition

:::definition Graph
A **graph** consists of a set of **nodes** and a set of **edges**, where each edge joins two nodes. In an **undirected** graph an edge has no direction. The **degree** of a node is the number of its edges.
:::

:::definition Adjacency matrix
The **adjacency matrix A** of a graph with *n* nodes has shape (*n*, *n*). Entry (*i*, *j*) is 1 if there is an edge from *j* to *i*, and 0 otherwise. For undirected graphs, **A** is symmetric.
:::

:::formula Message passing
**mᵥ = AGG { M(hᵥ, hᵤ, eᵤᵥ) : u ∈ N(v) }  and  hᵥ′ = U(hᵥ, mᵥ)**

- **hᵥ**: the vector of node *v* before the round, **hᵥ′** after it
- *N*(*v*): the neighbours of *v*; **eᵤᵥ**: an optional vector of the edge
- *M* and *U*: small learned functions; AGG: an operation that ignores the order, such as sum, mean or max
:::

:::definition Over-smoothing
**Over-smoothing** is the loss of differences between the vectors of different nodes as the number of message-passing rounds grows.
:::

The formula with a sum was proposed as a common frame for many earlier models. For a prediction about a whole graph, a **readout** combines the final vectors of all nodes, again without regard to order [S1011].

## How it works

### Data as a graph

![Three drawings. A graph with nodes A to E, where A, B and C form a triangle, C is joined to D, and D to E. Its adjacency matrix with a 1 for each joined pair, symmetric across the diagonal. The same graph with arrows from A, B and D to C, showing one round of messages.](images/topic-2-messages.svg)

*What to notice: row C of the matrix has a 1 under A, B and D. These are exactly the three nodes that send a message to C. E is two steps away and needs a second round.*

**Three kinds of question.**

| Level | Question | Example |
|---|---|---|
| Node | Which class has this node? | Is this account fraudulent? |
| Edge | Is there a link here? | Will this customer like this film? |
| Graph | What is true of the whole graph? | Does this molecule dissolve in water? |

**Storage.** Real graphs are sparse. With one million nodes and 10 edges for each, the matrix has 10¹² entries, almost all of them 0. An **edge list** stores two numbers for each direction of each edge, here 2 × 10⁷ numbers. The code below uses this form.

**The order must not matter.** The numbering of nodes is arbitrary. If we renumber them, the node vectors must be renumbered in the same way and otherwise stay equal. This is called **permutation equivariance**. A prediction for the whole graph must not change at all, which is **permutation invariance**. An ordinary network on the flattened adjacency matrix has neither property. It would have to learn the same molecule again for each of the *n*! numberings.

**When does a graph help?** Often, but not always, neighbours are alike.

:::definition Homophily
The **homophily** of a graph with node classes is the share of edges that join two nodes of the same class.
:::

With *c* equally common classes, edges drawn at random give a homophily of about 1/*c*. We can test the effect on made-up graphs with 4 classes, noisy features and 10 labelled nodes for each class.

![Line graph of test accuracy against homophily. A network without the graph stays at 63 percent. A GCN gets about 42 percent at homophily 0.05 and 0.25, 55 at 0.4, 83 at 0.6, 98 at 0.8 and 100 at 0.95. A model that keeps the own vector apart gets 71, 58, 65, 81, 96 and 100. A dotted line at 0.25 marks edges that ignore the class.](images/topic-2-homophily.svg)

*What to notice: below about 0.45 the GCN is worse than a network that never sees the graph. The orange model does well at both ends. Neighbours that are almost always **different** also carry information.*

:::key Always run the model without edges
Train a plain network on the node features alone. If the graph model does not beat it, the graph is not helping.
:::

### Message passing

**The graph convolutional network (GCN).** This is the simplest widely used version [S1010]:

:::formula GCN layer
**H′ = σ( P H W )  with  P = D̃^(−1/2) (A + I) D̃^(−1/2)**

- **H**: node vectors, one in each row, shape (*n*, *d*); **H′**: the new vectors
- **W**: learned weights, shape (*d*, *d′*), the same for all nodes; *σ*: an activation such as ReLU
- **A** + **I**: the adjacency matrix with an added edge from each node to itself
- **D̃**: a diagonal matrix with the row sums of **A** + **I**
:::

Written for one node, the entry for the edge from *u* to *v* is 1/√(*d̃ᵤ d̃ᵥ*), where *d̃* is the degree plus 1. So a message from a node with very many neighbours counts less. The layer has *d* × *d′* weights, no matter how large the graph is.

On three citation graphs with only 20 labelled papers for each class, a GCN with two layers reached **81.5%**, 70.3% and 79.0%. The best earlier methods in the table reached 75.7%, 69.1% and 77.2% [S1010].

**Sum, mean or max?** Suppose all neighbours have one of two types, *a* and *b*.

| Neighbours | Sum keeps | Mean keeps | Max keeps |
|---|---|---|---|
| {a, b} | 1 a, 1 b | half a, half b | a and b occur |
| {a, a, b, b} | 2 a, 2 b | half a, half b | a and b occur |
| {a, a, a, b} | 3 a, 1 b | ¾ a, ¼ b | a and b occur |

The sum keeps the count, the mean keeps the shares, and the max keeps only which types occur [S1012]. The sum is therefore the strongest. That does not make it the best choice each time. If a node has 10,000 neighbours, the sum grows very large, and if the shares are what matters, the mean is more stable.

**The limit of all such models.** There is an old test for whether two graphs are equal, named after Weisfeiler and Lehman. Give all nodes the same colour. In each round, give a node a new colour that depends on its own colour and the collection of its neighbours' colours. If two graphs ever have different colour counts, they are different. A network that only aggregates neighbours can never tell apart two graphs that this test cannot tell apart. With a sum and strong enough functions *M* and *U*, it can be as good as the test [S1012].

![Two drawings with six nodes each. On the left one ring of six nodes. On the right two separate triangles. In both, every node has exactly two neighbours.](images/topic-2-twins.svg)

*What to notice: stand on any node and look around. You always see two neighbours, each with two neighbours. Without features on the nodes, no number of rounds reveals the difference.*

For chemistry this matters, because rings decide many properties. Three remedies: add features such as "is part of a triangle", give the nodes random numbers, or let pairs or larger groups of nodes exchange messages. A survey describes the last two and their price: random numbers are cheap, but the guarantees hold only with high probability, and groups of nodes need much more memory [S1029]. Which remedy is best is open.

**Relation to attention.** Self-attention is message passing on a graph where every token is joined to every token, with weights calculated from the content. A graph network limits the messages to given edges. This saves work, and it uses what we know about the data.

**Cost.** One round costs time in proportion to the number of edges. The trouble comes with mini-batches. To compute one node with *L* rounds, you need all nodes within *L* steps. On our small graph with 600 nodes and about 8 edges for each, this is 9 nodes for one round, 63 for two, and 294 for three. **Neighbour sampling** draws only a few neighbours per round. It makes the work small and the gradient noisier.

### Over-smoothing

The original GCN worked best with 2 or 3 layers. Beyond about 7 layers, training without residual connections became difficult [S1010]. For pictures, depth helps. Why not here?

**Look at the averaging alone.** Leave out weights and activation. Then *k* rounds give **P**ᵏ**X**. An **eigenvector** of **P** is a direction **v** that **P** only stretches: **P v** = λ **v**. The factor λ is its **eigenvalue**. Since **P** is symmetric, every input is a mix of eigenvectors, and after *k* rounds each part has been multiplied by λᵏ.

For a connected graph, the largest eigenvalue of **P** is exactly 1. Its eigenvector has the entries √*d̃ᵥ*. You can check it: Σᵤ √*d̃ᵤ* / √(*d̃ᵤ d̃ᵥ*) over the *d̃ᵥ* neighbours, the node itself included, equals *d̃ᵥ*/√*d̃ᵥ* = √*d̃ᵥ*. All other eigenvalues are smaller than 1 in size. So:

:::formula What remains after many rounds
**Pᵏ x → (v · x) v  and  ‖Pᵏ x − (v · x) v‖ ≤ |λ₂|ᵏ ‖x‖**

- **x**: one feature, with one number for each node; **v**: the eigenvector with entries proportional to √*d̃*, with length 1
- *λ₂*: the eigenvalue with the second largest size, below 1 for a connected graph
- *k*: the number of rounds
:::

In the limit, a node knows only its own degree and one number for the whole graph. The features are gone. Theory for full GCNs says the same: under a condition on the size of the weights, the output comes closer to a state that holds only the connected component and the degree, exponentially fast in the number of layers [S1013].

![Two graphs for averaging without any weights on a graph with 600 nodes. Left, on a logarithmic scale: the share that differs between nodes falls in a straight line, by a factor of 0.84 per round, to 0.00002 after 64 rounds. Right: accuracy of a simple classifier. Plain averaging rises from 69 to 99 percent in two rounds, falls to 86 at 16 rounds and to 25, pure chance, at 48. After rescaling it stays at 96 until 32 rounds. With 10 percent of the start mixed in, it stays at 99.](images/topic-2-smoothing.svg)

*What to notice: the first two rounds help greatly. They remove noise, because neighbours mostly share the class. The same process later removes the classes as well.*

**A closer look at the right graph.** After 32 rounds the plain vectors look useless, at 26%. Yet if we subtract the mean and divide by the spread, the accuracy is 96%. The class was still there, in differences too small for the classifier. Only later does the degree pattern cover everything. So "the vectors look alike" is not the same as "the information is lost".

**A disputed diagnosis.** Many papers blame over-smoothing whenever a deep graph network fails. But an ordinary network **without** any graph also fails at 16 plain layers, as you will see in the code. Its cause is bad signal flow, known from Module 4. So test before you blame: run the same depth with the edges removed.

**Remedies, with their logic.**

- **Mix in the start.** Use **H** ← (1 − *α*) **P H** + *α* **X**. The influence of the start never disappears, as the green line shows. A published method called APPNP does this after a small network, often with *α* = 0.1 [S1030].
- **Residual connections** and normalisation help the signal flow (Modules 4 and 5). In our test below they are not always enough.
- **Fewer rounds, more layers per round.** Separate the number of message rounds (how far to look) from the number of learned layers (how complex the function is). APPNP uses 10 rounds with a network of 2 layers [S1030].

**The opposite problem: over-squashing.** Sometimes the answer lies many steps away. The number of nodes within *r* steps can grow exponentially, and everything must pass through vectors of a fixed size. Messages from far away are lost. The authors who described this found that layers which weigh all neighbours equally, such as GCN, suffer more than layers with attention [S1014]. A measure of it is the influence of a distant input on a node, which for a linear network is the entry (**P**ʳ)ᵥᵤ. In a tree it shrinks by a constant factor with every step. You will calculate it.

So depth is squeezed from two sides: more rounds smooth the near, and fewer rounds do not reach the far. Adding edges as short cuts helps against squashing and speeds up smoothing. A general answer is not known.

**Is progress real?** One study trained four well-known models with equal care. Changing only which nodes were in the training set changed the order of the models dramatically, and simpler models could beat more refined ones [S1015]. Always report several random splits.

## Examples

:::example 1. Simple: which nodes are reached?
In the first picture, E is joined only to D. After 1 round E knows about D. After 2 rounds it knows about C. After 3 rounds it knows about A and B too. A model with 2 rounds can never use a fact about A to classify E.
:::

:::example 2. By hand: one round of a GCN
Three nodes in a line, A – B – C, have the features 1, 0 and 5. With the added self-loops the degrees are 2, 3 and 2.

- A: 1/2 + 0/√6 = **0.5**
- B: 1/√6 + 0/3 + 5/√6 = 6/2.449 = **2.449**
- C: 0/√6 + 5/2 = **2.5**

The limit after many rounds: **v** = (√2, √3, √2)/√7, and **v · x** = (1.414 + 0 + 7.071)/2.646 = 3.207. So the features approach 3.207 · **v** = (**1.714**, **2.100**, **1.714**). A and C began with 1 and 5, and end equal.
:::

:::example 3. In between: how many rounds until nothing is left?
With *λ₂* = 0.84, the differences after *k* rounds are at most 0.84ᵏ of the start. For 1% we need *k* = log 0.01 / log 0.84 = 26.4, so **27** rounds. In a badly connected graph with *λ₂* = 0.99, it takes 459. So the safe depth depends on the graph.
:::

:::example 4. Realistic: an honest test for fraud
A payment company wants to flag accounts. Edges join accounts that share a device. Plan: split by **time**, not at random, because fraud is found later. Use only edges that existed at the moment of the decision. Compare three models: features only; features plus simple counts, such as "number of flagged neighbours"; and a graph network. If the second is as good as the third, choose the second. It is cheaper and easier to explain.
:::

## Real-world use

:::realworld Medicine and chemistry: molecules
A molecule is a graph of atoms and bonds. In one benchmark a message passing network predicted **11 of 13** properties of small molecules within the accuracy that chemists ask for, measured against a costly physical simulation [S1011]. Note the comparison: the truth here is the simulation, not an experiment.
:::

:::realworld Tech: recommendations at Pinterest
Pinterest described a graph network for its pins and boards, with **3 billion** nodes and **18 billion** edges. It uses short random walks to choose the important neighbours, so that the whole graph is never needed in memory. The authors report better recommendations in user studies and in tests with real users [S1016].
:::

:::realworld Finance: money that moves in circles
A single payment can look normal, while a ring of payments between five accounts does not. This is a pattern of the graph. Remember the limit above: simple message passing cannot count rings by itself. Add ring counts as features.
:::

:::realworld Research: papers and citations
Much of the early progress was measured on a few small citation graphs with a fixed split. That is why a careful reader asks for more datasets and more splits [S1015].
:::

## Code

The code ran with PyTorch 2.16 on a processor. The graphs are made up by the code. Special libraries exist for graph networks. We write everything ourselves, because the core is only a few lines.

### One round of messages

```python
import torch
import torch.nn.functional as F
from torch import nn

def gcn_matrix(A):
    A = A + torch.eye(len(A)); d = A.sum(1).rsqrt()          # 1 / sqrt(degree + 1)
    return d[:, None] * A * d

A = torch.tensor([[0.0, 1, 0], [1, 0, 1], [0, 1, 0]])        # A - B - C
x = torch.tensor([[1.0], [0.0], [5.0]])
P = gcn_matrix(A)
print("one round:  ", [round(v, 3) for v in (P @ x).flatten().tolist()])
print("100 rounds: ", [round(v, 3) for v in (P.matrix_power(100) @ x).flatten().tolist()])
print("eigenvalues:", [round(v, 3) for v in torch.linalg.eigvalsh(P).tolist()])
```

Output:

```text
one round:   [0.5, 2.449, 2.5]
100 rounds:  [1.714, 2.1, 1.714]
eigenvalues: [-0.167, 0.5, 1.0]
```

Both lines agree with the example by hand.

### The same with an edge list

```python
def propagate(x, edges, how="sum"):
    src, dst = edges                                          # message goes from src to dst
    out = torch.zeros(len(x), x.shape[1])
    if how == "sum": return out.index_add_(0, dst, x[src])
    kind = {"mean": "mean", "max": "amax"}[how]
    return out.scatter_reduce_(0, dst[:, None].expand(-1, x.shape[1]), x[src], kind, include_self=False)

edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])            # each edge in both directions
for how in ("sum", "mean", "max"):
    print(f"{how:4}", propagate(x, edges, how).flatten().tolist())
print("same as A @ x:", torch.equal(propagate(x, edges), A @ x))
```

Output:

```text
sum  [0.0, 6.0, 0.0]
mean [0.0, 3.0, 0.0]
max  [0.0, 5.0, 0.0]
same as A @ x: True
```

`x[src]` collects one message for each edge. `index_add_` adds each message to the row of its receiver [S1018].

**The settings of `scatter_reduce_`** [S1018]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `dim` | Axis along which rows are chosen | Must be given | 0 for nodes in rows |
| `index` | The receiver of each value | Must be given | Must have the same number of axes as the values |
| `reduce` | "sum", "prod", "mean", "amax" or "amin" | Must be given | What is kept: count, share or presence |
| `include_self` | Count the old content as well | `True` | With `True`, the starting zeros enter the mean and the max |

```python
v = torch.tensor([4.0, 6.0]); to = torch.tensor([0, 0])
for keep in (True, False): print(keep, torch.zeros(1).scatter_reduce_(0, to, v, "mean", include_self=keep).item())
```

Output:

```text
True 3.3333332538604736
False 5.0
```

With the default, the mean of 4 and 6 becomes 3.33, because the starting 0 is counted. No error appears.

### Does the numbering matter?

```python
torch.manual_seed(0)
A5 = torch.zeros(5, 5)
for i, j in ((0, 1), (0, 2), (1, 2), (2, 3), (3, 4)): A5[i, j] = A5[j, i] = 1
X5 = torch.randn(5, 4); W1, W2 = torch.randn(4, 8), torch.randn(8, 3)
def gcn(A, X): P = gcn_matrix(A); return P @ torch.relu(P @ X @ W1) @ W2
q = torch.tensor([3, 0, 4, 1, 2])                              # a new numbering
a, b = gcn(A5, X5), gcn(A5[q][:, q], X5[q])
print("renumbered input gives renumbered output:", torch.allclose(a[q], b, atol=1e-6))
print("sum over all nodes is unchanged:", torch.allclose(a.sum(0), b.sum(0), atol=1e-6))
```

Output:

```text
renumbered input gives renumbered output: True
sum over all nodes is unchanged: True
```

### Learning from few labels

```python
def graph(h, seed=0, n=600, c=4, degree=8):
    """Made-up graph: 4 classes, homophily h, noisy features."""
    g = torch.Generator().manual_seed(seed); y = torch.arange(n) % c; same = y[:, None] == y[None]
    p = torch.where(same, h * degree / (n / c), (1 - h) * degree / (n - n / c))
    A = (torch.rand(n, n, generator=g) < p).float().triu(1); A = A + A.T
    centre = F.normalize(torch.randn(c, 16, generator=g), dim=1) * 1.8
    return A, centre[y] + torch.randn(n, 16, generator=g), y

class Net(nn.Module):
    def __init__(self, A, kind="gcn", depth=2, residual=False):
        super().__init__(); self.kind, self.residual = kind, residual
        sizes = [16] + [32] * (depth - 1) + [4]; k = 2 if kind == "own" else 1
        self.layers = nn.ModuleList(nn.Linear(k * a, b) for a, b in zip(sizes, sizes[1:]))
        self.P = gcn_matrix(A) if kind == "gcn" else A / A.sum(1, keepdim=True).clamp(min=1)
    def mix(self, x):
        if self.kind == "mlp": return x                                      # ignores the graph
        return self.P @ x if self.kind == "gcn" else torch.cat([x, self.P @ x], 1)
    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if i: x = F.dropout(F.relu(x), 0.5, self.training)
            z = layer(self.mix(x)); x = z + x if self.residual and z.shape == x.shape else z
        return x

def accuracy(data, seed=0, steps=150, labels=10, **kind):
    A, X, y = data; torch.manual_seed(seed); p = torch.randperm(len(y))
    train = torch.cat([p[y[p] == c][:labels] for c in range(4)]); test = torch.ones(len(y), dtype=bool); test[train] = False
    f = Net(A, **kind); opt = torch.optim.AdamW(f.parameters(), 0.01, weight_decay=5e-3)
    for _ in range(steps):
        f.train(); loss = F.cross_entropy(f(X)[train], y[train]); opt.zero_grad(); loss.backward(); opt.step()
    f.eval()
    with torch.no_grad(): return (f(X).argmax(1) == y)[test].float().mean().item()

for h in (0.05, 0.8):
    data = graph(h)
    print(f"homophily {h}: ", "  ".join(f"{k} {accuracy(data, kind=k):.3f}" for k in ("mlp", "gcn", "own")))
```

Output:

```text
homophily 0.05:  mlp 0.693  gcn 0.427  own 0.777
homophily 0.8:  mlp 0.693  gcn 0.991  own 0.980
```

The loss uses only 40 labelled nodes. All other nodes still take part, because their features travel along the edges. This setting, with the unlabelled test nodes present during training, is called **transductive**. If new nodes will appear later, test on nodes that were completely absent.

### Two models, ten splits

```python
data = graph(0.6)
r = torch.tensor([[accuracy(data, seed=s, kind=k) for k in ("gcn", "own")] for s in range(10)])
print("mean:", [round(v, 3) for v in r.mean(0).tolist()], " spread:", [round(v, 3) for v in r.std(0).tolist()])
print("gcn wins in", int((r[:, 0] > r[:, 1]).sum()), "of 10 splits; largest lead", round((r[:, 0] - r[:, 1]).max().item(), 3),
      "and largest deficit", round((r[:, 0] - r[:, 1]).min().item(), 3))
```

Output:

```text
mean: [0.871, 0.873]  spread: [0.019, 0.014]
gcn wins in 4 of 10 splits; largest lead 0.03 and largest deficit -0.029
```

With one lucky split you could publish either winner. That is the trap described in the study above [S1015].

### Depth, with a control

```python
data = graph(0.8)
for depth in (2, 4, 8, 16):
    print(f"depth {depth:2}: gcn {accuracy(data, depth=depth):.3f}   gcn with residual {accuracy(data, depth=depth, residual=True):.3f}   no graph {accuracy(data, kind='mlp', depth=depth):.3f}")
```

Output:

```text
depth  2: gcn 0.991   gcn with residual 0.991   no graph 0.693
depth  4: gcn 0.961   gcn with residual 0.973   no graph 0.661
depth  8: gcn 0.905   gcn with residual 0.970   no graph 0.471
depth 16: gcn 0.243   gcn with residual 0.250   no graph 0.250
```

The last column has no edges, so nothing can be smoothed. It breaks down as well, and even earlier. In this experiment, the failure at 16 layers is no proof of over-smoothing. The residual connections help at 8 layers, but not at 16.

### Smoothing alone

```python
A, X, y = data; P = gcn_matrix(A); v = (A.sum(1) + 1).sqrt(); v = v / v.norm()
size = torch.linalg.eigvalsh(P).abs().sort().values
print("largest two eigenvalues in size:", [round(t, 3) for t in size[-2:].tolist()])
Z = X.clone(); W = X.clone()
for k in range(1, 65):
    Z = P @ Z; W = 0.9 * (P @ W) + 0.1 * X
    if k in (2, 16, 64):
        left = [(q - v[:, None] * (v @ q)).norm() / q.norm() for q in (Z, W)]
        print(f"after {k:2} rounds, share that differs between nodes: plain {left[0]:.5f}, with 10% of the start {left[1]:.3f}")
```

Output:

```text
largest two eigenvalues in size: [0.841, 1.0]
after  2 rounds, share that differs between nodes: plain 0.87528, with 10% of the start 0.905
after 16 rounds, share that differs between nodes: plain 0.12297, with 10% of the start 0.767
after 64 rounds, share that differs between nodes: plain 0.00002, with 10% of the start 0.765
```

### Two graphs that look the same

```python
def ring(*sizes):
    A = torch.zeros(sum(sizes), sum(sizes)); s = 0
    for n in sizes:
        for i in range(n): a, b = s + i, s + (i + 1) % n; A[a, b] = A[b, a] = 1
        s += n
    return A
def describe(A, seed=0, rounds=5):
    torch.manual_seed(seed); h = torch.ones(len(A), 8)
    for _ in range(rounds): h = torch.tanh(h @ torch.randn(8, 8) * 0.3 + A @ h @ torch.randn(8, 8) * 0.3)
    return h.sum(0)
one, two = ring(6), ring(3, 3)
print("largest difference in the description:", (describe(one) - describe(two)).abs().max().item())
print("triangles:", int(one.matrix_power(3).trace() / 6), "and", int(two.matrix_power(3).trace() / 6))
```

Output:

```text
largest difference in the description: 0.0
triangles: 0 and 2
```

The entry (*i*, *i*) of **A**³ counts the walks of length 3 from *i* back to *i*. Each triangle gives 6 of them. One simple feature shows what message passing cannot see.

### Common errors and how to fix them

```python
propagate(x, torch.tensor([[0, 1], [1, 3]]))  # error
```

Output:

```text
RuntimeError: index 3 is out of bounds for dimension 0 with size 3
```

The edge list names node 3, but there are only nodes 0 to 2. After removing nodes, renumber the edges.

```python
one_way = torch.tensor([[0, 1], [1, 2]])
print(propagate(x, one_way).flatten().tolist())
```

Output:

```text
[0.0, 1.0, 0.0]
```

No error, but node 0 receives nothing. For an undirected graph, list each edge in both directions: `torch.cat([e, e.flip(0)], 1)`.

Another frequent problem is a `nan` from 1/√0 for a node without edges. Add self-loops, or use `clamp(min=1)`.

### Practice examples

**Practice 1.** Which readout can tell a small graph from a larger one?

```python
small, large = torch.ones(3, 2), torch.ones(30, 2)
for name, f in (("sum", lambda h: h.sum(0)), ("mean", lambda h: h.mean(0)), ("max", lambda h: h.max(0).values)):
    print(f"{name:4} can tell them apart: {not torch.equal(f(small), f(large))}")
```

Output:

```text
sum  can tell them apart: True
mean can tell them apart: False
max  can tell them apart: False
```

**Practice 2.** How many nodes are needed to compute one node?

```python
R = (torch.eye(600) + A > 0).float(); reach = torch.eye(600)
for k in range(5):
    print(k, "rounds:", round((reach > 0).float().sum(1).mean().item(), 1), "nodes on average")
    reach = (reach @ R > 0).float()
```

Output:

```text
0 rounds: 1.0 nodes on average
1 rounds: 8.9 nodes on average
2 rounds: 63.4 nodes on average
3 rounds: 294.1 nodes on average
4 rounds: 569.7 nodes on average
```

**Practice 3.** Over-squashing: the influence of one leaf on the root of a binary tree.

```python
def tree(r):
    n = 2 ** (r + 1) - 1; A = torch.zeros(n, n)
    for i in range(1, n): A[i, (i - 1) // 2] = A[(i - 1) // 2, i] = 1
    return A
for r in (1, 2, 4, 6, 8):
    print(f"distance {r}: {2 ** r:3} leaves, influence of one leaf {gcn_matrix(tree(r)).matrix_power(r)[0, -1].item():.6f}")
```

Output:

```text
distance 1:   2 leaves, influence of one leaf 0.408248
distance 2:   4 leaves, influence of one leaf 0.102062
distance 4:  16 leaves, influence of one leaf 0.006379
distance 6:  64 leaves, influence of one leaf 0.000399
distance 8: 256 leaves, influence of one leaf 0.000025
```

Each further step divides the influence of one leaf by about 4.

**Practice 4.** Measure homophily on the training nodes only, before choosing a model.

```python
def homophily(A, y, known):
    a, b = A[known][:, known].nonzero().T; return (y[known][a] == y[known][b]).float().mean().item()
some = torch.randperm(600, generator=torch.Generator().manual_seed(0))[:200]
for h in (0.05, 0.8):
    A2, _, y2 = graph(h); print(f"true setting {h}: estimate from 200 known nodes {homophily(A2, y2, some):.2f}")
```

Output:

```text
true setting 0.05: estimate from 200 known nodes 0.07
true setting 0.8: estimate from 200 known nodes 0.80
```

**Practice 5.** Attention on a graph: turn a table of scores into weights over the neighbours.

```python
scores = torch.tensor([[0.0, 2.0, 1.0], [2.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
A3 = torch.tensor([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=torch.bool)      # line A - B - C with self-loops
print(scores.masked_fill(~A3, float("-inf")).softmax(1).round(decimals=3))
```

Output:

```text
tensor([[0.1190, 0.8810, 0.0000],
        [0.6650, 0.0900, 0.2450],
        [0.0000, 0.7310, 0.2690]])
```

The mask is the same trick as in Module 7. Node A gives no weight to C, because there is no edge.

## Common mistakes

:::warning Letting test edges leak
If you predict links, remove the test links from the messages. Otherwise the model sees the answer as an input.
:::

:::warning Splitting at random when time matters
With growing networks, train on the past and test on the future. Features such as the degree must also come from the past.
:::

:::warning Adding layers to look further, without a check
Each layer adds smoothing and training trouble. Compare with 2 layers, and with the same depth without edges.
:::

:::warning Believing in one split
Small graphs with few labels give noisy results. Report the mean and the spread over at least ten splits.
:::

:::warning Using the mean when counts matter
"Three suspicious neighbours of 300" and "three of three" differ, and so do 1 of 1 and 50 of 50. Decide whether the count, the share or both should be kept.
:::

## Key points

:::key Message passing
Each node collects vectors from its neighbours with an operation that ignores order, and then updates its own. *L* rounds reach *L* steps.
:::

:::key GCN
**H′** = σ(**P H W**). The weights are shared by all nodes, so the model size does not depend on the graph size.
:::

:::key Limits of power
Sum keeps counts, mean keeps shares, max keeps presence. No such model can beat the colour test of Weisfeiler and Lehman.
:::

:::key Over-smoothing
Repeated averaging keeps only the direction with eigenvalue 1. The rest shrinks like |λ₂|ᵏ. A little of it removes noise, too much removes the classes.
:::

:::key Depth fails for several reasons
Smoothing, squashing and bad signal flow. Use a control without edges to separate them.
:::

:::key Honest comparison
A model without edges, simple neighbour counts, and many splits belong in every report.
:::

## Exam practice

**Short questions**

1. *What is the difference between permutation equivariance and invariance? Which one does a node classifier need?* (3 marks)

   **Model answer:** Equivariance: if the nodes are renumbered, the outputs are renumbered in the same way. Invariance: the output does not change at all. A node classifier needs equivariance, and a prediction for a whole graph needs invariance.

2. *Node v has the feature 2 and the neighbours 4, 4 and 10. Give the sum, mean and max over the neighbours.* (3 marks)

   **Model answer:** Sum 18, mean 6, max 10.

3. *Give two neighbourhoods that the mean cannot tell apart but the sum can.* (2 marks)

   **Model answer:** {1, 3} and {1, 1, 3, 3}. Both have the mean 2. The sums are 4 and 8.

4. *A GCN reaches 55% and a plain network on the same features 64%. What does this suggest, and what would you try?* (4 marks)

   **Model answer:** The neighbours are probably often of other classes, so averaging mixes classes. Measure the homophily on the training nodes. Then try a layer that keeps the node's own vector separate from that of the neighbours, or drop the graph.

**Long questions**

5. *Show that repeated multiplication by P removes the features. Use eigenvalues, and state what remains. Then explain why the first rounds can still help.* (10 marks)

   **Model answer:** **P** = D̃^(−1/2)(**A** + **I**)D̃^(−1/2) is symmetric, so it has orthogonal eigenvectors **vᵢ** with real eigenvalues *λᵢ*. Any feature can be written as **x** = Σ (**vᵢ · x**) **vᵢ**, so **P**ᵏ**x** = Σ *λᵢ*ᵏ (**vᵢ · x**) **vᵢ**. For a connected graph the largest eigenvalue is 1, with entries √*d̃ᵥ*, and all others are below 1 in size. Their parts shrink at least as fast as |*λ₂*|ᵏ. What remains is (**v₁ · x**)**v₁**: one number for each feature and the degree pattern. The first rounds help when neighbours tend to share a class. The class pattern changes slowly across the graph and belongs to eigenvalues near 1. Noise that differs from node to node belongs mostly to small eigenvalues. So the noise shrinks first, and the classes later.

6. *A company reports that its new graph network beats a GCN by 1.5 points on one citation graph with the standard split. Write a critical review and plan a better study.* (10 marks)

   **Model answer:** One split of a small graph is weak evidence. Published work shows that the order of models can change with the split. The review should ask: was the GCN tuned with the same effort, the same early stopping and the same number of trials? How large is the spread over splits and seeds? Does a network without edges come close? Were test labels used to choose settings? A better study: several graphs of different size and homophily; at least ten random splits, the same for all models; an equal tuning budget on validation nodes; as baselines a network without edges, a GCN and simple neighbour counts; a table with means and spreads, and differences calculated split by split; an ablation of each new part; and the training time. If the lead is smaller than the spread of the differences, say so.

## Sources

- [S1010] Kipf and Welling, GCN, ICLR 2017
- [S1011] Gilmer and others, message passing for chemistry, ICML 2017
- [S1012] Xu and others, "How Powerful are Graph Neural Networks?", 2018
- [S1013] Oono and Suzuki, loss of expressive power, 2019
- [S1014] Alon and Yahav, over-squashing, 2020
- [S1015] Shchur and others, pitfalls of evaluation, 2018 (preprint)
- [S1016] Ying and others, PinSage, KDD 2018
- [S1029] Sato, survey on the expressive power of graph networks, 2020 (preprint)
- [S1030] Klicpera, Bojchevski and Günnemann, APPNP, 2018
- [S1018] PyTorch 2.16, documentation texts, read in the installed package

Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
