# Topic 2: The numbers a network reads

## What you will learn

By the end of this topic you can:

- tell a scalar, a vector, a matrix and a tensor apart, and read their shapes
- turn a picture, a table row and a category into numbers
- reshape data without spoiling it
- multiply matrices by hand and in code, and say in advance whether two shapes fit
- use broadcasting, and spot when it does something you did not want

**What you need first:** Topic 1, and basic Python: variables, lists and functions. No maths beyond adding and multiplying.

## The idea in plain words

A network can only calculate. It cannot see a photo or hear a voice. Before anything else, the photo or the voice must become numbers, laid out in neat rows and columns.

**An everyday comparison.** Think of egg boxes. One egg is a single number. A row of eggs is a list. A tray with rows and columns is a table. A stack of trays is a table with one more direction. If you know how many trays, rows and columns there are, you can point to any egg.

**Where the comparison stops being true.** An egg stays an egg when you repack it. With numbers, the place carries the meaning. If you repack the numbers of a photo in the wrong order, you still have the same numbers, but the picture is gone.

## Formal definition

:::definition Tensor
A **tensor** is a set of numbers arranged along a fixed number of directions, called **axes**. A tensor with 0 axes is a **scalar**, one with 1 axis is a **vector**, and one with 2 axes is a **matrix**.
:::

:::definition Shape
The **shape** of a tensor is the list of its sizes along each axis, in order. A matrix with *m* rows and *n* columns has shape (*m*, *n*).
:::

:::definition Dot product
The **dot product** of two vectors of the same length is the sum of the products of their matching entries.
:::

:::formula Dot product
**x · y = x₁y₁ + x₂y₂ + … + xₙyₙ**

- **x**, **y**: the two vectors
- *n*: how many entries each vector has
- x₁: the first entry of **x**, and in the same way for the others
:::

:::definition Matrix multiplication
The **product** of a matrix **A** with shape (*m*, *k*) and a matrix **B** with shape (*k*, *n*) is a matrix **C** with shape (*m*, *n*). The entry of **C** in row *i* and column *j* is the dot product of row *i* of **A** and column *j* of **B**.
:::

These definitions follow *Dive into Deep Learning*, sections 1.3.1 and 1.3.3 [S11]. In physics and pure mathematics, "tensor" has a stricter meaning. In deep learning it simply means an array of numbers with any number of axes.

## How it works

### Scalars, vectors, matrices and tensors

![Four groups of boxes. A scalar is one box with no axes. A vector is a column of three boxes with one axis. A matrix is a three by three grid with two axes. A tensor is three such grids behind one another, with three axes.](images/topic-2-tensors.svg)

*What to notice: every new axis is one more direction in which you must count to find a number.*

| Name | Axes | Example |
|---|---|---|
| Scalar | 0 | Today's temperature |
| Vector | 1 | The temperature at noon on each day of a week |
| Matrix | 2 | The same for five cities: one row for each city |
| Tensor with 3 axes | 3 | The same again for four weeks |

### Turning the real world into numbers

**Pictures.** A grey picture is a table: one number for each small square, called a **pixel**. Here is a real handwritten zero from a public set of digits. Each number, from **0** to **16**, counts how much ink fell in that square [S9].

![A blocky picture of a handwritten zero beside a table of eight rows and eight columns. The table shows a number for each square. The numbers are high where the ink is dark and 0 where the paper is white.](images/topic-2-digit.svg)

*What to notice: follow the large numbers with your eye, and you can see the zero.*

A colour picture usually has three such tables, one each for red, green and blue. That gives a tensor with 3 axes.

**Table rows.** A house with 3 rooms, 85 square metres and 12 years of age becomes the vector (3, 85, 12). The order must be the same for every house.

**Categories.** Suppose a colour can be red, green or blue. Writing red = 1, green = 2 and blue = 3 would tell the network that blue is three times red, which is nonsense. Instead, use one place for each choice, with a 1 in the right place and 0 in the others. Red becomes (1, 0, 0) and blue becomes (0, 0, 1). This is called **one-hot encoding**.

### Shapes and axes

Read a shape from left to right. The shape (32, 3, 224, 224) might mean 32 pictures, 3 colours, 224 rows and 224 columns. A group of examples handled together is called a **batch**, and it is usually the first axis.

The number of entries is the product of the sizes. A shape of (2, 3, 4) holds 2 × 3 × 4 = **24** numbers.

Axes are counted from 0 in Python. In a matrix, axis 0 runs down the rows and axis 1 runs across the columns. When you add up "along axis 0", axis 0 disappears: a (2, 3) matrix becomes a vector with 3 entries, one total for each column.

### Reshaping

**Reshaping** means arranging the same numbers in a new shape. Nothing is added or lost, so the number of entries must stay the same [S14]. A picture with shape (8, 8) can become a vector with 64 entries, because 8 × 8 = 64. It cannot become a vector with 60.

### The dot product and matrix multiplication

The dot product multiplies matching entries and adds the results. It answers questions such as "what does this basket cost?" If the prices are (2, 5, 1) and you buy (3, 0, 4), the cost is 2 × 3 + 5 × 0 + 1 × 4 = **10**.

Matrix multiplication does many dot products at once: every row of the first matrix with every column of the second.

![Two grids multiplied. The first has two rows and three columns, the second three rows and two columns, and the result has two rows and two columns. The first row, 1 2 0, and the first column, 2 0 5, are coloured. Their dot product, 2, sits in the top left corner of the result.](images/topic-2-matmul.svg)

*What to notice: the coloured row and the coloured column together make just one number of the answer.*

Here is the whole answer worked by hand:

| Entry | Row of A | Column of B | Working | Result |
|---|---|---|---|---|
| top left | (1, 2, 0) | (2, 0, 5) | 1×2 + 2×0 + 0×5 | 2 |
| top right | (1, 2, 0) | (1, 4, 2) | 1×1 + 2×4 + 0×2 | 9 |
| bottom left | (3, 1, 1) | (2, 0, 5) | 3×2 + 1×0 + 1×5 | 11 |
| bottom right | (3, 1, 1) | (1, 4, 2) | 3×1 + 1×4 + 1×2 | 9 |

:::key The shape rule
(*m*, **k**) times (**k**, *n*) gives (*m*, *n*). The two inner sizes must be equal, and they disappear. The two outer sizes remain.
:::

This one operation does most of the work inside a network, as Topics 3 and 5 will show.

### Broadcasting

What if you want to add 5 to every number in a matrix, or add the same row to every row? You could write a loop. NumPy does it for you by stretching the smaller array in thought, without storing copies. This is called **broadcasting**.

![A grid with two rows and three columns plus a single row 1 2 3. The single row is used again for the second row, shown in white. The result is 11 22 33 above 41 52 63.](images/topic-2-broadcast.svg)

*What to notice: the row 1, 2, 3 is stored once and used twice.*

:::definition Broadcasting rule
Two shapes are compared from the **last** axis to the first. Two sizes fit if they are **equal**, or if **one of them is 1**. A missing axis counts as size 1. If any pair does not fit, NumPy reports an error.
:::

The rule comes from the NumPy manual [S10]. Try it on paper: (4, 3) and (3,) fit, because 3 = 3 and the missing axis counts as 1. (4, 3) and (4,) do not fit, because 3 is not 4.

## Examples

:::example 1. Simple: a shopping bill
Prices are (2, 5, 1) coins and amounts are (3, 0, 4). The dot product is 6 + 0 + 4 = 10 coins. If one vector had only two entries, there would be no answer, because the entries could not be matched.
:::

:::example 2. In between: three shoppers at once
Put one shopper in each row. The amounts have shape (3 shoppers, 3 products), and the prices have shape (3 products,). Their product has shape (3 shoppers,): one bill for each person. The size "3 products" matched and disappeared.
:::

:::example 3. In between: marks and weights
Five students have marks in a project, a test and an exam: shape (5, 3). The course counts them as 0.2, 0.3 and 0.5: shape (3,). The product gives five final marks, with shape (5,).
:::

:::example 4. Realistic: a batch of pictures
You have **1,797** digits with shape (1797, 8, 8). A simple network expects one vector for each example, so you reshape to (1797, 64). Then you multiply by a matrix with shape (64, 10), and get (1797, 10): ten scores for each digit. You will do exactly this in the code below.
:::

## Real-world use

:::realworld Medicine: a scan is a tensor
A single X-ray is a matrix. A CT scan is made of many slices, so it is a tensor with 3 axes: slices, rows and columns. If someone mixes up the order of the axes, a program can read a side view as a front view, and no error message appears.
:::

:::realworld Finance: a payment is a vector
A payment company describes each payment with many characteristics, more than **1,000** in the case of Stripe [S7]. Each payment becomes one long vector, and a batch of payments becomes a matrix.
:::

:::realworld Business: customers and products
A shop can store who bought what as a matrix, with one row for each customer and one column for each product. Comparing two rows with a dot product shows how much two customers' purchases overlap.
:::

:::realworld Tech: why graphics cards help
In a matrix product, each entry of the answer can be worked out without waiting for the others. Hardware that does many simple calculations at the same time, such as a graphics card, is therefore well suited to it.
:::

## Code

We use **NumPy**, the standard Python library for arrays of numbers. Install it once with `pip install numpy scikit-learn`. The code below ran with NumPy 2.5.3.

### Making arrays and reading their shape

```python
import numpy as np

s = np.array(7)
v = np.array([7, 2, 5])
m = np.array([[7, 2, 5], [1, 0, 3]])

for name, a in [("scalar", s), ("vector", v), ("matrix", m)]:
    print(name, "axes:", a.ndim, "shape:", a.shape, "entries:", a.size, "type:", a.dtype)
```

Output:

```text
scalar axes: 0 shape: () entries: 1 type: int64
vector axes: 1 shape: (3,) entries: 3 type: int64
matrix axes: 2 shape: (2, 3) entries: 6 type: int64
```

Line by line:

- `import numpy as np` loads the library and gives it the short name `np`.
- `np.array(...)` turns Python numbers or lists into an array. A list of lists gives a matrix, with one inner list for each row.
- `a.ndim` is the number of axes, `a.shape` the size along each axis, and `a.size` the number of entries [S14].
- `a.dtype` is the kind of number stored. `int64` means whole numbers that use 64 bits of memory each.

**The settings of `np.array`**

| Setting | Meaning | If you leave it out | What changes |
|---|---|---|---|
| first value | The numbers, as a list or lists | It must be given | The nesting of the lists decides the number of axes |
| `dtype` | Which kind of number to store | NumPy chooses from your data | `float32` uses half the memory of `float64` and keeps fewer digits |

```python
a64 = np.array([1/3, 2/3])
a32 = np.array([1/3, 2/3], dtype=np.float32)
print(a64.dtype, a64.nbytes, "bytes", f"{a64[0]:.12f}")
print(a32.dtype, a32.nbytes, "bytes", f"{a32[0]:.12f}")
```

Output:

```text
float64 16 bytes 0.333333333333
float32 8 bytes 0.333333343267
```

`nbytes` is the memory used. In `f"{a64[0]:.12f}"`, the part after the colon asks for 12 digits after the point. In the same way, `.2f` asks for 2 digits, and `.1%` shows a share as a percentage with 1 digit. The shorter type stops being exact after about seven digits. Networks usually work with `float32` or something even shorter, because memory and speed matter more to them than the last digits.

### Arrays filled for you

```python
print(np.zeros((2, 3)))
print(np.ones(3))
print(np.arange(2, 9, 2))
```

Output:

```text
[[0. 0. 0.]
 [0. 0. 0.]]
[1. 1. 1.]
[2 4 6 8]
```

`np.zeros` and `np.ones` take a shape. `np.arange(start, stop, step)` counts from `start` in steps of `step` and ends **before** `stop`. The full stops after the numbers show that `zeros` and `ones` make decimal numbers unless you ask for another type [S14].

### Choosing parts and adding along an axis

```python
m = np.array([[7, 2, 5], [1, 0, 3]])
print("row 0:", m[0])
print("column 2:", m[:, 2])
print("one entry:", m[1, 2])
print("sum along axis 0:", m.sum(axis=0))
print("sum along axis 1:", m.sum(axis=1))
print("sum of everything:", m.sum())
```

Output:

```text
row 0: [7 2 5]
column 2: [5 3]
one entry: 3
sum along axis 0: [8 2 8]
sum along axis 1: [14  4]
sum of everything: 18
```

- `m[0]` is the first row, because Python counts from 0.
- In `m[:, 2]`, the colon means "all rows", so this is the third column.
- `axis=0` adds down the rows and leaves one total for each column. `axis=1` adds across and leaves one total for each row. Without `axis`, everything is added into one number.

### Reshaping a real picture

```python
from sklearn.datasets import load_digits

digits = load_digits()
images = digits.images
print("all pictures:", images.shape)
flat = images.reshape(1797, 64)
print("as vectors:", flat.shape)
print("NumPy works out the size:", images.reshape(len(images), -1).shape)
print("back again, nothing lost:", np.array_equal(flat.reshape(1797, 8, 8), images))
```

Output:

```text
all pictures: (1797, 8, 8)
as vectors: (1797, 64)
NumPy works out the size: (1797, 64)
back again, nothing lost: True
```

**The settings of `reshape`** [S12]

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| new shape | The sizes you want | It must be given | One of them may be `-1`, and NumPy works it out |
| `order` | The order in which numbers are read and placed | `'C'`: the last axis changes fastest | `'F'`: the first axis changes fastest, so the numbers land elsewhere |

The next picture shows the same 64 numbers placed in three ways.

![Three versions of the same handwritten zero. With the default order it looks right. With order F it lies on its side because rows and columns are swapped. Reshaped to four rows of sixteen, it is cut into pieces.](images/topic-2-reshape.svg)

*What to notice: all three keep the same 64 numbers, and Python reports no error for any of them. Only the first is still a proper zero.*

### Dot product and matrix multiplication

```python
prices = np.array([2, 5, 1])
amounts = np.array([[3, 0, 4], [1, 1, 1], [0, 2, 0]])
print("one bill:", amounts[0] @ prices)
print("three bills:", amounts @ prices)

A = np.array([[1, 2, 0], [3, 1, 1]])
B = np.array([[2, 1], [0, 4], [5, 2]])
print(A @ B)
print("other way round:", (B @ A).shape)
```

Output:

```text
one bill: 10
three bills: [10  8 10]
[[ 2  9]
 [11  9]]
other way round: (3, 3)
```

- `@` is matrix multiplication. With two vectors it gives their dot product [S13].
- `A @ B` gives the same four numbers that we found by hand.
- `B @ A` has shape (3, 3), not (2, 2). So the order matters: **A @ B is generally not the same as B @ A**.

:::warning `*` is not `@`
`*` multiplies matching entries and keeps the shape. `@` does rows times columns. Both may run without an error, and the answers are different.
:::

```python
P = np.array([[1, 2], [3, 4]])
Q = np.array([[10, 0], [0, 10]])
print("P * Q\n", P * Q)
print("P @ Q\n", P @ Q)
```

Output:

```text
P * Q
 [[10  0]
 [ 0 40]]
P @ Q
 [[10 20]
 [30 40]]
```

### Ten scores for every digit

```python
rng = np.random.default_rng(0)
W = rng.normal(size=(64, 10))
scores = flat @ W
print("scores:", scores.shape)
print("best guess for the first digit:", scores[0].argmax(), "true digit:", digits.target[0])
print("right answers:", f"{(scores.argmax(axis=1) == digits.target).mean():.1%}")
```

Output:

```text
scores: (1797, 10)
best guess for the first digit: 7 true digit: 0
right answers: 10.8%
```

- `default_rng(0)` makes random numbers. The `0` is a **seed**: with the same seed you get the same numbers every time.
- `rng.normal(size=(64, 10))` fills a matrix with random numbers. These are untrained parameters.
- `argmax` gives the position of the largest entry. With `axis=1` it does so for each row.

The network has learned nothing yet, so its answers are about as good as guessing among ten digits. Module 2 shows how to improve `W`.

### Broadcasting in code

```python
M = np.array([[10, 20, 30], [40, 50, 60]])
print(M + 5)
print(M + np.array([1, 2, 3]))
print(M + np.array([[100], [200]]))
```

Output:

```text
[[15 25 35]
 [45 55 65]]
[[11 22 33]
 [41 52 63]]
[[110 120 130]
 [240 250 260]]
```

The last line adds 100 to the first row and 200 to the second, because the shape (2, 1) is stretched along the columns.

:::warning Broadcasting can hide a mistake
A vector with shape (3,) plus one with shape (3, 1) does not give 3 numbers. It gives 9, with no error message.
:::

```python
a = np.array([1, 2, 3])
b = np.array([[1], [2], [3]])
print((a + b).shape)
print(a + b)
```

Output:

```text
(3, 3)
[[2 3 4]
 [3 4 5]
 [4 5 6]]
```

### Common errors and how to fix them

```python
A = np.ones((2, 3))
B = np.ones((2, 3))
A @ B  # error
```

Output:

```text
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)
```

The inner sizes are 3 and 2, and they do not match. If you want each row of `A` with each row of `B`, turn `B` round with `B.T`, which swaps rows and columns.

```python
print((A @ B.T).shape)
```

Output:

```text
(2, 2)
```

```python
np.arange(12).reshape(5, 3)  # error
```

Output:

```text
ValueError: cannot reshape array of size 12 into shape (5,3)
```

12 numbers cannot fill 5 × 3 = 15 places. Use sizes whose product is 12, or put `-1` in one place.

```python
np.ones((4, 3)) + np.ones(4)  # error
```

Output:

```text
ValueError: operands could not be broadcast together with shapes (4,3) (4,)
```

The last sizes are 3 and 4. To add one number to each row, give the vector a second axis of size 1:

```python
print((np.ones((4, 3)) + np.ones(4).reshape(4, 1)).shape)
```

Output:

```text
(4, 3)
```

### Practice examples

**Practice 1.** Make the 10 × 10 multiplication table with one line of broadcasting.

```python
n = np.arange(1, 11)
table = n.reshape(10, 1) * n
print(table[:3])
```

Output:

```text
[[ 1  2  3  4  5  6  7  8  9 10]
 [ 2  4  6  8 10 12 14 16 18 20]
 [ 3  6  9 12 15 18 21 24 27 30]]
```

**Practice 2.** Final marks for five students. The project counts 0.2, the test 0.3 and the exam 0.5.

```python
marks = np.array([[80, 70, 90], [60, 85, 75], [95, 90, 88], [50, 40, 65], [70, 75, 60]])
weights = np.array([0.2, 0.3, 0.5])
print(marks @ weights)
```

Output:

```text
[82.  75.  90.  54.5 66.5]
```

**Practice 3.** One-hot encode a list of colours.

```python
colours = ["red", "blue", "green", "red"]
names = ["red", "green", "blue"]
codes = [names.index(c) for c in colours]
print(np.eye(3, dtype=int)[codes])
```

Output:

```text
[[1 0 0]
 [0 0 1]
 [0 1 0]
 [1 0 0]]
```

`np.eye(3)` is a 3 × 3 matrix with 1 on the diagonal. Choosing its rows by number gives the one-hot vectors.

**Practice 4.** Which average picture is the darkest: that of 0, 1 or 8?

```python
for d in (0, 1, 8):
    print(d, f"{images[digits.target == d].mean():.2f}")
```

Output:

```text
0 4.95
1 4.89
8 5.16
```

`digits.target == d` is an array of true and false values, one for each picture. Such an array is called a **mask**. Between square brackets, it keeps only the entries where it is true. Higher numbers mean more ink, so the average 8 is the darkest of the three.

**Practice 5.** Make each column have an average of 0, which networks like. You will see why in Module 3.

```python
X = np.array([[1.0, 200.0], [2.0, 400.0], [3.0, 600.0]])
centred = X - X.mean(axis=0)
print(centred)
print("new averages:", centred.mean(axis=0))
```

Output:

```text
[[  -1. -200.]
 [   0.    0.]
 [   1.  200.]]
new averages: [0. 0.]
```

## Common mistakes

:::warning Reading a shape in the wrong order
(3, 5) means 3 rows and 5 columns, not the reverse. Say "rows, columns" aloud until it is a habit.
:::

:::warning Believing that no error means no mistake
Reshaping in the wrong order, using `*` for `@`, and unwanted broadcasting all run quietly. Print the shapes, and look at the picture.
:::

:::warning Mixing up (3,) and (3, 1)
The first has one axis. The second has two axes and is a matrix with a single column. They behave differently in broadcasting.
:::

:::warning Numbering categories 1, 2, 3
This invents an order and distances that do not exist. Use one-hot encoding.
:::

## Key points

:::key Everything becomes a tensor
Scalars, vectors and matrices are tensors with 0, 1 and 2 axes. The shape gives the size along each axis.
:::

:::key The shape rule for multiplication
(m, k) times (k, n) gives (m, n). The inner sizes must match.
:::

:::key The broadcasting rule
Compare from the last axis. Sizes fit if they are equal or if one of them is 1.
:::

:::key Reshaping
It keeps every number and changes only the arrangement, so the number of entries must stay the same.
:::

:::key A good habit
Before you write a line, say which shape should come out. Then print it and check.
:::

## Exam practice

**Short questions**

1. *Define a tensor, and name the tensors with 0, 1 and 2 axes.* (3 marks)

   **Model answer:** A tensor is a set of numbers arranged along a fixed number of directions, called axes. With 0 axes it is a scalar, with 1 a vector and with 2 a matrix.

2. *Can a matrix with shape (4, 7) be multiplied by one with shape (7, 2)? If so, give the shape of the result.* (2 marks)

   **Model answer:** Yes. The inner sizes are both 7. The result has shape (4, 2).

3. *Find the dot product of (1, 4, 2) and (3, 0, 5).* (2 marks)

   **Model answer:** 1×3 + 4×0 + 2×5 = 13.

4. *Why is one-hot encoding better than writing 1, 2, 3 for three colours?* (2 marks)

   **Model answer:** The numbers 1, 2 and 3 suggest an order and distances between the colours that do not exist. One-hot encoding gives every colour its own place, so no colour is treated as larger than another.

**Long questions**

5. *A = [[2, 0], [1, 3]] and B = [[1, 4], [2, 1]]. Work out AB and BA, and say what they show.* (8 marks)

   **Model answer:** AB: the first row is 2×1 + 0×2 = 2 and 2×4 + 0×1 = 8. The second row is 1×1 + 3×2 = 7 and 1×4 + 3×1 = 7. So AB = [[2, 8], [7, 7]]. BA: the first row is 1×2 + 4×1 = 6 and 1×0 + 4×3 = 12. The second row is 2×2 + 1×1 = 5 and 2×0 + 1×3 = 3. So BA = [[6, 12], [5, 3]]. The two results are different, which shows that the order matters in matrix multiplication.

6. *State the broadcasting rule. Use it to decide whether (5, 1, 4) and (3, 1) fit, and give the shape of the result.* (8 marks)

   **Model answer:** Shapes are compared from the last axis to the first. Two sizes fit if they are equal or if one of them is 1, and a missing axis counts as 1. Here the last sizes are 4 and 1, which fit and give 4. The next are 1 and 3, which fit and give 3. The first are 5 and a missing axis, which counts as 1, so they fit and give 5. The result has shape (5, 3, 4).

## Sources

- [S7] Drapeau, Stripe, 2023
- [S9] Alpaydin and Kaynak, handwritten digits, 1998
- [S14] NumPy manual, "NumPy: the absolute basics for beginners"
- [S10] NumPy manual, "Broadcasting"
- [S11] *Dive into Deep Learning*, section 1.3, "Linear Algebra"
- [S12] NumPy manual, `numpy.reshape`
- [S13] NumPy manual, `numpy.matmul`

Links and notes are in `sources.md`. The graphs are made by `images/topic-2-graphs.py`.
