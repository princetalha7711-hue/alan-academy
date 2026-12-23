// Apache Spark, level 2 (long-form lessons). See content/SPEC.md.
// PySpark does not run in the browser. Exercises use pandas / scikit-learn equivalents,
// and MINI_SPARK (copied verbatim from spark-l1.js) for the broadcast-join exercise.

const MINI_SPARK = `# MINI_SPARK: a small in-browser stand-in for PySpark's RDD API (same method names).
# Data lives in partitions (Python lists). Narrow transformations run partition by partition.
# reduceByKey and groupByKey move records between partitions (a shuffle) and count them
# in sc.shuffle_records. Transformations are lazy: nothing runs until an action
# (collect, count, take, reduce). Every action adds 1 to sc.jobs.
import zlib
from functools import reduce as _reduce

def _part(key, n):
    return zlib.crc32(repr(key).encode()) % n

class RDD:
    def __init__(self, sc, compute, n):
        self.sc, self._compute, self._n = sc, compute, n
    def getNumPartitions(self):
        return self._n
    def _narrow(self, f):
        parent = self
        return RDD(self.sc, lambda: [list(f(iter(p))) for p in parent._compute()], self._n)
    def map(self, f): return self._narrow(lambda it: map(f, it))
    def filter(self, f): return self._narrow(lambda it: filter(f, it))
    def flatMap(self, f): return self._narrow(lambda it: (y for x in it for y in f(x)))
    def mapPartitions(self, f): return self._narrow(f)
    def mapValues(self, f): return self._narrow(lambda it: ((k, f(v)) for k, v in it))
    def glom(self): return self._narrow(lambda it: iter([list(it)]))
    def _shuffle(self, local, merge, n):
        parent, sc = self, self.sc
        n = n or self._n
        def compute():
            out = [dict() for _ in range(n)]
            for p in parent._compute():
                for k, v in local(p):
                    sc.shuffle_records += 1
                    d = out[_part(k, n)]
                    d[k] = merge(d[k], v) if k in d else v
            return [list(d.items()) for d in out]
        return RDD(sc, compute, n)
    def reduceByKey(self, f, numPartitions=None):
        def local(p):
            acc = {}
            for k, v in p:
                acc[k] = f(acc[k], v) if k in acc else v
            return acc.items()
        return self._shuffle(local, f, numPartitions)
    def groupByKey(self, numPartitions=None):
        return self._shuffle(lambda p: ((k, [v]) for k, v in p), lambda a, b: a + b, numPartitions)
    def collect(self):
        self.sc.jobs += 1
        return [x for p in self._compute() for x in p]
    def count(self): return len(self.collect())
    def take(self, n): return self.collect()[:n]
    def reduce(self, f): return _reduce(f, self.collect())

class SparkContext:
    defaultParallelism = 2
    def __init__(self): self.reset_metrics()
    def reset_metrics(self):
        self.jobs, self.shuffle_records = 0, 0
    def parallelize(self, data, numSlices=None):
        data = list(data)
        n = numSlices or self.defaultParallelism
        parts = [data[i * len(data) // n:(i + 1) * len(data) // n] for i in range(n)]
        return RDD(self, lambda: [list(p) for p in parts], n)

sc = SparkContext()
`;


export default {
  'sp-2-1': {
    minutes: 50,
    objectives: [
      'Write groupBy/agg queries and predict how Spark executes them with partial aggregation and one shuffle',
      'Choose the right join type (inner, left, semi, anti) and detect row fan-out before it corrupts a total',
      'Explain broadcast hash join and sort-merge join, and decide which one a query should use',
      'Define window functions with partitionBy, orderBy and an explicit frame, and compute lag, running totals and ranks',
      'Translate each Spark construct into its pandas equivalent and check the results by hand',
    ],
    prerequisites: ['sp-1-2', 'sp-1-3'],
    sections: [
      { h: 'Where the expensive work lives', md: `Most Spark jobs you will write in practice are a short list of verbs: read, filter, add columns, **aggregate**, **join**, and compute something **per group over an ordering**. The first three are narrow operations. Each partition is processed on its own and nothing moves between machines. The last three are where the cost of a job sits, because each one needs rows with the same key to end up in the same place.

In level 1 you saw this at the RDD level: reduceByKey triggers a shuffle, and combining values before the shuffle keeps it small. This lesson moves up to the DataFrame API, where you describe the result and Catalyst picks the physical strategy. You still need the RDD intuition, because Catalyst's choices are the same ideas with better bookkeeping:

- **groupBy().agg()** becomes a partial aggregate on each partition, one shuffle, and a final aggregate.
- **join()** becomes either a broadcast of the small side or a shuffle and sort of both sides.
- **Window** functions become a shuffle by the partition key, a sort within each partition, and a single ordered pass.

If you can say which of these a query triggers and how many rows each one moves, you can predict most of its running time before you run it. That is the skill this lesson builds.` },

      { h: 'Aggregations with groupBy and agg', md: `Take six orders, small enough to follow by hand:

| order_id | customer | amount |
|---|---|---|
| 1 | A | 30 |
| 2 | B | 50 |
| 3 | A | 20 |
| 4 | C | 40 |
| 5 | B | 20 |
| 6 | A | 40 |

Total spend per customer: A has 30 + 20 + 40 = 90 over 3 orders, B has 50 + 20 = 70 over 2, C has 40 over 1. The grand total is 200, and 90 + 70 + 40 = 200 confirms nothing was lost.

In PySpark you name every output column explicitly:

~~~python
from pyspark.sql import functions as F

per_customer = (orders
    .groupBy("customer")
    .agg(F.count("*").alias("n_orders"),
         F.sum("amount").alias("revenue"),
         F.avg("amount").alias("avg_amount"),
         F.countDistinct("order_date").alias("active_days")))
~~~

Suppose rows 1 to 3 sit in partition 0 and rows 4 to 6 in partition 1. Spark does not ship six raw rows across the network. Each partition first computes a **partial aggregate**: partition 0 produces A: (sum 50, count 2) and B: (50, 1); partition 1 produces C: (40, 1), B: (20, 1) and A: (40, 1). Those five partial rows are shuffled by hash of customer, and the final step merges them: A (90, 3), B (70, 2), C (40, 1). In the physical plan this shows up as HashAggregate, Exchange hashpartitioning(customer), HashAggregate.

The average is computed from the merged sum and count, 90 / 3 = 30 for A. Averaging the partition averages would give (25 + 40) / 2 = 32.5, which is wrong. This is the (sum, count) pattern from level 1, done for you by Spark.

Two aggregate functions do not reduce as nicely. **countDistinct** has to keep the set of distinct values per key, which can be large; when an estimate is enough, **F.approx_count_distinct(col, rsd=0.05)** uses a HyperLogLog sketch of fixed size. **Exact percentiles** need sorting; **F.percentile_approx(col, 0.5)** gives an approximate median with bounded memory. On billions of rows, the approximate versions are usually the right default for dashboards, and the exact ones for regulatory or financial figures where the number must be reproducible to the unit.`,
        check: { q: 'Partition 0 holds A amounts [10, 30] and partition 1 holds A amounts [20]. What does the final aggregate step receive for A, and what avg does it output?',
          options: ['Partial rows (40, 2) and (20, 1); avg 20', 'Partial averages 20 and 20; avg 20', 'Three raw rows; avg 20', 'Partial rows (40, 2) and (20, 1); avg 30'],
          answer: 0, why: 'Each partition sends (sum, count). The merge gives (60, 3) and 60 / 3 = 20. Spark never averages partial averages, which only coincidentally agrees here.' } },

      { h: 'Join types and the fan-out trap', md: `Add a customers table with a region per customer:

| customer | region |
|---|---|
| A | North |
| B | South |
| D | East |

Joined on customer, the six orders give different results by join type:

- **inner**: orders whose customer exists on both sides. A's 3 and B's 2 orders: 5 rows. Order 4 (customer C) disappears and so does D.
- **left**: all 6 orders; order 4 gets a null region.
- **left_semi**: the 5 orders that have a match, with only the orders columns. It is a filter, not a join that adds columns, and it never duplicates rows.
- **left_anti**: the orders with no match, here only order 4. This is the standard way to find orphan records: claims whose provider is missing from the provider master, events from unknown devices.
- **full**: everything from both sides, nulls where there is no partner, so 7 rows (6 orders plus D).

~~~python
orders.join(customers, on="customer", how="left")
orders.join(customers, on="customer", how="left_anti")   # orphans
~~~

Now the error that silently corrupts more reports than any other. Suppose the customers table contains A twice, because the source system sent the same record in two loads. The inner join now matches each of A's 3 orders with 2 customer rows: 6 rows for A instead of 3, and A's revenue becomes 180 instead of 90. Nothing fails. The total just grows.

The defence is to know the **grain** of each side, meaning what one row represents, and to enforce it. Before joining a fact table to a dimension, check that the dimension key is unique: compare customers.count() with customers.select("customer").distinct().count(), or deduplicate explicitly. After a join that should not add rows, compare row counts before and after. That one assertion catches most fan-out bugs.

Two more details matter in practice. Null keys never match in an equi-join, because NULL = NULL is not true; if you need nulls to pair up, use a null-safe condition, orders.customer.eqNullSafe(customers.customer). And when both sides have a column with the same name besides the key, joining with on="customer" (a string or list) keeps one copy of the key, while joining with an expression keeps both, which leads to ambiguous-column errors later.`,
        check: { q: 'A claims table has 1,000 rows. You left join it to a provider table on provider_id and get 1,042 rows. What is the most likely cause?',
          options: ['Some provider_id values repeat in the provider table', 'Some claims have a null provider_id, which adds rows', 'Some providers have no claims, so they are added in', 'The left join dropped claims that had no provider'],
          answer: 0, why: 'A left join keeps every left row at least once. It can only add rows when a key matches several right rows. Null keys and unmatched providers do not change the left row count.' } },

      { h: 'Join strategies: broadcast hash and sort-merge', md: `A join is logically defined by its keys and type. Physically, Spark has to bring matching keys together, and it has two main ways of doing it for equality joins.

**Broadcast hash join.** If one side is small, Spark collects it to the driver, builds a hash table and sends a copy to every executor. Each task of the big side then streams its own partition and looks each key up in the local hash table. The big side **never moves**. There is no shuffle and no sort.

**Sort-merge join.** If both sides are large, Spark shuffles both by hash of the join key into the same number of partitions (spark.sql.shuffle.partitions, 200 by default), sorts each partition by key, and walks the two sorted streams together, like merging two sorted lists. Every row of both tables crosses the network once and is sorted, but memory use stays bounded because nothing needs to fit in a hash table.

Some arithmetic makes the trade-off concrete. Orders: 200 GB. Customers: 5 MB. A cluster with 100 executors.

- Broadcast: 5 MB sent to each of 100 executors, about 500 MB moved in total. The 200 GB stays where it is.
- Sort-merge: about 200 GB plus 5 MB shuffled, then sorted.

The broadcast moves roughly 400 times less data. Now change customers to 50 GB. Broadcasting means 50 GB in memory on every executor, which will not fit; sort-merge is the only sane option.

Spark chooses automatically using size estimates. A side whose estimated size is below **spark.sql.autoBroadcastJoinThreshold** (10 MB by default) is broadcast. You can force it with a hint:

~~~python
from pyspark.sql.functions import broadcast

enriched = orders.join(broadcast(customers), "customer", "left")
enriched.explain()   # look for BroadcastHashJoin rather than SortMergeJoin
~~~

Three rules constrain the choice. The broadcast side must be the side that is not preserved: in a left join only the right side can be broadcast, and a full outer join cannot use a broadcast hash join at all. Size estimates after filters and aggregations can be wrong, so a table that is small in reality may be planned as a sort-merge join. And since Spark 3.2, **Adaptive Query Execution** is on by default: after a shuffle stage finishes, Spark knows the real sizes and can switch a planned sort-merge join to a broadcast join, or split skewed partitions in a sort-merge join. Level 3 covers tuning in depth; for now, read explain() and know which strategy you got.`,
        figure: { caption: 'Left: in a broadcast hash join each executor receives a full copy of the small table and the large table stays in place. Right: in a sort-merge join both tables are shuffled by hash of the key, then each partition is sorted and merged.',
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><text x="160" y="20" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Broadcast hash join</text><text x="480" y="20" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">Sort-merge join</text><line x1="320" y1="10" x2="320" y2="290" stroke-dasharray="4 4"/><rect x="100" y="34" width="120" height="30" rx="4" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="160" y="54" text-anchor="middle" fill="currentColor" stroke="none">customers (5 MB)</text><line x1="160" y1="64" x2="60" y2="118" marker-end="url(#ah)"/><line x1="160" y1="64" x2="160" y2="118" marker-end="url(#ah)"/><line x1="160" y1="64" x2="260" y2="118" marker-end="url(#ah)"/><text x="212" y="96" fill="currentColor" stroke="none">copy to every executor</text><g><rect x="20" y="120" width="80" height="110" rx="4" fill="var(--fig-soft)"/><rect x="28" y="130" width="64" height="26" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="60" y="148" text-anchor="middle" fill="currentColor" stroke="none">hash tbl</text><rect x="28" y="166" width="64" height="54" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="60" y="190" text-anchor="middle" fill="currentColor" stroke="none">orders</text><text x="60" y="206" text-anchor="middle" fill="currentColor" stroke="none">part 1</text></g><g><rect x="120" y="120" width="80" height="110" rx="4" fill="var(--fig-soft)"/><rect x="128" y="130" width="64" height="26" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="160" y="148" text-anchor="middle" fill="currentColor" stroke="none">hash tbl</text><rect x="128" y="166" width="64" height="54" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="160" y="190" text-anchor="middle" fill="currentColor" stroke="none">orders</text><text x="160" y="206" text-anchor="middle" fill="currentColor" stroke="none">part 2</text></g><g><rect x="220" y="120" width="80" height="110" rx="4" fill="var(--fig-soft)"/><rect x="228" y="130" width="64" height="26" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="260" y="148" text-anchor="middle" fill="currentColor" stroke="none">hash tbl</text><rect x="228" y="166" width="64" height="54" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="260" y="190" text-anchor="middle" fill="currentColor" stroke="none">orders</text><text x="260" y="206" text-anchor="middle" fill="currentColor" stroke="none">part 3</text></g><text x="160" y="256" text-anchor="middle" fill="currentColor" stroke="none">large side is never shuffled</text><text x="160" y="276" text-anchor="middle" fill="currentColor" stroke="none">no sort; small side must fit in memory</text><rect x="340" y="34" width="120" height="30" rx="4" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="400" y="54" text-anchor="middle" fill="currentColor" stroke="none">orders (200 GB)</text><rect x="500" y="34" width="120" height="30" rx="4" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="560" y="54" text-anchor="middle" fill="currentColor" stroke="none">customers (50 GB)</text><line x1="400" y1="64" x2="380" y2="148" marker-end="url(#ah)"/><line x1="400" y1="64" x2="480" y2="148" marker-end="url(#ah)"/><line x1="400" y1="64" x2="580" y2="148" marker-end="url(#ah)"/><line x1="560" y1="64" x2="380" y2="148" marker-end="url(#ah)"/><line x1="560" y1="64" x2="480" y2="148" marker-end="url(#ah)"/><line x1="560" y1="64" x2="580" y2="148" marker-end="url(#ah)"/><text x="480" y="112" text-anchor="middle" fill="currentColor" stroke="none">shuffle both by hash(key)</text><rect x="345" y="150" width="70" height="80" rx="4" fill="var(--fig-soft)"/><text x="380" y="176" text-anchor="middle" fill="currentColor" stroke="none">keys 0</text><text x="380" y="196" text-anchor="middle" fill="currentColor" stroke="none">sort</text><text x="380" y="216" text-anchor="middle" fill="currentColor" stroke="none">merge</text><rect x="445" y="150" width="70" height="80" rx="4" fill="var(--fig-soft)"/><text x="480" y="176" text-anchor="middle" fill="currentColor" stroke="none">keys 1</text><text x="480" y="196" text-anchor="middle" fill="currentColor" stroke="none">sort</text><text x="480" y="216" text-anchor="middle" fill="currentColor" stroke="none">merge</text><rect x="545" y="150" width="70" height="80" rx="4" fill="var(--fig-soft)"/><text x="580" y="176" text-anchor="middle" fill="currentColor" stroke="none">keys 2</text><text x="580" y="196" text-anchor="middle" fill="currentColor" stroke="none">sort</text><text x="580" y="216" text-anchor="middle" fill="currentColor" stroke="none">merge</text><text x="480" y="256" text-anchor="middle" fill="currentColor" stroke="none">every row of both sides moves once</text><text x="480" y="276" text-anchor="middle" fill="currentColor" stroke="none">bounded memory; scales to any size</text></svg>` },
        check: { q: 'You run orders LEFT JOIN customers where customers is 3 MB and orders is 1 TB. Which side can Spark broadcast?',
          options: ['customers, the right side', 'orders, the left side', 'Either side', 'Neither: left joins always use sort-merge'],
          answer: 0, why: 'In a left join the left side is preserved, so it must be streamed. The right side is the build side and can be broadcast; at 3 MB it is under the 10 MB default threshold.' } },

      { h: 'Window functions: a value per row, computed over a group', md: `groupBy collapses each group to one row. Often you want to keep every row and attach something computed from its neighbours: the previous order amount, a running total, a rank within the customer, a 3-month rolling cost. That is what **window functions** do.

A window specification has three parts:

- **partitionBy**: which rows form a group (one customer). Not to be confused with the physical partitions of a DataFrame, although Spark does shuffle by this key.
- **orderBy**: the order of rows within the group (by date).
- **frame**: which rows around the current one the function sees, written rowsBetween(start, end) or rangeBetween(start, end), where 0 is the current row, negative numbers are earlier and Window.unboundedPreceding is the start of the group.

Take customer A's orders sorted by order_id: 30, 20, 40.

| order | amount | lag(amount) | running sum | 2-row moving sum |
|---|---|---|---|---|
| 1 | 30 | null | 30 | 30 |
| 3 | 20 | 30 | 50 | 50 |
| 6 | 40 | 20 | 90 | 60 |

The moving sum uses the frame rowsBetween(-1, 0): the previous row and the current one, so 20 + 40 = 60 on the last row.

~~~python
from pyspark.sql import Window

w = Window.partitionBy("customer").orderBy("order_id")
running = w.rowsBetween(Window.unboundedPreceding, Window.currentRow)
moving2 = w.rowsBetween(-1, Window.currentRow)

orders = (orders
    .withColumn("prev_amount", F.lag("amount", 1).over(w))
    .withColumn("running_sum", F.sum("amount").over(running))
    .withColumn("moving2", F.sum("amount").over(moving2))
    .withColumn("rank_in_customer",
                F.dense_rank().over(Window.partitionBy("customer")
                                          .orderBy(F.desc("amount")))))
~~~

The three ranking functions differ only in how they treat ties. For amounts 90, 80, 80, 70 in descending order: **row_number** gives 1, 2, 3, 4 (ties broken arbitrarily, so add a tiebreak column if you need determinism); **rank** gives 1, 2, 2, 4 (a gap after the tie); **dense_rank** gives 1, 2, 2, 3 (no gap).

**Rows versus range.** rowsBetween counts physical rows. rangeBetween works on the value of the orderBy column, so rangeBetween(-2, 0) on a month index means "this month and the two before it", whether or not every month has a row. If a provider has no claims in February, a 3-row frame over monthly rows silently spans December to March, while a 3-month range frame does not. Rolling time windows almost always want range semantics, or a complete calendar of rows.

**The default frame trap.** If you give orderBy and no frame, Spark uses RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW. With ties in the order column, all tied rows are "current" together and get the same running total. With no orderBy at all, the frame is the whole group. State the frame explicitly whenever the function is an aggregate.`,
        figure: { caption: 'One window partition (customer C1) sorted by date. For the current row, ROWS BETWEEN 2 PRECEDING AND CURRENT ROW covers three physical rows; the running-total frame covers everything from the first row.',
          svg: `<svg viewBox="0 0 640 260" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><text x="20" y="24" fill="currentColor" stroke="none" font-weight="bold">partitionBy(customer = C1), orderBy(order_date)</text><g><rect x="20" y="50" width="100" height="40" fill="var(--fig-soft)"/><text x="70" y="75" text-anchor="middle" fill="currentColor" stroke="none">Jan 05: 120</text><rect x="125" y="50" width="100" height="40" fill="var(--fig-soft)"/><text x="175" y="75" text-anchor="middle" fill="currentColor" stroke="none">Jan 20: 60</text><rect x="230" y="50" width="100" height="40" fill="var(--fig-soft)"/><text x="280" y="75" text-anchor="middle" fill="currentColor" stroke="none">Feb 15: 90</text><rect x="335" y="50" width="100" height="40" fill="var(--fig-accent)" fill-opacity="0.45"/><text x="385" y="75" text-anchor="middle" fill="currentColor" stroke="none">Mar 09: 150</text><rect x="440" y="50" width="100" height="40" fill="var(--fig-soft)"/><text x="490" y="75" text-anchor="middle" fill="currentColor" stroke="none">Apr 02: 70</text></g><text x="385" y="110" text-anchor="middle" fill="currentColor" stroke="none">current row</text><path d="M125 130 V145 H435 V130" stroke="var(--fig-accent-2)" stroke-width="2"/><text x="280" y="166" text-anchor="middle" fill="currentColor" stroke="none">rowsBetween(-2, 0): 60 + 90 + 150 = 300</text><path d="M20 190 V205 H435 V190" stroke="currentColor" stroke-width="2"/><text x="228" y="226" text-anchor="middle" fill="currentColor" stroke="none">rowsBetween(unboundedPreceding, 0): 120 + 60 + 90 + 150 = 420</text><text x="490" y="110" text-anchor="middle" fill="currentColor" stroke="none">not yet visible</text></svg>` },
        check: { q: 'Monthly rows for a provider exist for Jan, Feb and Apr (no March row). On the April row, what does F.sum("cost").over(w.rowsBetween(-2, 0)) cover?',
          options: ['Jan, Feb and Apr', 'Feb, Mar and Apr', 'Only Apr, because March is missing', 'Feb and Apr'],
          answer: 0, why: 'A rows frame counts physical rows: the two rows before April are Jan and Feb. For a true three-month window you need rangeBetween on a month index or a complete calendar of months.' } },

      { h: 'The same logic in pandas', md: `The browser exercise below uses pandas for the DataFrame parts and MINI_SPARK, the small RDD engine from level 1, for the join. The mapping from Spark is direct, and knowing it is useful on its own: pandas is what you use to test Spark logic on a sample before running it on the cluster.

| Spark | pandas |
|---|---|
| groupBy("k").agg(F.sum("x").alias("t")) | df.groupby("k", as_index=False).agg(t=("x", "sum")) |
| a.join(b, "k", "left") | a.merge(b, on="k", how="left") |
| join with how="left_anti" | a.merge(b, on="k", how="left", indicator=True), keep _merge == "left_only" |
| dropDuplicates(["k"]) on the dimension | b.drop_duplicates(subset="k") |
| F.lag("x").over(w) | df.sort_values(...).groupby("k")["x"].shift(1) |
| running F.sum over unbounded frame | groupby("k")["x"].cumsum() |
| rowsBetween(-2, 0) sum | groupby("k")["x"].transform(lambda s: s.rolling(3, min_periods=1).sum()) |
| row_number / rank / dense_rank | groupby("k")["x"].rank(method="first" / "min" / "dense") |

One difference bites people: pandas operations like shift and cumsum depend on the current row order of the frame, so you must sort by the key and the order column first. Spark's window has the order inside its definition, which is safer. The pandas rank method="first" breaks ties by current row order, which is also why you sort first.

A broadcast join in RDD terms is simply a dictionary lookup inside map. The small table becomes a Python dict captured by the function, every partition of the big RDD looks keys up locally, and no record has to cross a shuffle to perform the join. In real PySpark you would wrap the dict in sc.broadcast(lookup) so it is shipped once per executor rather than once per task; MINI_SPARK runs in one process, so a closure is enough.

~~~python
lookup = dict(customers)                     # small side, deduplicated by the dict
pairs = orders_rdd.map(lambda o: (lookup.get(o[1], "UNKNOWN"), (o[3], 1)))
totals = pairs.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
~~~

The only shuffle is the reduceByKey, and its map-side combine means each partition sends at most one record per region.`,
        check: { q: 'In pandas you compute df.groupby("customer")["amount"].shift(1) without sorting first. What goes wrong?',
          options: ['"Previous" follows the current row order, not the dates', 'pandas raises an error, because the frame is not sorted first', 'shift ignores the groups and moves the whole column down one', 'Nothing: groupby sorts the rows by their date automatically'],
          answer: 0, why: 'groupby sorts group keys, not the rows within a group. shift takes the previous row in the current order of the frame, so you must sort by customer and date first.' } },

      { h: 'Pitfalls and where this is used', md: `**Skewed keys.** If one key holds a large fraction of the rows (a default customer id, a null bucket, a national provider in a claims table), one task in the shuffle gets that whole key and runs long after the others finish. Symptoms: a stage where 199 tasks take seconds and one takes 20 minutes. Filter or handle the hot key separately, and let AQE's skew-join handling split oversized partitions.

**Windows without a partition key.** Window.orderBy("date") with no partitionBy moves every row into a single partition to sort it, and Spark warns about it in the logs. It works on a sample and fails on the full table. Global rankings should usually be computed differently, for example with a groupBy to a small result first.

**Aggregating at the wrong grain.** Join first and aggregate second, and a one-to-many join may duplicate the measure you sum. Aggregate the many side to the grain of the join key first, then join.

**Trusting size estimates.** A table read from CSV with no statistics can be estimated as huge or tiny. If the plan shows SortMergeJoin against a table you know is small, hint the broadcast; if it shows BroadcastHashJoin against a table that grew, an executor will run out of memory.

In **healthcare**, these three operations are the backbone of claims and electronic health record analytics: claims joined to provider and member dimensions, aggregated per provider-month, with windows for rolling utilisation and readmission flags (a second admission within 30 days of a discharge is a lag over admissions ordered by date). In **business**, the same patterns compute customer lifetime value (a running sum), churn features (days since the previous order, a lag), and top-N products per region (a rank in a window). The project for this course builds exactly such a pipeline on hospital claims.` },
    ],
    caseStudy: { title: 'A provider dashboard that doubled overnight', domain: 'medicine', md: `A regional health insurer computes a monthly dashboard of paid amounts per provider from 1.2 billion claim lines. The job joins claim lines to a provider dimension, aggregates per provider and month, and adds a rolling three-month total with a window function.

One Monday the cardiology total for March came out at 41.8 million instead of the usual 20 to 22 million. No job failed. The analyst on call compared row counts: the claim lines after the join numbered 1.31 billion, about 110 million more than before the join. A left join that adds rows means duplicate keys on the right side. The provider dimension, about 380,000 rows, had been reloaded by an upstream team without deduplication, and 9,400 cardiology providers appeared twice. Their lines were counted twice.

The fix had three parts. First, the provider dimension was deduplicated at the start of the job, keeping the latest record per provider_id with a row_number window ordered by update time. Second, the job now asserts that the post-join row count equals the pre-join count and stops otherwise. Third, the window frame was reviewed. The rolling total had been written as rowsBetween(-2, 0) over monthly rows, and for small providers with months of no claims the "three-month" total sometimes spanned five calendar months. It was rewritten with rangeBetween(-2, 0) over a month index (year times 12 plus month).

Performance was also checked. The provider dimension is about 60 MB after column pruning, above the 10 MB default broadcast threshold, so the plan used a sort-merge join that shuffled all 1.2 billion claim lines. Broadcasting it explicitly with broadcast(providers) removed that shuffle. The join stage went from roughly 14 minutes to about 4 on the same cluster; the only remaining shuffle in the job was the aggregation, whose partial aggregates are tiny compared with the raw lines.

The lessons generalise: know the grain of every table, assert row counts around joins, choose window frames by calendar semantics, and read the physical plan instead of assuming the join strategy.` },
    mistakes: [
      'Joining to a dimension table without checking that its key is unique. Compare count() with the distinct key count, or deduplicate first, and assert that a left join did not add rows.',
      'Averaging partial averages, or averaging a pre-aggregated average column again. Carry sums and counts and divide at the end.',
      'Using rowsBetween for calendar windows over data with gaps. Use rangeBetween on a numeric date or month index, or build a complete calendar first.',
      'Relying on the default window frame for running aggregates. With orderBy and ties, RANGE semantics give tied rows the same running total; specify rowsBetween explicitly.',
      'Using row_number for deduplication or top-N without a deterministic tiebreak column, so reruns choose different rows.',
      'Broadcasting a table that is only small today. Check its size in the plan and revisit hints when the table grows.',
    ],
    interview: [
      { q: 'Explain the difference between a broadcast hash join and a sort-merge join, and when Spark picks each.', a: 'A broadcast hash join sends a full copy of the small side to every executor, builds a hash table and streams the large side through it with no shuffle; it needs the small side to fit in memory. A sort-merge join shuffles both sides by the join key, sorts each partition and merges them; it moves all data but works at any size. Spark broadcasts a side whose estimated size is below spark.sql.autoBroadcastJoinThreshold (10 MB by default), respects broadcast hints, and with AQE can switch to broadcast at runtime once real sizes are known. The broadcast side must be the non-preserved side of an outer join.' },
      { q: 'Your join result has more rows than the left table, but it is a left join. Why, and how would you fix it?', a: 'The right side has duplicate keys, so some left rows match several right rows. I would check the grain of the right table by comparing its count to the distinct key count, find which keys repeat, and decide the correct rule: exact duplicates get dropDuplicates, versioned records keep the latest with a row_number window. Then I would add an assertion on row counts around the join.' },
      { q: 'What is the difference between rowsBetween and rangeBetween?', a: 'rowsBetween counts physical rows relative to the current one. rangeBetween uses the value of the orderBy expression, so rangeBetween(-2, 0) over a month index includes rows whose month is within two of the current month, regardless of how many rows exist. For time-based rolling metrics with gaps, range is correct; rows is correct for "the last N events".' },
      { q: 'How do rank, dense_rank and row_number differ?', a: 'For values 90, 80, 80, 70 in descending order: row_number gives 1, 2, 3, 4, breaking ties arbitrarily unless you add a tiebreak; rank gives 1, 2, 2, 4; dense_rank gives 1, 2, 2, 3. Use row_number to pick exactly one row per group, dense_rank for "top 3 distinct values", rank when gaps should reflect how many rows came before.' },
      { q: 'Why is countDistinct expensive, and what would you use instead on a large table?', a: 'It must keep the set of distinct values per group until the final merge, so memory and shuffle grow with the number of distinct values, not with the number of groups. If an estimate is acceptable, approx_count_distinct uses a HyperLogLog sketch of fixed size with a configurable relative error, which merges cheaply across partitions.' },
    ],
    keyPoints: [
      'groupBy().agg() runs as partial aggregation per partition, one shuffle, and a final merge; averages are merged from sums and counts.',
      'Join types answer different questions: left_semi filters to matches, left_anti finds orphans, and only a duplicate key on the other side can add rows to a left join.',
      'Broadcast hash join avoids shuffling the large side and needs the small side to fit in memory; sort-merge join shuffles and sorts both sides and works at any size.',
      'Spark broadcasts below spark.sql.autoBroadcastJoinThreshold (10 MB by default), honours broadcast() hints, and with AQE can change the strategy at runtime.',
      'A window has partitionBy, orderBy and a frame; always state the frame for aggregates, and use range frames for calendar windows over data with gaps.',
      'row_number, rank and dense_rank differ only in ties; add a tiebreak column when you need deterministic results.',
      'Assert row counts around joins and know the grain of every table before you aggregate.',
    ],
    quiz: [
      { q: 'A groupBy("provider").agg(F.sum("cost")) runs on 400 partitions with 2,000 distinct providers. What is the most records each partition can send into the shuffle?',
        options: ['2,000: one partial sum per provider', 'All of its raw rows, one by one', '400, one for each of the partitions', '1, a single total for the partition'],
        answer: 0, why: 'Partial aggregation leaves at most one row per distinct key per partition, so each partition sends at most 2,000 records regardless of how many raw rows it holds.' },
      { q: 'Which query finds claims whose provider_id does not exist in the provider table?',
        options: ['claims.join(providers, "provider_id", "left_anti")', 'claims.join(providers, "provider_id", "left_semi")', 'claims.join(providers, "provider_id", "inner")', 'providers.join(claims, "provider_id", "left_anti")'],
        answer: 0, why: 'left_anti keeps left rows with no match on the right. left_semi keeps the ones that do match; the last option finds providers without claims.' },
      { q: 'You join a 2 TB events table to a 30 GB users table. The plan shows SortMergeJoin. Is that a problem?',
        options: ['No: 30 GB is too big to copy to every executor', 'Yes: you should always broadcast the smaller side', 'Yes: sort-merge joins cannot handle 2 TB of data', 'No, but only because AQE will broadcast both sides'],
        answer: 0, why: 'Broadcasting 30 GB to each executor would exhaust memory. Sort-merge is the scalable choice; tuning would focus on partition counts and skew, not on broadcasting.' },
      { q: 'With w = Window.partitionBy("k").orderBy("day") and no explicit frame, rows with the same day value get the same F.sum("x").over(w). Why?',
        options: ['The default RANGE frame includes all rows tied on day', 'Spark removes duplicate days before it sums the values', 'Window functions ignore ties and sum each day only once', 'The default frame is the whole partition, not up to now'],
        answer: 0, why: 'With an orderBy and no frame Spark uses RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, and RANGE treats all peers with the same order value as the current row.' },
      { q: 'Values in a group, sorted descending: 50, 40, 40, 30. What does rank() assign to 30?',
        options: ['4', '3', '2', '1'],
        answer: 0, why: 'rank leaves a gap after ties: 1, 2, 2, 4. dense_rank would give 3.' },
      { q: 'Why can a full outer join not use a broadcast hash join?',
        options: ['Both sides must be kept, so the broadcast side\'s misses get lost', 'Full outer joins do not support equality conditions on their keys', 'Broadcast joins only work on integer keys, never on string keys', 'Spark always disables broadcasting whenever AQE is turned on'],
        answer: 0, why: 'Each task sees only its slice of the streamed side, so no single task knows whether a broadcast row matched anywhere. Emitting unmatched broadcast-side rows needs global knowledge, which the hash-join design lacks.' },
      { q: 'For a monthly rolling 3-month cost with missing months, which construction is correct?',
        options: ['rangeBetween(-2, 0) on year * 12 + month', 'rowsBetween(-2, 0) ordered by the month', 'rowsBetween(-3, 0), to be on the safe side', 'A groupBy on month, with no window at all'],
        answer: 0, why: 'A range frame over a numeric month index covers exactly the current and two previous calendar months, whether or not each month has a row.' },
    ],
    practice: {
      type: 'code',
      prompt: `PySpark does not run in the browser, so this exercise has two parts that mirror Spark calls.

**Part 1: broadcast join on MINI_SPARK.** MINI_SPARK, the RDD engine from level 1, is loaded as **sc**, with **orders_rdd** (2 partitions of tuples (order_id, customer_id, order_date, amount)) and **CUSTOMERS**, a list of (customer_id, region) pairs that contains a duplicate. Write **revenue_by_region(orders_rdd, customers)** returning a dict region -> (revenue, n_orders). Orders with no customer go to region "UNKNOWN". Do it as a broadcast join: turn customers into a dict, look regions up inside map, then reduceByKey on (amount, 1) pairs. This mirrors orders.join(broadcast(customers), "customer_id", "left").groupBy("region").agg(F.sum("amount"), F.count("*")). The tests check that at most 5 records crossed the shuffle.

**Part 2: window features in pandas.** **orders** is a pandas DataFrame with the same rows, in scrambled order. Write **add_window_features(orders)** returning a new DataFrame sorted by customer_id then order_date, with index reset, adding:

- **prev_amount**: the previous order's amount for the same customer (NaN for the first). Mirrors F.lag("amount").over(w).
- **running_total**: cumulative amount per customer. Mirrors F.sum over rowsBetween(unboundedPreceding, currentRow).
- **rolling_3**: sum of the current and up to two previous orders per customer. Mirrors rowsBetween(-2, 0).
- **amount_rank**: dense rank of amount within the customer, largest = 1, as int. Mirrors F.dense_rank() over orderBy(F.desc("amount")).

Do not modify the input DataFrame.`,
      setup: MINI_SPARK + `
import numpy as np, pandas as pd
ORDERS = [(6, 'C1', '2024-02-15', 90), (2, 'C2', '2024-01-07', 80), (9, 'C1', '2024-03-09', 150),
          (4, 'C3', '2024-02-02', 200), (1, 'C1', '2024-01-05', 120), (10, 'C2', '2024-03-12', 30),
          (7, 'C4', '2024-02-18', 50), (3, 'C1', '2024-01-20', 60), (8, 'C3', '2024-03-01', 40),
          (5, 'C2', '2024-02-10', 80)]
CUSTOMERS = [('C1', 'North'), ('C2', 'South'), ('C3', 'North'), ('C2', 'South')]
orders_rdd = sc.parallelize(ORDERS, 2)
orders = pd.DataFrame(ORDERS, columns=['order_id', 'customer_id', 'order_date', 'amount'])
orders['order_date'] = pd.to_datetime(orders['order_date'])
`,
      starter: `def revenue_by_region(orders_rdd, customers):
    # Broadcast join: dict lookup inside map, then reduceByKey on (amount, 1)
    return {}

def add_window_features(orders):
    df = orders.copy()
    # sort, then groupby('customer_id') with shift, cumsum, rolling, rank
    return df
`,
      tests: `sc.reset_metrics()
res = revenue_by_region(orders_rdd, CUSTOMERS)
assert res == {'North': (660, 6), 'South': (190, 3), 'UNKNOWN': (50, 1)}, res
assert sc.shuffle_records <= 5, f'{sc.shuffle_records} records shuffled: combine before the shuffle'
before = orders.copy()
out = add_window_features(orders)
assert orders.equals(before), 'do not modify the input'
assert list(out['order_id']) == [1, 3, 6, 9, 2, 5, 10, 4, 8, 7], 'sort by customer_id, order_date and reset the index'
assert list(out.index) == list(range(10))
r = out.set_index('order_id')
assert np.isnan(r.loc[1, 'prev_amount']) and r.loc[3, 'prev_amount'] == 120 and r.loc[9, 'prev_amount'] == 90
assert np.isnan(r.loc[7, 'prev_amount']) and r.loc[10, 'prev_amount'] == 80
assert list(out['running_total']) == [120, 180, 270, 420, 80, 160, 190, 200, 240, 50]
assert list(out['rolling_3']) == [120, 180, 270, 300, 80, 160, 190, 200, 240, 50]
assert list(out['amount_rank']) == [2, 4, 3, 1, 1, 1, 2, 1, 2, 1]
assert out['amount_rank'].dtype.kind == 'i'
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Spark: The Definitive Guide', by: 'Bill Chambers and Matei Zaharia (O\'Reilly, 2018)', note: 'Chapters on aggregations and joins cover grouping sets, window functions and how Spark performs joins.' },
      { title: 'Spark SQL: Relational Data Processing in Spark', by: 'Michael Armbrust et al., SIGMOD 2015', note: 'The paper behind DataFrames and Catalyst; explains how logical plans become physical join and aggregation operators.' },
      { title: 'Spark SQL Performance Tuning guide', by: 'Apache Spark documentation', note: 'Documents join strategy hints, autoBroadcastJoinThreshold and Adaptive Query Execution settings.' },
    ],
  },
  'sp-2-2': {
    minutes: 50,
    objectives: [
      'Profile a large table in one pass and write down the data contract it should satisfy',
      'Predict how nulls behave in comparisons, aggregates and joins, and choose between dropping, filling and flagging them',
      'Parse types and dates safely, including what Spark does with strings that do not parse',
      'Deduplicate exactly, by key, and by "latest version wins" with a deterministic window',
      'Keep cleaning logic in built-in functions, and know when a pandas UDF is justified',
    ],
    prerequisites: ['sp-1-3', 'sp-2-1'],
    sections: [
      { h: 'What dirty data looks like at scale', md: `On a laptop you clean data by looking at it. You print the first rows, spot the odd value, fix it, and move on. At a billion rows that stops working: the problem rows are a fraction of a percent, they are never in the first twenty, and fixing them one at a time is impossible. Cleaning at scale is a different discipline. You describe what valid data looks like, measure how far the data is from that description, and apply rules that run over every row.

Almost every defect falls into one of six kinds:

- **Missing values**: nulls, empty strings, and sentinels such as "n/a", "unknown", 0 or 1900-01-01 that mean "missing" without being null.
- **Wrong types**: numbers and dates stored as strings, which is the default when CSV is read without a schema.
- **Inconsistent formats**: " icu", "ICU", "Icu"; dates as 2024-03-06 and 03/06/2024 in the same column.
- **Invalid values**: a length of stay of -2 days, a birth date after the admission, a dosage ten times the maximum.
- **Duplicates**: the same record loaded twice, or several versions of one record where only the latest is true.
- **Referential gaps**: claims pointing to providers that are not in the provider master (the left_anti join from the previous lesson finds them).

The first step is always to **profile**: count nulls, distinct values and ranges for every column in one pass. With DataFrames this is a single aggregation, so it costs one scan however many columns you have:

~~~python
from pyspark.sql import functions as F

profile = df.select(
    [F.count(F.when(F.col(c).isNull(), 1)).alias(c + "_nulls") for c in df.columns]
    + [F.countDistinct("ward").alias("ward_distinct"),
       F.min("visit_date").alias("min_date"), F.max("visit_date").alias("max_date")])
~~~

Write the result down as a **data contract**: visit_id is unique, patient_id is never null, ward is one of four values, visit_date lies between the hospital's opening and today. Every rule below enforces part of that contract.` },

      { h: 'Null semantics you have to get right', md: `Level 1 introduced three-valued logic. Cleaning code depends on its details, so here they are with numbers.

Take a column x with values 10, null, 20, null, 30.

- count("*") = 5 rows. count("x") = 3 non-null values.
- sum("x") = 60. Nulls are skipped, not treated as zero.
- avg("x") = 60 / 3 = 20. If you first fill nulls with 0, the average becomes 60 / 5 = 12. Which one is right depends on what null means. For a lab value that was never measured, 20 describes the patients who had the test; 12 describes nothing real.
- x > 15 is true for 20 and 30, false for 10, and **null** for the two nulls. filter keeps only rows where the condition is true, so it keeps 2 rows; filter(~(x > 15)) keeps only the 10, not the nulls. Rows with nulls fall out of both a filter and its negation, which is how row counts quietly fail to add up.
- countDistinct ignores nulls; groupBy puts all nulls in a single group.
- In joins, a null key matches nothing, as you saw last lesson. When two nulls should match, use the null-safe equality eqNullSafe (the SQL operator is <=>).

Spark gives you a small set of tools for nulls:

~~~python
df.na.drop(subset=["patient_id"])                 # drop rows where patient_id is null
df.na.drop(how="all")                              # drop rows where every column is null
df.na.drop(thresh=3)                               # keep rows with at least 3 non-null values
df.na.fill({"ward": "UNKNOWN", "n_visits": 0})     # per-column constants
df.withColumn("phone", F.coalesce("mobile", "home_phone"))   # first non-null
df.na.replace(["n/a", "unknown", ""], None, subset=["los_days"])  # sentinels to real nulls
~~~

The decision is not technical, it is about meaning. **Drop** a row when it cannot be used at all, such as a claim with no claim id. **Fill** with a constant when null has a known meaning, such as "no visits" being 0. **Impute** (with a median, usually per group) when a value exists but was not recorded, and always add an indicator column such as los_missing = 1. In medicine, whether a test was ordered is often predictive in its own right, and an indicator keeps that signal after imputation.`,
        check: { q: 'A column has values 4, null, 8, null. What do F.count("x") and F.avg("x") return?',
          options: ['2 and 6', '4 and 3', '4 and 6', '2 and 3'],
          answer: 0, why: 'count of a column counts non-null values (2). avg skips nulls: (4 + 8) / 2 = 6. Filling nulls with 0 first would give 12 / 4 = 3.' } },

      { h: 'Types and dates', md: `If a CSV is read without a schema, every column is a string. The fix in production is to declare the schema at read time (level 1, lesson 4). Even with a schema, raw feeds often carry columns that must stay strings at ingestion because they contain mixed content, and you convert them in the cleaning step.

~~~python
clean = (raw
    .withColumn("los_days", F.col("los_days").cast("double"))
    .withColumn("visit_date", F.to_date("visit_date", "yyyy-MM-dd"))
    .withColumn("updated_at", F.to_timestamp("updated_at", "yyyy-MM-dd HH:mm")))
~~~

What happens to a value that does not convert depends on **ANSI mode**, controlled by spark.sql.ansi.enabled. With ANSI mode off, which was the default through Spark 3.5, a failed cast or a date string that does not match the pattern becomes null: "n/a" cast to double is null, and "03/06/2024" parsed with yyyy-MM-dd is null. With ANSI mode on, which Spark 4.0 makes the default, the same operations raise an error and the job stops. Both behaviours are reasonable; what is not reasonable is not knowing which one your cluster uses.

When you want nulls on bad input regardless of mode, use the try_ functions, such as try_cast in SQL and F.try_to_timestamp in PySpark 3.5 and later. Then **count what failed**, because a conversion that silently nulls 30 percent of a column is a bug upstream, not a cleaning step:

~~~python
parsed = raw.withColumn("visit_ts", F.try_to_timestamp("visit_date", F.lit("yyyy-MM-dd")))
bad_dates = parsed.filter(F.col("visit_date").isNotNull() & F.col("visit_ts").isNull()).count()
~~~

The filter compares the raw and parsed columns. A null that was already null is missing data; a non-null string that became null is a parse failure, and the two deserve different reports.

When a column holds two known formats, parse each and take the first that works: F.coalesce(F.to_date(c, "yyyy-MM-dd"), F.to_date(c, "dd/MM/yyyy")) with ANSI mode off, or the try_ equivalents with it on. Be careful with ambiguous formats. "03/06/2024" is 3 June in Europe and 6 March in the United States, and no parser can tell which one a source meant. Ask the data owner rather than guessing; mixing the two produces dates that look valid and are wrong.

Also note that Spark 3 changed its date parser. A string that the old parser accepted and the new one rejects can raise a SparkUpgradeException, controlled by spark.sql.legacy.timeParserPolicy. If you see it, fix the pattern rather than switching to the legacy parser.

In pandas, the equivalent of a try_ parse is errors="coerce": pd.to_datetime(s, format="%Y-%m-%d", errors="coerce") turns "2024-02-30" (a date that does not exist) and "03/06/2024" (wrong format) into NaT, and pd.to_numeric(s, errors="coerce") turns "n/a" into NaN.`,
        check: { q: 'On a cluster with ANSI mode on, F.col("los_days").cast("double") meets the string "n/a". What happens?',
          options: ['The query fails with a cast error', 'The value silently turns into null', 'The value silently turns into 0.0', 'The whole row is dropped quietly'],
          answer: 0, why: 'With ANSI mode on, an invalid cast raises an error. With it off, the value becomes null. try_cast returns null in both modes.' } },

      { h: 'Deduplication: exact, by key, and latest wins', md: `"Remove duplicates" means three different operations, and choosing the wrong one is a common source of wrong numbers.

**Exact duplicates**, where every column is identical, come from loading the same file twice. df.dropDuplicates() (or distinct()) removes them. It needs a shuffle on all columns, so it costs about as much as a groupBy on the whole row.

**Duplicates by key**, where the same id appears with different values in other columns. df.dropDuplicates(["visit_id"]) keeps one row per visit_id, but **which row it keeps is not specified**. It depends on partitioning and task order, and can change between runs. That is acceptable only when the other columns are known to be identical.

**Latest version wins**, the usual case for records that are updated over time: a claim is resubmitted with a corrected amount, a patient record gets a new address. Here you rank the versions of each key with a window and keep rank 1:

~~~python
from pyspark.sql import Window

w = (Window.partitionBy("visit_id")
           .orderBy(F.col("updated_at").desc(), F.col("source_file").desc()))
latest = (clean
    .withColumn("rn", F.row_number().over(w))
    .filter(F.col("rn") == 1)
    .drop("rn"))
~~~

The second orderBy column is a **tiebreak**. If two versions share an updated_at, row_number would otherwise pick one arbitrarily, and reruns could disagree. Pick a tiebreak that is meaningful (a later file, a higher sequence number), not merely deterministic.

A worked example. Visit V1 arrives twice: at 2024-03-05 10:00 with los_days 4, and at 2024-03-06 08:00 with los_days 5. Ordered by updated_at descending, the 03-06 version gets rn 1 and is kept, so V1 has los 5. Visit V2 arrives at 17:00 with ward "er" and at 18:00 with ward "ER". After normalising ward to upper case, the versions are identical apart from updated_at, and the 18:00 one is kept.

Order of operations matters. **Normalise first, then deduplicate**: " icu" and "ICU" are the same ward only after trimming and upper-casing. And decide whether validation comes before or after deduplication. If the latest version of a claim is invalid, dropping invalid rows first would resurrect an older, superseded version; deduplicating first and then rejecting the invalid latest version is usually the correct business rule.

A grouped alternative is F.max_by("los_days", "updated_at") (Spark 3.3 and later) inside groupBy("visit_id").agg(...), which returns the value associated with the latest timestamp. It is concise for a few columns; the window version keeps whole rows.`,
        figure: { caption: 'Latest-version deduplication. Rows are grouped by key, ordered by updated_at descending inside each group, numbered with row_number, and only rn = 1 survives.',
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="ad" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><text x="130" y="22" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">raw versions</text><text x="410" y="22" text-anchor="middle" fill="currentColor" stroke="none" font-weight="bold">partitionBy(visit_id), orderBy(updated_at desc)</text><rect x="20" y="40" width="220" height="200" fill="var(--fig-soft)"/><text x="30" y="62" fill="currentColor" stroke="none">V2  ER  18:00 03-02</text><text x="30" y="90" fill="currentColor" stroke="none">V1  los 4  10:00 03-05</text><text x="30" y="118" fill="currentColor" stroke="none">V3  los n/a  09:00 03-03</text><text x="30" y="146" fill="currentColor" stroke="none">V1  los 5  08:00 03-06</text><text x="30" y="174" fill="currentColor" stroke="none">V2  er  17:00 03-02</text><line x1="245" y1="140" x2="300" y2="140" marker-end="url(#ad)"/><text x="272" y="130" text-anchor="middle" fill="currentColor" stroke="none">shuffle</text><rect x="305" y="40" width="210" height="60" fill="var(--fig-soft)"/><rect x="305" y="40" width="210" height="30" fill="var(--fig-accent)" fill-opacity="0.4"/><text x="315" y="60" fill="currentColor" stroke="none">V1  los 5  03-06 08:00  rn 1</text><text x="315" y="90" fill="currentColor" stroke="none">V1  los 4  03-05 10:00  rn 2</text><rect x="305" y="112" width="210" height="60" fill="var(--fig-soft)"/><rect x="305" y="112" width="210" height="30" fill="var(--fig-accent)" fill-opacity="0.4"/><text x="315" y="132" fill="currentColor" stroke="none">V2  ER  03-02 18:00  rn 1</text><text x="315" y="162" fill="currentColor" stroke="none">V2  ER  03-02 17:00  rn 2</text><rect x="305" y="184" width="210" height="30" fill="var(--fig-accent)" fill-opacity="0.4"/><text x="315" y="204" fill="currentColor" stroke="none">V3  los n/a  03-03 09:00  rn 1</text><line x1="520" y1="140" x2="560" y2="140" marker-end="url(#ad)"/><text x="600" y="120" text-anchor="middle" fill="currentColor" stroke="none">keep</text><text x="600" y="140" text-anchor="middle" fill="currentColor" stroke="none">rn = 1</text><text x="600" y="160" text-anchor="middle" fill="currentColor" stroke="none">3 rows</text><text x="320" y="270" text-anchor="middle" fill="currentColor" stroke="none">ward is normalised to upper case before ranking, so the two V2 versions compare equal</text></svg>` },
        check: { q: 'A claim has versions at 09:00 (valid) and 11:00 (amount negative, invalid). The rule is "latest version wins, invalid records are rejected". Which order of steps gives the right result?',
          options: ['Deduplicate first, then reject invalid rows: the claim is rejected', 'Reject invalid rows first, then deduplicate: 09:00 is kept', 'Either order gives the same result, because both rules still apply', 'Use dropDuplicates(["claim_id"]) alone and skip the validation step'],
          answer: 0, why: 'The 11:00 version supersedes the 09:00 one. Filtering first would bring back a version the source system has replaced, so deduplicate first and then reject the invalid latest version.' } },

      { h: 'Normalising strings and categories', md: `Text columns need a canonical form before you group, join or deduplicate on them. The built-in functions cover nearly every case and run inside the JVM:

~~~python
clean = (clean
    .withColumn("ward", F.upper(F.trim("ward")))
    .withColumn("postcode", F.regexp_replace(F.upper("postcode"), " ", ""))
    .withColumn("ward", F.when(F.col("ward").isin("A&E", "EMERGENCY"), "ER")
                         .otherwise(F.col("ward"))))
~~~

For a mapping with many entries, a small mapping table joined with a broadcast is easier to maintain than a long chain of when clauses, and analysts can update it without changing code:

~~~python
ward_map = spark.createDataFrame([("A&E", "ER"), ("EMERGENCY", "ER"), ("ICU", "ICU")], ["raw", "ward"])
clean = clean.join(F.broadcast(ward_map), clean.ward_raw == ward_map.raw, "left")
~~~

After the mapping, check the contract: the distinct values of ward should be exactly the expected set. A left join to the mapping table followed by a filter on the null side lists every raw value nobody has mapped yet, which is how you notice that a new source started sending "Emergency Dept".

Watch for values that look different only because of invisible characters: a non-breaking space, a trailing tab, or a zero-width character copied from a spreadsheet. trim removes ordinary spaces only. If two values print identically and do not compare equal, look at their lengths with F.length.`,
        check: { q: 'You group by ward and get both "ICU" and "ICU " (with a trailing space) as separate groups. What is the right fix?',
          options: ['Group on F.upper(F.trim("ward")), then check the distinct values', 'Use countDistinct on ward instead of a groupBy, which ignores spaces', 'Drop the smaller of the two groups, since it is probably bad data', 'Cast ward to a numeric code first, which removes the extra spaces'],
          answer: 0, why: 'Grouping compares exact strings. Normalising to a canonical form before any group, join or deduplication merges the variants, and checking distinct values afterwards confirms the contract.' } },

      { h: 'UDFs in cleaning code', md: `Lesson sp-1-3 showed why a row-at-a-time Python UDF is slow: every row is serialised from the JVM to a Python worker and back, and Catalyst cannot see inside it. Cleaning code is where people are most tempted to write one, because rules such as "strip, upper-case, map synonyms, default to UNKNOWN" read naturally as a small Python function. Almost all such rules are expressible with trim, upper, regexp_replace, when, coalesce and a broadcast mapping table, and those versions are both faster and visible to the optimiser.

There are real cases for Python: validating identifiers with a library, parsing a free-text field with a specialised parser, or applying a check-digit algorithm that would be unreadable in SQL expressions. For those, use a **pandas UDF**, which receives whole columns as pandas Series in batches transferred with Apache Arrow:

~~~python
import pandas as pd
from pyspark.sql.functions import pandas_udf

@pandas_udf("boolean")
def valid_code(codes: pd.Series) -> pd.Series:
    return codes.str.fullmatch("[A-Z][0-9]{2}([.][0-9]{1,4})?").fillna(False)

claims = claims.withColumn("dx_valid", valid_code("diagnosis_code"))
~~~

(This particular rule could also be written with F.regexp_like or rlike; the example shows the shape of a pandas UDF, not a case that requires one.)

Two habits make UDFs safe in cleaning jobs. Handle nulls inside the function, because a pandas UDF receives them as None or NaN, and a function that assumes strings will fail on the first null in a billion rows. And keep the UDF narrow: compute one flag or one value, then do the filtering and routing with built-ins, so the optimiser still sees most of the plan.`,
      },

      { h: 'Quarantine, reconciliation and where this is used', md: `A production cleaning job does not just drop bad rows. It **routes** them. Each rejected row goes to a quarantine table with a reason code, and the job reports how many rows went where:

~~~python
checked = latest.withColumn("reject_reason",
    F.when(F.col("patient_id").isNull(), "missing_patient")
     .when(F.col("visit_date").isNull(), "bad_date")
     .when(F.col("los_days") < 0, "negative_los"))

good = checked.filter(F.col("reject_reason").isNull()).drop("reject_reason")
quarantine = checked.filter(F.col("reject_reason").isNotNull())
~~~

Then **reconcile**: raw rows = duplicates removed + quarantined + good rows. If that equation fails, a rule is losing rows silently, usually through a null in a condition (remember that a null condition is neither true nor false for filter). The reason counts are also your monitoring signal. Bad dates jumping from 0.1 percent to 8 percent overnight means a source changed its format; that is something to alert on, not to clean away.

Cache checked before the two filters (checked.cache()) if you write both outputs, otherwise Spark recomputes the whole cleaning plan twice.

In **healthcare**, these steps sit at the front of every claims and EHR pipeline: deduplicating resubmitted claims, normalising provider identifiers, rejecting impossible dates, and flagging missing lab values without discarding the patient. In **business**, they prepare transaction, customer and event data, where duplicate events from retrying clients and inconsistent country or product codes are the usual problems. In both, the quarantine table and the reconciliation numbers are what let you defend a figure when someone asks why the total changed.`,
        figure: { caption: 'A cleaning job as routing: every raw row ends in exactly one place, so raw = duplicates + quarantined + clean can be checked after every run.',
          svg: `<svg viewBox="0 0 640 220" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="aq" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><rect x="10" y="80" width="90" height="44" rx="4" fill="var(--fig-soft)"/><text x="55" y="107" text-anchor="middle" fill="currentColor" stroke="none">raw rows</text><line x1="100" y1="102" x2="135" y2="102" marker-end="url(#aq)"/><rect x="138" y="80" width="110" height="44" rx="4" fill="var(--fig-soft)"/><text x="193" y="100" text-anchor="middle" fill="currentColor" stroke="none">normalise</text><text x="193" y="116" text-anchor="middle" fill="currentColor" stroke="none">and parse</text><line x1="248" y1="102" x2="283" y2="102" marker-end="url(#aq)"/><rect x="286" y="80" width="110" height="44" rx="4" fill="var(--fig-soft)"/><text x="341" y="100" text-anchor="middle" fill="currentColor" stroke="none">deduplicate</text><text x="341" y="116" text-anchor="middle" fill="currentColor" stroke="none">latest wins</text><line x1="341" y1="80" x2="341" y2="40" marker-end="url(#aq)"/><rect x="286" y="10" width="110" height="28" rx="4" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="341" y="29" text-anchor="middle" fill="currentColor" stroke="none">duplicates</text><line x1="396" y1="102" x2="431" y2="102" marker-end="url(#aq)"/><rect x="434" y="80" width="90" height="44" rx="4" fill="var(--fig-soft)"/><text x="479" y="100" text-anchor="middle" fill="currentColor" stroke="none">validate</text><text x="479" y="116" text-anchor="middle" fill="currentColor" stroke="none">rules</text><line x1="524" y1="92" x2="560" y2="62" marker-end="url(#aq)"/><rect x="545" y="30" width="90" height="30" rx="4" fill="var(--fig-accent)" fill-opacity="0.4"/><text x="590" y="50" text-anchor="middle" fill="currentColor" stroke="none">clean</text><line x1="524" y1="112" x2="560" y2="142" marker-end="url(#aq)"/><rect x="545" y="144" width="90" height="30" rx="4" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="590" y="164" text-anchor="middle" fill="currentColor" stroke="none">quarantine</text><text x="320" y="205" text-anchor="middle" fill="currentColor" stroke="none">check: raw = duplicates + quarantine + clean</text></svg>` },
      },
    ],
    caseStudy: { title: 'Resubmitted claims and a 6 percent overstatement', domain: 'medicine', md: `A hospital group's finance team noticed that the analytics platform reported 6.1 percent more outpatient revenue for the quarter than the billing system. The platform ingested 48 million claim records per quarter from a clearing house, which resends a claim in full whenever it is corrected, for example after a coding change or a partial denial.

The ingestion job deduplicated with dropDuplicates() on all columns. That removed the clearing house's occasional double deliveries of identical files, about 0.4 percent of records, but kept every corrected version of a claim, because the versions differ in amount and status. About 2.9 million records were superseded versions, and their amounts were summed alongside the corrections.

The team rewrote the step as latest-version-wins: a row_number window partitioned by claim_id, ordered by the clearing house's submission timestamp descending, with the file sequence number as a tiebreak, because 11,000 claims had two versions with identical timestamps. Because claim_id was formatted inconsistently across two source systems (with and without a leading facility prefix), the ids were normalised before ranking; without that step, 300,000 corrections would not have matched their originals.

They also changed the order of validation. The old job dropped records with invalid service dates before deduplicating. For claims whose latest version had a bad date, that brought back the previous version, which the clearing house had replaced. The new job deduplicates first and sends invalid latest versions to a quarantine table with a reason code, where billing staff review them weekly.

After the change, the platform's quarterly revenue matched billing within 0.2 percent, and the remaining gap was traced to claims still in quarantine. The job now prints a reconciliation line every run: raw records, exact duplicates, superseded versions, quarantined by reason, and clean records, and the run fails if they do not add up. The quarantine rate became a monitored metric; a jump from 0.3 to 4 percent one month revealed that a source had switched its date format, and it was caught before any report went out.` },
    mistakes: [
      'Using dropDuplicates(["id"]) when versions differ. It keeps an unspecified row; use a row_number window ordered by an update timestamp with a meaningful tiebreak.',
      'Deduplicating before normalising. " icu" and "ICU" or two formats of the same id only match after trimming, case-folding and reformatting.',
      'Filling nulls with 0 without thinking about meaning. It changes averages and erases the signal that a value was missing; impute with a group median and add an indicator column.',
      'Not knowing whether the cluster runs with ANSI mode. The same cast either returns null or fails the job; use try_ functions when you want nulls and count the failures.',
      'Dropping bad rows instead of quarantining them with a reason, which makes it impossible to reconcile totals or notice that a source changed.',
      'Writing a Python UDF for logic that trim, upper, regexp_replace, when and a broadcast mapping table can express.',
    ],
    interview: [
      { q: 'How do you keep only the latest version of each record in Spark, and why not dropDuplicates?', a: 'Use a window partitioned by the business key and ordered by the version timestamp descending, plus a tiebreak such as a file sequence number, assign row_number, and keep rn = 1. dropDuplicates on the key keeps an arbitrary row, which depends on partitioning and can differ between runs. On all columns it only removes exact copies, not versions.' },
      { q: 'What is the difference between count("*") and count("col"), and why does it matter for data quality checks?', a: 'count("*") counts rows; count("col") counts non-null values in that column. Their difference is the null count, so selecting both for every column in one aggregation gives a cheap completeness profile. Confusing them leads to wrong denominators, for example a percentage computed over non-null rows when it should be over all rows.' },
      { q: 'A filter x > 10 keeps 700 rows and filter NOT (x > 10) keeps 250, but the table has 1,000 rows. What happened?', a: 'Fifty rows have a null x. The comparison returns null for them, and filter keeps only rows where the condition is true, so they appear in neither result. Handle them explicitly with isNull, coalesce, or a null-safe comparison.' },
      { q: 'How would you handle a date column that contains two formats?', a: 'Parse with each known pattern and take the first non-null result with coalesce, using try_to_timestamp or ANSI mode off so failures become nulls. Then count values that were non-null as strings but null after parsing, and quarantine them. If the formats are ambiguous, like dd/MM versus MM/dd, confirm the source convention with the owner rather than guessing.' },
      { q: 'When would you use a pandas UDF in a cleaning job?', a: 'Only when the logic cannot reasonably be expressed with built-in functions, such as calling a validation library or a specialised parser. A pandas UDF processes Arrow batches as pandas Series, which avoids most of the per-row overhead of a plain Python UDF, but it is still opaque to Catalyst, so I keep it narrow, handle nulls inside it, and do filtering with built-ins.' },
    ],
    keyPoints: [
      'Profile every column in one aggregation and write the result down as a data contract before writing cleaning rules.',
      'Nulls are skipped by aggregates, never match in joins, and fall out of both a filter and its negation.',
      'Drop unusable rows, fill nulls with known meaning, impute with an indicator column when a value exists but was not recorded.',
      'Failed casts and date parses become null with ANSI mode off and raise errors with it on (the Spark 4.0 default); try_ functions return null either way.',
      'Latest-version deduplication uses row_number over a window with a deterministic, meaningful tiebreak; dropDuplicates on a key keeps an arbitrary row.',
      'Normalise before deduplicating, and deduplicate before validating when the latest version is the truth.',
      'Route rejected rows to a quarantine table with reasons and reconcile raw = duplicates + quarantined + clean on every run.',
    ],
    quiz: [
      { q: 'A column has 1,000 rows of which 200 are null. The non-null values average 50. You fill nulls with 0. What is the new average?',
        options: ['40', '50', '62.5', '0'],
        answer: 0, why: 'The sum of non-null values is 800 x 50 = 40,000. After filling, it is divided by 1,000 rows: 40.' },
      { q: 'Why does a row_number deduplication need a tiebreak column?',
        options: ['Equal order values let row_number pick either row; reruns can differ', 'row_number raises an error whenever two rows share the same order value', 'Without a tiebreak, Spark keeps both rows and numbers each of them as 1', 'The tiebreak column makes the shuffle smaller, so the job runs faster'],
        answer: 0, why: 'row_number always produces 1, 2, ... but the order among ties is not defined. A meaningful tiebreak such as a file sequence number makes the result deterministic and correct.' },
      { q: 'Which statement about df.dropDuplicates(["patient_id"]) is true?',
        options: ['One row per patient_id is kept, but which one is not guaranteed', 'It always keeps the first row for each patient_id in file order', 'It keeps the most recent row for each patient_id, by timestamp', 'It removes every patient_id that appears more than once at all'],
        answer: 0, why: 'Spark makes no guarantee about which of the duplicate rows survives; it depends on partitioning and execution order.' },
      { q: 'You join visits to patients on patient_id, and 3 percent of visits have a null patient_id. In an inner join these visits are:',
        options: ['Dropped, because a null key never matches', 'Matched to every patient whose id is null', 'Kept, with null values in patient columns', 'Matched to the first patient in the table'],
        answer: 0, why: 'NULL = NULL is not true, so null keys never match in an equi-join. In a left join they would be kept with null patient columns.' },
      { q: 'A cleaning job reports raw 10,000,000 = duplicates 300,000 + quarantine 50,000 + clean 9,600,000. What does this tell you?',
        options: ['50,000 rows are missing, probably lost to a condition that was null', 'The job is correct, because the three parts add up to the raw count', 'There are more duplicates than reported, about 50,000 more of them', 'The quarantine table counts some rows twice, about 50,000 of them'],
        answer: 0, why: '300,000 + 50,000 + 9,600,000 = 9,950,000. The missing 50,000 rows usually fell out of a filter where a null made the condition neither true nor false.' },
      { q: 'Which is the best way to normalise twenty synonyms of ward names into four canonical wards?',
        options: ['A broadcast-joined mapping table, then a check for unmapped', 'A Python UDF holding a dictionary from each synonym to its ward', 'Twenty separate filter and union calls, one for each synonym', 'Leave them as they are and merge the groups later on in a report'],
        answer: 0, why: 'A broadcast mapping table keeps the logic in the JVM, is easy to maintain, and a left join exposes unmapped raw values for monitoring.' },
      { q: 'With ANSI mode off, F.to_date(F.col("d"), "yyyy-MM-dd") is applied to "06/03/2024". What is the result?',
        options: ['null', 'An error', '2024-06-03', '2024-03-06'],
        answer: 0, why: 'The string does not match the pattern, and with ANSI mode off a failed parse returns null. With ANSI on it would raise an error.' },
    ],
    practice: {
      type: 'code',
      prompt: `PySpark does not run in the browser, so you will implement a Spark cleaning job in pandas. **raw** is a DataFrame of hospital visits read with every column as a string (as a CSV read without a schema would be). It has messy ward names, two date formats, the sentinel "n/a", missing values and resubmitted versions of the same visit.

Write **clean_visits(df)** that returns a new DataFrame, sorted by visit_id with the index reset, and does not modify its input:

1. **ward**: strip spaces and upper-case. Mirrors F.upper(F.trim("ward")).
2. **visit_date**: parse with format "%Y-%m-%d"; anything else becomes NaT. Mirrors F.try_to_timestamp with pattern yyyy-MM-dd.
3. **los_days**: convert to a number; "n/a" and blanks become NaN. Mirrors try_cast("double").
4. **updated_at**: parse to datetime.
5. Drop rows whose **patient_id** is missing. Mirrors df.na.drop(subset=["patient_id"]).
6. Keep only the **latest version** of each visit_id by updated_at. Mirrors row_number over Window.partitionBy("visit_id").orderBy(F.desc("updated_at")), keep rn = 1.
7. Add **los_missing** (int, 1 if los_days is NaN after step 6), then fill missing los_days with the **median los_days of the same ward**, computed on the deduplicated rows. Mirrors Imputer-style median imputation per group.

Keep the rows with an unparseable visit_date: they are valid visits whose date needs review, and the tests check that they are still there.`,
      setup: `import io
import numpy as np
import pandas as pd
CSV = '''visit_id,patient_id,ward,visit_date,los_days,updated_at
V1,P1, icu,2024-03-01,4,2024-03-05 10:00
V2,P2,ER,2024-03-02,1,2024-03-02 18:00
V3,P3,Ward ,2024-03-02,n/a,2024-03-03 09:00
V1,P1,ICU,2024-03-01,5,2024-03-06 08:00
V4,,er,2024-03-04,2,2024-03-04 12:00
V5,P4,icu,2024-02-30,6,2024-03-07 11:00
V6,P5,WARD,2024-03-05,,2024-03-05 20:00
V2,P2,er,2024-03-02,1,2024-03-02 17:00
V7,P6,Er,03/06/2024,2,2024-03-06 15:00
V8,P7,ward,2024-03-07,3,2024-03-08 07:00
'''
raw = pd.read_csv(io.StringIO(CSV), dtype=str, keep_default_na=False, na_values=[''])
`,
      starter: `def clean_visits(df):
    d = df.copy()
    # 1-4: normalise ward, parse visit_date / los_days / updated_at
    # 5: drop missing patient_id
    # 6: keep the latest version per visit_id
    # 7: los_missing indicator, then per-ward median imputation
    return d
`,
      tests: `before = raw.copy()
out = clean_visits(raw)
assert raw.equals(before), 'do not modify the input'
assert list(out['visit_id']) == ['V1', 'V2', 'V3', 'V5', 'V6', 'V7', 'V8'], list(out['visit_id'])
assert list(out.index) == list(range(7))
assert list(out['ward']) == ['ICU', 'ER', 'WARD', 'ICU', 'WARD', 'ER', 'WARD']
assert pd.api.types.is_datetime64_any_dtype(out['visit_date'])
assert out['visit_date'].isna().tolist() == [False, False, False, True, False, True, False], 'bad dates become NaT, rows are kept'
r = out.set_index('visit_id')
assert r.loc['V1', 'los_days'] == 5, 'V1 must keep the 03-06 version (los 5)'
assert r.loc['V2', 'updated_at'] == pd.Timestamp('2024-03-02 18:00')
assert list(out['los_missing']) == [0, 0, 1, 0, 1, 0, 0]
assert out['los_missing'].dtype.kind == 'i'
assert list(out['los_days']) == [5.0, 1.0, 3.0, 6.0, 3.0, 2.0, 3.0], list(out['los_days'])
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Tidy Data', by: 'Hadley Wickham, Journal of Statistical Software, 2014', note: 'A precise vocabulary for what a clean table is; the grain arguments in this lesson follow from it.' },
      { title: 'Learning Spark, 2nd edition', by: 'Jules S. Damji, Brooke Wenig, Tathagata Das and Denny Lee (O\'Reilly, 2020)', note: 'Covers DataFrame operations, built-in functions, UDFs and pandas UDFs with PySpark examples.' },
      { title: 'Spark SQL Guide: ANSI Compliance', by: 'Apache Spark documentation', note: 'The definitive description of how casts and parsing behave with spark.sql.ansi.enabled on and off.' },
    ],
  },
  'sp-2-3': {
    minutes: 50,
    objectives: [
      'Distinguish Transformers, Estimators and Models, and say what fit and transform do for each',
      'Build an MLlib Pipeline whose preprocessing is fitted on training data only, and save it as one PipelineModel',
      'Tune a pipeline with ParamGridBuilder and CrossValidator, and count exactly how many models it trains',
      'Map every MLlib construct to its scikit-learn counterpart and know where their defaults differ',
    ],
    prerequisites: ['sp-1-3', 'sp-2-2'],
    sections: [
      { h: 'Why a model is more than a model', md: `When you say "the readmission model", you usually mean a logistic regression. What runs in production is longer: map ward names to numbers, encode them, assemble the numeric columns, scale them with means and standard deviations learned from the training data, and only then apply the coefficients. Every one of those steps has learned state, and every one must be applied identically at training time and at scoring time.

Two failures follow when the steps live in separate pieces of code. **Train/serve skew**: the scoring job recomputes a mean from today's batch instead of using the training mean, so the same patient gets a different score depending on who else was discharged that day. **Leakage**: a scaler or imputer is fitted on the full dataset before the train/test split, so test-set information shapes the training features and your evaluation is optimistic.

MLlib's answer, borrowed from scikit-learn, is the **Pipeline**: one object that holds every step in order, is fitted once on training data, and produces one fitted object, the **PipelineModel**, that you save, version and load as a unit. The spark.ml package (DataFrame-based, the one you should use) is built around it; the older RDD-based spark.mllib package is in maintenance mode.` },

      { h: 'Transformers, Estimators and Models', md: `MLlib has two kinds of stage, and the distinction is the whole design.

A **Transformer** has a transform(df) method that takes a DataFrame and returns a new one with one or more columns added. It has no learned state. VectorAssembler, which concatenates columns into a vector, is a Transformer: given the same input it always produces the same output.

An **Estimator** has a fit(df) method that learns something from data and returns a **Model**. The Model is itself a Transformer. StandardScaler is an Estimator; StandardScaler.fit(train) returns a StandardScalerModel holding the mean and standard deviation, and that model's transform applies them. LogisticRegression is an Estimator; fitting it returns a LogisticRegressionModel whose transform adds rawPrediction, probability and prediction columns.

A worked example makes the learned state concrete. Training values of one feature: 2, 4, 6, 8.

- Mean: (2 + 4 + 6 + 8) / 4 = 5.
- Squared deviations: 9, 1, 1, 9, summing to 20.
- MLlib's StandardScaler uses the **corrected sample standard deviation**, dividing by n - 1: s = sqrt(20 / 3) = 2.582.

The scaled value is

z = (x - mean) / s

where x is the raw value, mean and s are learned on the training data and frozen in the model, and z is the output. A new test value x = 10 becomes (10 - 5) / 2.582 = 1.936.

If you had fitted the scaler on all five values (2, 4, 6, 8, 10), the mean would be 6, the squared deviations 16, 4, 0, 4, 16 summing to 40, s = sqrt(40 / 4) = 3.162, and x = 10 would become 1.265. Same value, different feature, purely because the test row was allowed to influence the statistics. That is leakage in its smallest form.

One default to remember: MLlib's StandardScaler has **withMean=False** and **withStd=True** by default. It divides by the standard deviation but does not subtract the mean, because subtracting the mean would turn a sparse vector dense. With the defaults, x = 10 would become 10 / 2.582 = 3.873. Set withMean=True for dense numeric features when you want true standardisation.

Every stage is configured through **Params**: named, documented parameters such as inputCol, outputCol, regParam. You can read them with explainParams(), and the tuning tools below work by overriding them.`,
        check: { q: 'A StandardScaler with withMean=True, withStd=True is fitted on training values 1, 3, 5. What does the fitted model output for x = 7?',
          options: ['2', '1.5', '3', '7'],
          answer: 0, why: 'Mean 3; squared deviations 4, 0, 4 sum to 8; corrected sample variance 8 / 2 = 4, so s = 2. z = (7 - 3) / 2 = 2.' } },

      { h: 'Pipelines and PipelineModels', md: `A Pipeline is an Estimator whose stages run in order. When you call pipeline.fit(train), Spark walks the stages: a Transformer is applied with transform; an Estimator is fitted on the current DataFrame, and the resulting Model transforms the DataFrame for the next stage. The output is a PipelineModel containing a Transformer for every stage, with all learned state frozen.

~~~python
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression

numeric = ["age", "n_prior_visits", "los_days", "weekend_discharge"]

indexer   = StringIndexer(inputCol="ward", outputCol="ward_idx", handleInvalid="keep")
encoder   = OneHotEncoder(inputCols=["ward_idx"], outputCols=["ward_vec"])
num_vec   = VectorAssembler(inputCols=numeric, outputCol="num_vec")
scaler    = StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True)
features  = VectorAssembler(inputCols=["num_scaled", "ward_vec"], outputCol="features")
lr        = LogisticRegression(featuresCol="features", labelCol="readmit_30d")

pipeline = Pipeline(stages=[indexer, encoder, num_vec, scaler, features, lr])

train, test = df.randomSplit([0.7, 0.3], seed=42)
model = pipeline.fit(train)              # PipelineModel
scored = model.transform(test)           # adds probability and prediction
model.write().overwrite().save("/models/readmit/v3")
same = PipelineModel.load("/models/readmit/v3")
~~~

Three Estimators in that list (StringIndexer, OneHotEncoder, StandardScaler) learn something from train: the ward vocabulary, the vector size, and the means and standard deviations. Because they sit inside the pipeline, test never influences them, and the saved PipelineModel carries them to the scoring job. The scoring job contains one line of model logic: PipelineModel.load(path).transform(new_data).

randomSplit with a seed is reproducible for a fixed input and partitioning, but if the input's partitioning or order changes, the split can change too. For a split you must reproduce exactly (an audit, a regulatory model file), derive it from a hash of a stable id instead, for example F.abs(F.hash("patient_id")) % 10 < 7, which also keeps all rows of a patient on the same side.`,
        figure: { caption: 'Pipeline.fit runs each stage in order on the training data; Estimators become fitted Models. The resulting PipelineModel applies the same frozen stages to any new DataFrame.',
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="ap" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><text x="20" y="24" fill="currentColor" stroke="none" font-weight="bold">pipeline.fit(train)</text><rect x="20" y="40" width="70" height="44" rx="4" fill="var(--fig-soft)"/><text x="55" y="66" text-anchor="middle" fill="currentColor" stroke="none">train</text><line x1="90" y1="62" x2="113" y2="62" marker-end="url(#ap)"/><rect x="116" y="40" width="100" height="44" rx="4" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="166" y="58" text-anchor="middle" fill="currentColor" stroke="none">StringIndexer</text><text x="166" y="75" text-anchor="middle" fill="currentColor" stroke="none">fit, transform</text><line x1="216" y1="62" x2="239" y2="62" marker-end="url(#ap)"/><rect x="242" y="40" width="110" height="44" rx="4" fill="var(--fig-soft)"/><text x="297" y="58" text-anchor="middle" fill="currentColor" stroke="none">VectorAssembler</text><text x="297" y="75" text-anchor="middle" fill="currentColor" stroke="none">transform</text><line x1="352" y1="62" x2="375" y2="62" marker-end="url(#ap)"/><rect x="378" y="40" width="110" height="44" rx="4" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="433" y="58" text-anchor="middle" fill="currentColor" stroke="none">StandardScaler</text><text x="433" y="75" text-anchor="middle" fill="currentColor" stroke="none">fit, transform</text><line x1="488" y1="62" x2="511" y2="62" marker-end="url(#ap)"/><rect x="514" y="40" width="110" height="44" rx="4" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="569" y="58" text-anchor="middle" fill="currentColor" stroke="none">LogisticRegr.</text><text x="569" y="75" text-anchor="middle" fill="currentColor" stroke="none">fit</text><line x1="166" y1="84" x2="166" y2="176" stroke-dasharray="4 3" marker-end="url(#ap)"/><line x1="433" y1="84" x2="433" y2="176" stroke-dasharray="4 3" marker-end="url(#ap)"/><line x1="569" y1="84" x2="569" y2="176" stroke-dasharray="4 3" marker-end="url(#ap)"/><text x="300" y="128" text-anchor="middle" fill="currentColor" stroke="none">Estimators return fitted Models (learned state frozen)</text><text x="20" y="168" fill="currentColor" stroke="none" font-weight="bold">model.transform(test)</text><rect x="20" y="180" width="70" height="44" rx="4" fill="var(--fig-soft)"/><text x="55" y="206" text-anchor="middle" fill="currentColor" stroke="none">test</text><line x1="90" y1="202" x2="113" y2="202" marker-end="url(#ap)"/><rect x="116" y="180" width="100" height="44" rx="4" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="166" y="198" text-anchor="middle" fill="currentColor" stroke="none">IndexerModel</text><text x="166" y="215" text-anchor="middle" fill="currentColor" stroke="none">transform</text><line x1="216" y1="202" x2="239" y2="202" marker-end="url(#ap)"/><rect x="242" y="180" width="110" height="44" rx="4" fill="var(--fig-soft)"/><text x="297" y="198" text-anchor="middle" fill="currentColor" stroke="none">VectorAssembler</text><text x="297" y="215" text-anchor="middle" fill="currentColor" stroke="none">transform</text><line x1="352" y1="202" x2="375" y2="202" marker-end="url(#ap)"/><rect x="378" y="180" width="110" height="44" rx="4" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="433" y="198" text-anchor="middle" fill="currentColor" stroke="none">ScalerModel</text><text x="433" y="215" text-anchor="middle" fill="currentColor" stroke="none">transform</text><line x1="488" y1="202" x2="511" y2="202" marker-end="url(#ap)"/><rect x="514" y="180" width="110" height="44" rx="4" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="569" y="198" text-anchor="middle" fill="currentColor" stroke="none">LR Model</text><text x="569" y="215" text-anchor="middle" fill="currentColor" stroke="none">transform</text><text x="320" y="262" text-anchor="middle" fill="currentColor" stroke="none">PipelineModel: saved and loaded as one unit, applied identically to train, test and production data</text></svg>` },
        check: { q: 'In pipeline.fit(train), what happens at a StandardScaler stage that is not the last stage?',
          options: ['It is fitted on the DataFrame produced by earlier stages, and its model transforms that DataFrame for the next stage', 'It is only transformed, with statistics computed later on test', 'It is skipped until model.transform is called', 'It is fitted on the raw input DataFrame, ignoring earlier stages'],
          answer: 0, why: 'Pipeline.fit fits each Estimator on the output of the previous stages and then uses the fitted Model to transform the data for the stages after it.' } },

      { h: 'Evaluators, grids and cross-validation', md: `To choose hyperparameters you need three things: a metric, a set of candidate settings, and a resampling scheme.

**Evaluators** compute a metric from a scored DataFrame. BinaryClassificationEvaluator defaults to areaUnderROC (areaUnderPR is the other option, and often the better one for rare outcomes). MulticlassClassificationEvaluator defaults to f1. RegressionEvaluator defaults to rmse. Each knows whether larger is better, so the tuner can maximise or minimise correctly.

**ParamGridBuilder** builds the Cartesian product of parameter values. **CrossValidator** splits the data into k folds (numFolds, default 3), and for every parameter combination trains on k - 1 folds and evaluates on the held-out fold. It averages the k metrics per combination, picks the best, and **refits the best combination on the full input**. That last model is cv_model.bestModel.

~~~python
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

grid = (ParamGridBuilder()
        .addGrid(lr.regParam, [0.0, 0.01, 0.1])
        .addGrid(lr.elasticNetParam, [0.0, 0.5])
        .build())                                   # 3 x 2 = 6 combinations

cv = CrossValidator(estimator=pipeline,
                    estimatorParamMaps=grid,
                    evaluator=BinaryClassificationEvaluator(labelCol="readmit_30d"),
                    numFolds=3, parallelism=4, seed=42)

cv_model = cv.fit(train)
best = cv_model.bestModel                           # a PipelineModel
print(cv_model.avgMetrics)                          # one mean AUC per combination
~~~

Count the work before you run it. Six combinations times three folds is **18 pipeline fits**, plus **one** final refit: 19. Each fit includes every Estimator in the pipeline, not just the classifier, because the estimator passed to CrossValidator is the whole pipeline. That is exactly what you want: the scaler is refitted inside every training fold, so no fold's validation data leaks into its own preprocessing. parallelism=4 lets Spark train up to four of those models at the same time.

**TrainValidationSplit** evaluates each combination once on a single split (trainRatio, default 0.75). It costs 6 + 1 = 7 fits instead of 19 and is the practical choice when data is large enough that one validation set is stable.

Keep the test set out of all of this. Tune on train with cross-validation, then evaluate bestModel once on test and report that number. If you look at test while tuning, it becomes part of the training process and stops estimating performance on new data.`,
        figure: { caption: 'CrossValidator with numFolds = 3: each parameter combination is trained three times, each time validated on a different fold, and its score is the mean. The best combination is then refitted on all of train.',
          svg: `<svg viewBox="0 0 640 260" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><text x="20" y="24" fill="currentColor" stroke="none" font-weight="bold">training data split into 3 folds (test set held out separately)</text><text x="20" y="66" fill="currentColor" stroke="none">round 1</text><rect x="100" y="48" width="140" height="28" fill="var(--fig-accent)" fill-opacity="0.45"/><text x="170" y="67" text-anchor="middle" fill="currentColor" stroke="none">validate</text><rect x="240" y="48" width="140" height="28" fill="var(--fig-soft)"/><text x="310" y="67" text-anchor="middle" fill="currentColor" stroke="none">fit</text><rect x="380" y="48" width="140" height="28" fill="var(--fig-soft)"/><text x="450" y="67" text-anchor="middle" fill="currentColor" stroke="none">fit</text><text x="560" y="67" fill="currentColor" stroke="none">AUC 1</text><text x="20" y="110" fill="currentColor" stroke="none">round 2</text><rect x="100" y="92" width="140" height="28" fill="var(--fig-soft)"/><text x="170" y="111" text-anchor="middle" fill="currentColor" stroke="none">fit</text><rect x="240" y="92" width="140" height="28" fill="var(--fig-accent)" fill-opacity="0.45"/><text x="310" y="111" text-anchor="middle" fill="currentColor" stroke="none">validate</text><rect x="380" y="92" width="140" height="28" fill="var(--fig-soft)"/><text x="450" y="111" text-anchor="middle" fill="currentColor" stroke="none">fit</text><text x="560" y="111" fill="currentColor" stroke="none">AUC 2</text><text x="20" y="154" fill="currentColor" stroke="none">round 3</text><rect x="100" y="136" width="140" height="28" fill="var(--fig-soft)"/><text x="170" y="155" text-anchor="middle" fill="currentColor" stroke="none">fit</text><rect x="240" y="136" width="140" height="28" fill="var(--fig-soft)"/><text x="310" y="155" text-anchor="middle" fill="currentColor" stroke="none">fit</text><rect x="380" y="136" width="140" height="28" fill="var(--fig-accent)" fill-opacity="0.45"/><text x="450" y="155" text-anchor="middle" fill="currentColor" stroke="none">validate</text><text x="560" y="155" fill="currentColor" stroke="none">AUC 3</text><path d="M548 52 H600 V160 H548" stroke-dasharray="3 3"/><text x="320" y="200" text-anchor="middle" fill="currentColor" stroke="none">score of one combination = mean(AUC 1, AUC 2, AUC 3); repeat for every combination in the grid</text><text x="320" y="232" text-anchor="middle" fill="currentColor" stroke="none">total fits = combinations x folds + 1 refit of the best on all training data</text></svg>` },
        check: { q: 'A grid has regParam in [0.0, 0.01, 0.1, 1.0] and maxIter in [50, 100]. CrossValidator uses numFolds=5. How many pipeline fits run in total?',
          options: ['41', '40', '8', '13'],
          answer: 0, why: '4 x 2 = 8 combinations, times 5 folds = 40 fits, plus 1 refit of the best combination on all the training data: 41.' } },

      { h: 'The scikit-learn mirror', md: `MLlib's pipeline API was modelled on scikit-learn, so the concepts map one to one. That is why this lesson's exercise can use scikit-learn in the browser and still practise the Spark design.

| MLlib | scikit-learn |
|---|---|
| Transformer.transform(df) | transformer.transform(X) |
| Estimator.fit(df) returns a Model | estimator.fit(X, y) returns the same object, now fitted |
| Pipeline(stages=[...]) | Pipeline([("name", step), ...]) |
| separate stages per column group, then VectorAssembler | ColumnTransformer([("num", ..., cols), ("cat", ..., cols)]) |
| StringIndexer + OneHotEncoder | OneHotEncoder(handle_unknown="ignore") directly on strings |
| ParamGridBuilder().addGrid(lr.regParam, [...]) | {"clf__C": [...]} |
| CrossValidator(numFolds=3, evaluator=BinaryClassificationEvaluator()) | GridSearchCV(pipe, grid, cv=3, scoring="roc_auc") |
| cv_model.bestModel | search.best_estimator_ (refit=True by default) |
| cv_model.avgMetrics | search.cv_results_["mean_test_score"] |

The defaults, however, differ in ways that change results, so never copy hyperparameter values from one library to the other:

- scikit-learn's StandardScaler centres by default and divides by the **population** standard deviation (n in the denominator); MLlib's does not centre by default and divides by the **sample** standard deviation (n - 1).
- scikit-learn's LogisticRegression is L2-regularised by default with C = 1.0, where C is an inverse regularisation strength. MLlib's has regParam = 0.0 by default, meaning no regularisation, with regParam a direct strength. The two objectives are scaled differently, so a C value does not translate into a regParam by simple inversion.
- scikit-learn's GridSearchCV uses stratified folds for classifiers; MLlib's CrossValidator assigns rows to folds randomly.

In scikit-learn a parameter inside a pipeline is addressed with the step name, two underscores and the parameter name: clf__C sets C on the step named clf. In MLlib you pass the Param object itself, lr.regParam, which is why you keep a reference to each stage.`,
        check: { q: 'Your team ports a scikit-learn model with LogisticRegression(C=1.0) to MLlib and leaves LogisticRegression() at its defaults. What changed?',
          options: ['The MLlib model is unregularised (regParam = 0.0), while the scikit-learn model was L2-regularised', 'Nothing: the defaults are identical', 'MLlib now uses L1 regularisation', 'MLlib uses C = 1.0 as well'],
          answer: 0, why: 'MLlib LogisticRegression defaults to regParam = 0.0. scikit-learn defaults to L2 with C = 1.0. The two models will generally have different coefficients.' } },

      { h: 'Pitfalls in production pipelines', md: `**Unseen categories at scoring time.** A StringIndexer fitted on training data raises an error by default when it meets a value it has not seen, such as a new ward opened after training. Set handleInvalid="keep" to map unseen values to an extra index, and monitor how often that bucket is used.

**Nulls in VectorAssembler.** VectorAssembler fails on null or NaN inputs by default. Impute first (the Imputer Estimator, inside the pipeline so its medians are learned on train only), or choose handleInvalid="skip" knowingly, because skipping drops rows and changes who gets a score.

**Feature logic outside the pipeline.** Any column computed in a notebook cell before pipeline.fit, such as a ratio or a log transform, must be recomputed identically in the scoring job. Either express it as a pipeline stage (SQLTransformer accepts a SELECT statement over __THIS__), or keep it in one shared function used by both jobs.

**Collecting to the driver.** toPandas() on scored data to compute a metric works on a sample and fails on the full table. Use the Evaluators, which run distributed.

**Version drift.** A PipelineModel saved with one Spark version is generally loadable by later versions, but test the load in your scoring environment before you rely on it, and store the Spark version and training-data snapshot alongside the model.

In **medicine**, MLlib pipelines are used where the features come from very large tables: readmission and length-of-stay models over millions of encounters, or claims-based risk scores across an insurer's whole membership. In **business**, they power churn, propensity and demand models built directly on the data lake. In both, the PipelineModel is what makes audit possible: you can say exactly which statistics and coefficients produced a given score.`,
      },
    ],
    caseStudy: { title: 'A readmission score that depended on who else went home that day', domain: 'medicine', md: `A hospital network built a model of 30-day readmission from 1.4 million historical discharges. In the notebook, the data scientist standardised length of stay, age and prior visit counts with statistics computed on the full table, then split 70/30 and trained an MLlib LogisticRegression. Validation AUC was 0.74.

The scoring job, written separately by an engineer, ran nightly on about 900 discharges. It reproduced the preprocessing by computing means and standard deviations on the nightly batch, then applied the saved coefficients. Nobody noticed for six weeks. Then a clinical lead pointed out that the average predicted risk on weekend nights was 18 percent, while the observed readmission rate for those patients was about 12 percent.

The cause was train/serve skew. On weekends fewer elective patients were discharged, so the nightly batch had a higher mean length of stay, about 6.8 days against 4.9 in the training data. Standardising with the batch's own mean shifted every patient's feature value, and with it the score. The same patient discharged on a Tuesday and a Sunday received different risks.

The rebuild put everything inside one Pipeline: an Imputer for missing lab values with indicator columns, StringIndexer with handleInvalid="keep" for discharge destination, OneHotEncoder, VectorAssembler, StandardScaler with withMean=True, and LogisticRegression. The team tuned regParam (0.0, 0.001, 0.01, 0.1) and elasticNetParam (0.0, 0.5) with a 3-fold CrossValidator: 8 combinations, 24 fits plus one refit, about 40 minutes on the existing cluster. The test set, split by a hash of patient_id so that no patient appeared on both sides, was evaluated once at the end: AUC 0.73, slightly lower than before, because the earlier figure had benefited from leakage.

The scoring job became two lines: load the PipelineModel, transform the batch. Over the next quarter the weekend average predicted risk was 12.6 percent against an observed 12.1 percent, and calibration no longer depended on the day of the week. The model directory now stores the PipelineModel, the Spark version, the training data snapshot date and the cross-validation metrics for every grid point.` },
    mistakes: [
      'Fitting a scaler, imputer or indexer on the full dataset before splitting. Put every Estimator inside the Pipeline so it learns from training folds only.',
      'Reimplementing preprocessing in the scoring job. Save the PipelineModel and load it; the scoring job should contain no feature statistics of its own.',
      'Assuming MLlib StandardScaler centres data. It does not by default (withMean=False); set it explicitly for dense features.',
      'Copying hyperparameters between scikit-learn and MLlib. C and regParam are parameterised differently and the defaults differ (C = 1.0 versus regParam = 0.0).',
      'Reporting the best cross-validation score as the expected performance. It is optimistically biased by the selection; evaluate bestModel once on an untouched test set.',
      'Leaving StringIndexer at handleInvalid="error" in production, so the first new category stops the scoring job.',
    ],
    interview: [
      { q: 'What is the difference between a Transformer and an Estimator in Spark ML?', a: 'A Transformer maps a DataFrame to a DataFrame with transform. Some apply a fixed rule, such as VectorAssembler; others are fitted Models that carry learned numbers. An Estimator has fit, which learns from a DataFrame and returns a Model, and that Model is a Transformer, for example StandardScaler returning a StandardScalerModel with the means and standard deviations. A Pipeline is an Estimator whose fit returns a PipelineModel of fitted Transformers.' },
      { q: 'How many models does CrossValidator train for a grid of 12 combinations and 5 folds?', a: 'Twelve times five, 60 fits for evaluation, plus one refit of the best combination on the full training input, so 61. Each fit is the full pipeline if the pipeline is the estimator, which is what you want so preprocessing is refitted inside each fold.' },
      { q: 'Why put preprocessing inside the pipeline instead of doing it once beforehand?', a: 'Two reasons. Leakage: statistics like means, medians or category vocabularies computed on all data let validation and test rows influence training features, which inflates the evaluation. Consistency: the fitted PipelineModel applies exactly the same frozen statistics at scoring time, which prevents train/serve skew.' },
      { q: 'When would you use TrainValidationSplit instead of CrossValidator?', a: 'When the data is large enough that a single validation split gives a stable estimate, or when each fit is expensive. It trains each combination once instead of k times, so a 6-combination grid costs 7 fits rather than 19 with 3 folds. With small data or noisy metrics, cross-validation is more reliable.' },
      { q: 'A model scores fine offline but its predicted probabilities are systematically off in production. What would you check first?', a: 'Train/serve skew: whether production features are computed the same way and with the same frozen statistics as training, ideally by loading the same PipelineModel. Then differences between the training population and the live population, and whether the offline evaluation leaked, for example preprocessing fitted before the split or the same patient in train and test.' },
    ],
    keyPoints: [
      'Transformers transform; Estimators fit and return Models, which are Transformers holding learned state.',
      'A Pipeline fits its stages in order on training data and returns a PipelineModel that you save and load as one unit.',
      'Every Estimator inside the pipeline learns only from training data, which prevents leakage and train/serve skew.',
      'MLlib StandardScaler defaults to withMean=False, withStd=True and uses the corrected sample standard deviation.',
      'CrossValidator trains combinations x folds models plus one refit; TrainValidationSplit trains combinations + 1.',
      'scikit-learn mirrors the API closely, but its defaults differ: centring, population standard deviation, and L2 regularisation with C = 1.0.',
    ],
    quiz: [
      { q: 'Which of these is an Estimator in Spark ML?',
        options: ['StringIndexer', 'VectorAssembler', 'SQLTransformer', 'A fitted LogisticRegressionModel'],
        answer: 0, why: 'StringIndexer must learn the category vocabulary from data, so it has fit and returns a StringIndexerModel. The other three only transform.' },
      { q: 'After cv_model = cv.fit(train), what is cv_model.bestModel trained on?',
        options: ['All of train, using the best parameter combination', 'The fold that gave the best score', 'Train and test together', 'Two thirds of train'],
        answer: 0, why: 'CrossValidator refits the best parameter combination on its entire input dataset after cross-validation.' },
      { q: 'Training values of a feature are 10, 20, 30. With MLlib StandardScaler defaults, what does the model output for 30?',
        options: ['3', '1', '30', '2.449'],
        answer: 0, why: 'Defaults are withMean=False, withStd=True. The corrected sample standard deviation is sqrt((100 + 0 + 100) / 2) = 10, so 30 / 10 = 3. No mean is subtracted.' },
      { q: 'Why does BinaryClassificationEvaluator need to know whether larger is better?',
        options: ['So CrossValidator can select the combination with the best metric, maximising AUC but minimising losses like RMSE', 'To choose the decision threshold', 'To decide the number of folds', 'To order rows before evaluation'],
        answer: 0, why: 'Tuners compare averaged metrics across combinations. For AUC larger is better; for RMSE (RegressionEvaluator) smaller is better.' },
      { q: 'You compute a log transform of income in a notebook before pipeline.fit and save only the PipelineModel. What is the risk?',
        options: ['The scoring job may not apply the same transform, creating train/serve skew', 'The log transform leaks the label', 'PipelineModel cannot be saved', 'There is no risk because the model is saved'],
        answer: 0, why: 'Only the stages inside the pipeline are saved. Logic computed outside must be reproduced exactly at scoring, or moved into the pipeline, for example with SQLTransformer.' },
      { q: 'A grid has 6 combinations. How many fits does TrainValidationSplit run?',
        options: ['7', '6', '18', '19'],
        answer: 0, why: 'One fit per combination on the training portion, plus one refit of the best on all the input: 6 + 1.' },
      { q: 'Which scikit-learn construct plays the role of MLlib CrossValidator with a BinaryClassificationEvaluator?',
        options: ['GridSearchCV(pipe, grid, cv=k, scoring="roc_auc")', 'cross_val_score with a single parameter setting', 'Pipeline.fit', 'train_test_split'],
        answer: 0, why: 'GridSearchCV evaluates every grid point with k-fold cross-validation using the chosen scorer and, with refit=True, refits the best one on all the data.' },
    ],
    practice: {
      type: 'code',
      prompt: `PySpark and MLlib do not run in the browser. You will build the same design with scikit-learn, whose Pipeline API MLlib copied. **X_train, X_test, y_train, y_test** hold a synthetic 30-day readmission dataset (numeric columns in **NUMERIC**, the ward name in **CATEGORICAL**).

1. Write **build_pipeline()** returning an unfitted sklearn **Pipeline** with two steps named **"prep"** and **"clf"** (inside the ColumnTransformer, name the numeric part **"num"**; the tests look for it):
   - "prep": a ColumnTransformer that applies StandardScaler to NUMERIC (mirrors VectorAssembler + StandardScaler(withMean=True)) and OneHotEncoder(handle_unknown="ignore") to CATEGORICAL (mirrors StringIndexer(handleInvalid="keep") + OneHotEncoder).
   - "clf": LogisticRegression(max_iter=1000) (mirrors LogisticRegression).
2. Write **tune(pipe, X, y)** returning a **fitted GridSearchCV** over clf__C in [0.01, 0.1, 1.0, 10.0], with cv=3 and scoring="roc_auc". This mirrors ParamGridBuilder + CrossValidator(numFolds=3, evaluator=BinaryClassificationEvaluator()).

The tests check the structure, that the scaler inside the best model was fitted on training data only, and that test AUC is above 0.72.`,
      setup: `import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(11)
n = 1500
ward = rng.choice(['ER', 'ICU', 'WARD'], n, p=[0.4, 0.2, 0.4])
age = rng.integers(18, 95, n)
prior = rng.poisson(1.5, n)
los = rng.gamma(2.0, 2.5, n).round(1)
weekend = rng.integers(0, 2, n)
logit = -4.0 + 0.03 * age + 0.45 * prior + 0.12 * los + 0.4 * weekend + np.where(ward == 'ICU', 0.8, 0.0)
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X = pd.DataFrame({'age': age, 'n_prior_visits': prior, 'los_days': los,
                  'weekend_discharge': weekend, 'ward': ward})
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
NUMERIC = ['age', 'n_prior_visits', 'los_days', 'weekend_discharge']
CATEGORICAL = ['ward']
`,
      starter: `from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

def build_pipeline():
    # Pipeline([('prep', ColumnTransformer([...])), ('clf', LogisticRegression(...))])
    return None

def tune(pipe, X, y):
    # GridSearchCV over clf__C with cv=3, scoring='roc_auc', then fit
    return None
`,
      tests: `from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
pipe = build_pipeline()
assert isinstance(pipe, Pipeline), 'build_pipeline must return a Pipeline'
assert [name for name, _ in pipe.steps] == ['prep', 'clf']
assert isinstance(pipe.named_steps['clf'], LogisticRegression)
assert not hasattr(pipe.named_steps['clf'], 'coef_'), 'return the pipeline unfitted'
search = tune(pipe, X_train, y_train)
assert isinstance(search, GridSearchCV)
assert search.cv == 3 and search.scoring == 'roc_auc'
assert sorted(p['clf__C'] for p in search.cv_results_['params']) == [0.01, 0.1, 1.0, 10.0]
best = search.best_estimator_
scaler = best.named_steps['prep'].named_transformers_['num']
assert np.allclose(scaler.mean_, X_train[NUMERIC].mean().values), 'scaler must be fitted on training data only'
auc = roc_auc_score(y_test, best.predict_proba(X_test)[:, 1])
assert auc > 0.72, f'test AUC {auc:.3f} too low'
print(f'best C = {search.best_params_["clf__C"]}, test AUC = {auc:.3f}')
print('All tests passed!')
`,
    },
    reading: [
      { title: 'MLlib: Machine Learning in Apache Spark', by: 'Xiangrui Meng et al., Journal of Machine Learning Research, 2016', note: 'Describes the design of MLlib, including the pipeline API.' },
      { title: 'ML Pipelines (MLlib Main Guide)', by: 'Apache Spark documentation', note: 'The reference for Transformers, Estimators, Pipelines, persistence and the tuning classes.' },
      { title: 'API design for machine learning software: experiences from the scikit-learn project', by: 'Lars Buitinck et al., 2013', note: 'Explains the estimator, transformer and pipeline conventions that MLlib adopted.' },
    ],
  },
  'sp-2-4': {
    minutes: 50,
    objectives: [
      'Turn categorical columns into model inputs with StringIndexer and OneHotEncoder, predicting the exact indices and vectors they produce',
      'Assemble numeric, boolean and vector columns into one features column with VectorAssembler and read sparse vector notation',
      'Choose among imputation, bucketing and scaling for numeric features, and place each step inside a pipeline',
      'Build point-in-time aggregate features with windows without leaking future information',
      'Handle high-cardinality and unseen categories at scale',
    ],
    prerequisites: ['sp-2-1', 'sp-2-3'],
    sections: [
      { h: 'What MLlib expects as input', md: `Every MLlib algorithm reads its inputs from **one column of type Vector**, called features by default, plus a numeric label column. A vector is a fixed-length array of doubles, stored either densely (every value) or sparsely (only the non-zero positions). Your raw data looks nothing like that: ward names are strings, ages are integers, admission dates are timestamps, and the most predictive information often lives in other tables, such as how many times this patient was admitted in the past year.

**Feature engineering** is the work of turning raw columns into that vector, and in Spark it splits into two parts:

- **Row-level transforms** done with MLlib feature stages, inside a Pipeline: encoding categories, imputing, bucketing, scaling, assembling.
- **Aggregate and temporal features** done with DataFrame operations before the pipeline: counts, sums and recency computed over windows and joins, which is where the work of lesson sp-2-1 comes back.

The previous lesson gave you the container, the Pipeline. This one is about what goes in it, and about getting each stage's exact behaviour right, because a feature that is computed slightly differently at scoring time is a silent bug.` },

      { h: 'StringIndexer: from labels to indices', md: `StringIndexer is an Estimator. fit learns a vocabulary; the fitted StringIndexerModel maps each string to a double index.

Its default ordering is **frequencyDesc**: the most frequent label gets 0, the next 1, and so on, with ties broken alphabetically. Take eight training rows of ward:

ER, ICU, ER, WARD, ER, ICU, MATERNITY, WARD

Counts: ER 3, ICU 2, WARD 2, MATERNITY 1. ER gets 0. ICU and WARD tie at 2, and ICU comes first alphabetically, so ICU gets 1 and WARD gets 2. MATERNITY gets 3.

~~~python
from pyspark.ml.feature import StringIndexer, IndexToString

indexer = StringIndexer(inputCol="ward", outputCol="ward_idx",
                        stringOrderType="frequencyDesc",   # default
                        handleInvalid="keep")
idx_model = indexer.fit(train)
idx_model.labels            # ['ER', 'ICU', 'WARD', 'MATERNITY']
~~~

The other orderings are frequencyAsc, alphabetDesc and alphabetAsc. Alphabetical ordering is useful when you need indices that do not change when frequencies shift between training runs.

**handleInvalid** decides what happens to a label the model has never seen, such as ONCOLOGY appearing after training:

- "error" (default): the transform fails.
- "skip": rows with unseen labels are dropped.
- "keep": unseen labels get one extra index, equal to the number of labels. Here ONCOLOGY maps to 4.

For a production scoring job, "keep" is usually right: the patient still gets a score, and the count of rows in the extra bucket is a monitoring metric.

The index is a **label, not a quantity**. ICU = 1 and WARD = 2 does not mean a ward is twice an ICU. A linear model fed raw indices would learn a single slope across arbitrary codes, so for linear models you one-hot encode next. Tree-based models in MLlib can use indexed columns directly: the StringIndexer output carries metadata marking it as categorical, and the trees split on sets of categories. The tree parameter maxBins must then be at least the number of categories of every categorical feature.

IndexToString reverses the mapping, which you use to turn predicted label indices back into names.`,
        check: { q: 'Training values: B, A, C, B, C, D, B. With StringIndexer defaults, what index does C get?',
          options: ['1', '0', '2', '3'],
          answer: 0, why: 'Counts are B 3, C 2, A 1, D 1. B gets 0, C gets 1, and the tie between A and D is broken alphabetically: A 2, D 3.' } },

      { h: 'OneHotEncoder and sparse vectors', md: `OneHotEncoder maps each index to a vector with a single 1.0. Since Spark 3.0 it is an Estimator (it learns how many categories each input has) and accepts several columns at once through inputCols and outputCols.

Its default is **dropLast=True**: with k categories it produces vectors of length k - 1, and the last category becomes the all-zero vector. With the four wards above:

| ward | index | vector (dropLast=True) |
|---|---|---|
| ER | 0 | [1, 0, 0] |
| ICU | 1 | [0, 1, 0] |
| WARD | 2 | [0, 0, 1] |
| MATERNITY | 3 | [0, 0, 0] |

Dropping one column avoids perfect collinearity: if all four columns were present, they would always sum to 1 and duplicate the model's intercept, so an unregularised linear model would have no unique solution. The dropped category becomes the reference level, and every other coefficient is read relative to it. Which category is dropped follows from the indexing: with frequencyDesc it is the least frequent one. If you want a specific reference, such as the general ward, pick the ordering or the labels so that it lands last.

MLlib stores these as **sparse vectors**, written (size, [indices], [values]). ER is (3, [0], [1.0]); MATERNITY is (3, [], []). For a column with 5,000 categories, a sparse vector stores one index and one value per row instead of 5,000 doubles, which is why one-hot encoding stays affordable at scale.

~~~python
from pyspark.ml.feature import OneHotEncoder

encoder = OneHotEncoder(inputCols=["ward_idx", "discharge_idx"],
                        outputCols=["ward_vec", "discharge_vec"],
                        dropLast=True, handleInvalid="keep")
~~~

With handleInvalid="keep" on the indexer, unseen labels already arrive as an extra index; the encoder's own handleInvalid="keep" makes it accept that index as an additional category rather than failing. That extra category is now the last one, so it is the one dropLast removes: unseen wards become the all-zero vector, and all four real wards keep a column (ER is [1, 0, 0, 0], MATERNITY is [0, 0, 0, 1]).

With regularised models (a non-zero regParam), collinearity no longer prevents a unique solution, so dropLast matters less, but keeping the default is still the clearest choice for interpretation.`,
        check: { q: 'A column has 5 categories and OneHotEncoder uses dropLast=True. The category with index 4 is encoded as:',
          options: ['(4, [], [])', '(5, [4], [1.0])', '(4, [3], [1.0])', '(5, [], [])'],
          answer: 0, why: 'dropLast gives vectors of length 5 - 1 = 4, and the last index (4) is the dropped reference category, encoded as all zeros: (4, [], []).' } },

      { h: 'VectorAssembler: one column of features', md: `VectorAssembler is a Transformer that concatenates numeric, boolean and vector columns, in the order you list them, into one vector column.

A worked example. One patient has age 67, los_days 4.0, and ward ER, so ward_vec = (3, [0], [1.0]).

~~~python
from pyspark.ml.feature import VectorAssembler

assembler = VectorAssembler(inputCols=["age", "los_days", "ward_vec"],
                            outputCol="features", handleInvalid="error")
~~~

The output has length 1 + 1 + 3 = 5: [67.0, 4.0, 1.0, 0.0, 0.0]. Sparse notation: (5, [0, 1, 2], [67.0, 4.0, 1.0]). VectorAssembler picks whichever representation is more compact for each row, so you will see both kinds in one column; the algorithms accept either.

The order of inputCols defines what each position means. Coefficients, feature importances and any explanation tooling refer to positions, so keep the list in one place in your code and record it with the model. The assembler also writes metadata with the names of each slot, which you can read from the features column's schema to map positions back to names.

**Nulls and NaN.** With the default handleInvalid="error", a null or NaN in any input column fails the transform. "skip" drops those rows, which silently removes patients from scoring. "keep" passes NaN through to the vector, which most algorithms cannot use. The usual solution is to impute before assembling, as the next section shows, so the assembler never sees a missing value.

The pandas and numpy equivalent of VectorAssembler is a horizontal stack, np.hstack of the column arrays, which is what the exercise asks you to write.`,
        figure: { caption: 'Row-level feature stages for one patient. StringIndexer and OneHotEncoder turn the ward into a sparse 3-vector; VectorAssembler concatenates it with the numeric columns into the 5-element features vector.',
          svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="af" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><rect x="20" y="30" width="110" height="36" rx="4" fill="var(--fig-soft)"/><text x="75" y="53" text-anchor="middle" fill="currentColor" stroke="none">ward = "ER"</text><line x1="130" y1="48" x2="168" y2="48" marker-end="url(#af)"/><rect x="170" y="30" width="120" height="36" rx="4" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="230" y="53" text-anchor="middle" fill="currentColor" stroke="none">StringIndexer</text><line x1="290" y1="48" x2="318" y2="48" marker-end="url(#af)"/><text x="350" y="53" text-anchor="middle" fill="currentColor" stroke="none">0.0</text><line x1="380" y1="48" x2="408" y2="48" marker-end="url(#af)"/><rect x="410" y="30" width="120" height="36" rx="4" fill="var(--fig-accent)" fill-opacity="0.35"/><text x="470" y="53" text-anchor="middle" fill="currentColor" stroke="none">OneHotEncoder</text><line x1="530" y1="48" x2="545" y2="48"/><text x="590" y="44" text-anchor="middle" fill="currentColor" stroke="none">(3,[0],[1.0])</text><text x="590" y="62" text-anchor="middle" fill="currentColor" stroke="none">ward_vec</text><rect x="20" y="96" width="110" height="36" rx="4" fill="var(--fig-soft)"/><text x="75" y="119" text-anchor="middle" fill="currentColor" stroke="none">age = 67</text><rect x="20" y="144" width="110" height="36" rx="4" fill="var(--fig-soft)"/><text x="75" y="167" text-anchor="middle" fill="currentColor" stroke="none">los_days = 4.0</text><line x1="130" y1="114" x2="246" y2="200" marker-end="url(#af)"/><line x1="130" y1="162" x2="246" y2="206" marker-end="url(#af)"/><line x1="590" y1="70" x2="400" y2="200" marker-end="url(#af)"/><rect x="250" y="196" width="150" height="36" rx="4" fill="var(--fig-accent-2)" fill-opacity="0.3"/><text x="325" y="219" text-anchor="middle" fill="currentColor" stroke="none">VectorAssembler</text><line x1="325" y1="232" x2="325" y2="252" marker-end="url(#af)"/><text x="325" y="270" text-anchor="middle" fill="currentColor" stroke="none">features = [67.0, 4.0, 1.0, 0.0, 0.0]</text><text x="325" y="290" text-anchor="middle" fill="currentColor" stroke="none">sparse: (5, [0, 1, 2], [67.0, 4.0, 1.0])</text></svg>` },
        check: { q: 'VectorAssembler gets inputCols ["a", "v", "b"] where a = 2.0, v = (4, [1], [1.0]) and b = 0.0. What is the output?',
          options: ['(6, [0, 2], [2.0, 1.0])', '(6, [0, 1], [2.0, 1.0])', '(3, [0, 1], [2.0, 1.0])', '(6, [0, 2, 5], [2.0, 1.0, 0.0])'],
          answer: 0, why: 'Length 1 + 4 + 1 = 6. a sits at position 0, v occupies positions 1 to 4 with its 1.0 at v-position 1, which is overall position 2, and b = 0.0 is not stored in sparse form.' } },

      { h: 'Numeric features: impute, bucket, scale', md: `**Imputer** is an Estimator that replaces missing values with a statistic learned on training data: strategy "mean" (default), "median", or "mode" (added in Spark 3.1). It treats null and NaN as missing, and missingValue lets you name a sentinel such as -1. Imputing does not tell the model that a value was missing, so add an indicator column first:

~~~python
from pyspark.ml.feature import Imputer

df = df.withColumn("lactate_missing", F.col("lactate").isNull().cast("int"))
imputer = Imputer(inputCols=["lactate", "bmi"], outputCols=["lactate_i", "bmi_i"],
                  strategy="median")
~~~

The median that Imputer computes is approximate (it uses Spark's approximate quantile algorithm), which is fine for imputation and is one reason not to expect bit-identical results with pandas.

**Bucketizer** is a Transformer that maps a continuous value to a bucket index using split points you choose. With splits [-inf, 18, 40, 65, inf], the buckets are [-inf, 18), [18, 40), [40, 65) and [65, inf]: each bucket includes its left edge, and only the last includes its right edge. So age 17 is bucket 0, age 40 is bucket 2, and age 67 is bucket 3. Values outside the splits are an error unless you include -inf and inf; NaN is handled by handleInvalid.

~~~python
from pyspark.ml.feature import Bucketizer, QuantileDiscretizer

age_band = Bucketizer(splits=[-float("inf"), 18, 40, 65, float("inf")],
                      inputCol="age", outputCol="age_band")
los_q = QuantileDiscretizer(numBuckets=4, inputCol="los_days", outputCol="los_quartile")
~~~

**QuantileDiscretizer** is an Estimator that learns the split points from the data's approximate quantiles, giving roughly equal-sized buckets; relativeError controls the approximation.

Bucketing helps linear models capture non-linear effects (risk that rises sharply after 65) and makes features robust to outliers. It costs resolution; for tree models, which find their own thresholds, it rarely helps.

**Transforms and scaling.** Heavily skewed quantities such as costs and lengths of stay often work better after F.log1p, computed as an ordinary column expression (or a SQLTransformer stage so it travels with the model). StandardScaler, from the previous lesson, matters for regularised linear models and for distance-based methods, and not at all for trees. MinMaxScaler and MaxAbsScaler exist too; MaxAbsScaler keeps sparse vectors sparse.`,
        check: { q: 'A Bucketizer uses splits [0, 10, 20, 30]. Which bucket does the value 20 fall into?',
          options: ['2', '1', '3', 'It is an error'],
          answer: 0, why: 'Buckets are [0, 10), [10, 20) and [20, 30]. Each bucket includes its left edge, so 20 belongs to bucket 2, the third bucket.' } },

      { h: 'Aggregate and temporal features without leakage', md: `The strongest features in healthcare and business models are rarely raw columns. They are summaries of history: admissions in the past year, days since the last visit, spend in the last 90 days, the trend in a lab value. In Spark you build them with windows and joins before the Pipeline.

The rule that governs them is **point-in-time correctness**: a feature for a prediction made at time t may only use information available before t. A feature such as "number of admissions in the patient's record" computed over the full table includes admissions that happened after the prediction date, and it will make a readmission model look excellent offline and fail in production.

Windows with a range frame on a timestamp give you exactly the past. Suppose one patient has admissions on days 0, 100, 300 and 500, and you want the count of admissions in the 365 days before each one, excluding the current one:

- Day 0: nothing earlier. Count 0.
- Day 100: day 0 is within 365 days. Count 1.
- Day 300: days 0 and 100 are within [-65, 299]. Count 2.
- Day 500: the window is [135, 499], which contains only day 300. Count 1.

~~~python
from pyspark.sql import Window

secs = F.col("admit_ts").cast("long")                 # seconds since epoch
w365 = (Window.partitionBy("patient_id").orderBy(secs)
              .rangeBetween(-365 * 86400, -1))         # strictly before this admission

feats = (adm
    .withColumn("adm_prev_365d", F.count("*").over(w365))
    .withColumn("cost_prev_365d", F.coalesce(F.sum("cost").over(w365), F.lit(0.0)))
    .withColumn("days_since_prev",
                F.datediff("admit_ts",
                           F.lag("discharge_ts").over(Window.partitionBy("patient_id")
                                                            .orderBy("admit_ts")))))
~~~

The frame ends at -1 second, not 0, so the current admission is excluded. days_since_prev is null for a first admission: decide whether that becomes a large value, a separate indicator, or both.

Features from other tables follow the same rule. Joining lab results to admissions, you keep only labs with a timestamp before the prediction time, then aggregate. Spark has no as-of join operator for DataFrames, so the usual pattern is a join on patient_id with a condition lab_ts < admit_ts, followed by a window or groupBy to pick the latest or summarise. Bound the time range in the join condition (for example, labs in the 30 days before admission) so the join does not explode.`,
        check: { q: 'A patient has visits on days 10, 50, 400 and 420. Using a frame of the previous 365 days, excluding the current visit, what is the count for day 420?',
          options: ['1', '2', '3', '0'],
          answer: 0, why: 'The window covers days 55 to 419. Day 400 is inside it; day 50 is not (420 - 50 = 370 days earlier), and neither is day 10. The count is 1.' } },

      { h: 'High-cardinality categories and the full pipeline', md: `Diagnosis codes, product SKUs, merchant ids and zip codes can have tens of thousands of values. One-hot encoding them is possible thanks to sparse vectors, but rare categories carry little signal, inflate the model, and are the ones most likely to be unseen at scoring time. Three standard approaches:

- **Group rare values** before indexing: replace categories seen fewer than, say, 50 times in training with "OTHER". Compute the frequent list on training data only and apply it as a broadcast join or an isin condition.
- **Use the natural hierarchy**: ICD-10 codes start with a letter and two digits that form a category, so the first three characters often carry most of the signal at a fraction of the cardinality.
- **Hash** with FeatureHasher, which maps any number of raw values into a fixed-size sparse vector with no vocabulary to fit. Unseen values need no special handling. The cost is collisions (different values sharing a slot) and features you cannot name.

Target encoding (replacing a category with the average label for that category) is powerful but leaks the label unless it is computed out-of-fold, inside the cross-validation loop; treat it as an advanced technique.

Putting the row-level stages together:

~~~python
from pyspark.ml import Pipeline
from pyspark.ml.feature import (StringIndexer, OneHotEncoder, Imputer,
                                Bucketizer, VectorAssembler, StandardScaler)
from pyspark.ml.classification import LogisticRegression

stages = [
    StringIndexer(inputCols=["ward", "dx3"], outputCols=["ward_idx", "dx3_idx"], handleInvalid="keep"),
    OneHotEncoder(inputCols=["ward_idx", "dx3_idx"], outputCols=["ward_vec", "dx3_vec"], handleInvalid="keep"),
    Imputer(inputCols=["lactate"], outputCols=["lactate_i"], strategy="median"),
    Bucketizer(splits=[-float("inf"), 18, 40, 65, float("inf")], inputCol="age", outputCol="age_band"),
    OneHotEncoder(inputCols=["age_band"], outputCols=["age_vec"]),
    VectorAssembler(inputCols=["adm_prev_365d", "cost_prev_365d", "lactate_i", "lactate_missing"],
                    outputCol="num_vec"),
    StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True),
    VectorAssembler(inputCols=["num_scaled", "ward_vec", "dx3_vec", "age_vec"], outputCol="features"),
    LogisticRegression(labelCol="readmit_30d", regParam=0.01),
]
model = Pipeline(stages=stages).fit(train)
~~~

The temporal features (adm_prev_365d, cost_prev_365d) were computed with windows beforehand, by the same shared function for training and scoring; everything with learned state is inside the pipeline. In **medicine** this structure is the core of readmission, sepsis and length-of-stay models built on encounter tables; in **business** the same stages with different columns produce churn, fraud and propensity features over transactions and customers.`,
      },
    ],
    caseStudy: { title: 'Diagnosis codes, unseen values and a leaky count', domain: 'medicine', md: `An insurer built a model to predict which members would have an avoidable emergency visit in the next 90 days, trained on 3.2 million member-months. The first version used the full ICD-10 diagnosis code of each member's most recent claim, indexed with StringIndexer and one-hot encoded: about 21,000 distinct codes in training.

Two problems appeared in the first month of scoring. First, the scoring job failed on its first run, because 1,800 codes in the new month had never appeared in training and StringIndexer was at its default handleInvalid="error". Setting handleInvalid="keep" fixed the failure, but 4 percent of members now fell into the single "unseen" bucket. Second, offline AUC was 0.81, but on the first month of real outcomes it was 0.69.

The team addressed cardinality by truncating codes to their three-character category, which reduced 21,000 values to about 1,700, and by grouping categories seen fewer than 200 times in training into OTHER, leaving 640 levels. The unseen rate dropped to 0.3 percent, and the coefficient table became readable by the clinical reviewers.

The AUC gap had a different cause. One feature, "ER visits in the last 12 months", had been computed with a groupBy over each member's entire claims history and joined back to every member-month. For a member-month in January 2022 it included visits from all of 2022 and 2023, some of which were the very outcomes being predicted. The team rebuilt it with a window partitioned by member_id, ordered by the month start in seconds, with rangeBetween(-365 * 86400, -1), so each row counted only visits before the start of that month.

After the fix the offline AUC fell to 0.74 and the next two months of live outcomes came in at 0.73 and 0.74. The lower offline figure was the honest one. The team added a test to the feature job: for a sample of rows, recompute each temporal feature from raw claims with an explicit date filter and assert it matches, which would have caught the leak before training.` },
    mistakes: [
      'Feeding StringIndexer output directly to a linear model. Indices are arbitrary codes; one-hot encode them, or use a tree model that reads the categorical metadata.',
      'Leaving handleInvalid="error" on StringIndexer in a scoring job, so the first unseen category stops it. Use "keep" and monitor the unseen bucket.',
      'Forgetting which category dropLast removes. With the default handleInvalid="error" it is the least frequent category; with handleInvalid="keep" it is the extra unseen bucket, so every real category keeps its own column. Check the vector sizes before reading coefficients.',
      'Computing history features with a groupBy over all time and joining them back, which leaks future events. Use range windows that end before the prediction time.',
      'Imputing without an indicator column, which throws away the signal that a value was missing.',
      'One-hot encoding very high-cardinality columns without grouping rare values, producing huge, unstable models and many unseen categories at scoring time.',
    ],
    interview: [
      { q: 'How does StringIndexer assign indices by default, and why does it matter?', a: 'By descending frequency on the training data, with ties broken alphabetically, so the most common label gets 0. It matters because the mapping is learned state: a refit on new data can reorder indices, which is why the fitted model must be saved with the pipeline, and because with OneHotEncoder dropLast (and the default handleInvalid) the least frequent label becomes the reference category.' },
      { q: 'Why does OneHotEncoder drop the last category by default?', a: 'With all k indicator columns present they always sum to one, which is perfectly collinear with the intercept, so an unregularised linear model has no unique solution. Dropping one makes it the reference level. With regularisation or tree models the issue is much smaller, but the default still gives interpretable coefficients.' },
      { q: 'What does (5, [0, 2], [3.0, 1.0]) mean?', a: 'A sparse vector of length 5 whose position 0 holds 3.0 and position 2 holds 1.0; every other position is 0. Sparse storage is what keeps one-hot encoding of high-cardinality columns affordable in MLlib.' },
      { q: 'How would you compute "number of admissions in the previous year" for each admission without leakage?', a: 'A window partitioned by patient, ordered by the admission timestamp cast to seconds, with rangeBetween(-365 * 86400, -1), and count over it. The range frame uses calendar time regardless of how many rows exist, and ending at -1 excludes the current admission and anything later. I would also test a sample against a direct date-filtered recomputation.' },
      { q: 'How would you handle a categorical feature with 50,000 levels?', a: 'Options are grouping rare levels into OTHER based on training frequencies, using a natural hierarchy such as the first characters of a code, or FeatureHasher to a fixed-size sparse vector. Target encoding is possible but must be computed out-of-fold. In all cases unseen values at scoring time need an explicit rule, such as handleInvalid="keep".' },
    ],
    keyPoints: [
      'MLlib models read one Vector column; feature engineering builds it from raw columns and from history.',
      'StringIndexer orders by frequency descending with alphabetical tiebreaks; handleInvalid="keep" maps unseen labels to an extra index.',
      'OneHotEncoder with dropLast=True gives k - 1 sized sparse vectors, with the last index as the all-zero reference.',
      'VectorAssembler concatenates columns in the listed order and fails on nulls by default; impute first.',
      'Imputer, QuantileDiscretizer and StandardScaler are Estimators and belong inside the pipeline; Bucketizer and VectorAssembler are Transformers.',
      'Temporal features must be point-in-time correct: range windows that end before the prediction time.',
      'High-cardinality categories need grouping, hierarchy truncation or hashing, plus a rule for unseen values.',
    ],
    quiz: [
      { q: 'A StringIndexer fitted on wards [ER, ER, ICU] with handleInvalid="keep" meets "ONCOLOGY". What index does it output?',
        options: ['2', '0', '1', 'null'],
        answer: 0, why: 'There are 2 known labels (ER 0, ICU 1); "keep" maps any unseen label to the next index, 2.' },
      { q: 'Which pair of stages is the usual way to feed a string column to a logistic regression in MLlib?',
        options: ['StringIndexer, then OneHotEncoder', 'OneHotEncoder, then StringIndexer', 'VectorAssembler alone', 'Bucketizer, then StandardScaler'],
        answer: 0, why: 'OneHotEncoder works on indices, so StringIndexer comes first. VectorAssembler cannot take string columns.' },
      { q: 'VectorAssembler has inputCols ["age", "bmi"] and one row has bmi = null. With default settings what happens?',
        options: ['The transform fails', 'The row is dropped', 'bmi becomes 0.0', 'bmi becomes NaN'],
        answer: 0, why: 'handleInvalid defaults to "error". "skip" would drop the row and "keep" would output NaN.' },
      { q: 'Which of these is an Estimator?',
        options: ['QuantileDiscretizer', 'Bucketizer', 'VectorAssembler', 'SQLTransformer'],
        answer: 0, why: 'QuantileDiscretizer learns split points from data quantiles, so it must be fitted. Bucketizer uses splits you give it.' },
      { q: 'A feature "total claims per member" is computed with groupBy(member_id) over the full history and joined to monthly training rows. What is wrong?',
        options: ['Each row sees claims from after its own month, which leaks future information', 'groupBy cannot be used for features', 'The join will always fan out', 'Nothing, as long as the model is regularised'],
        answer: 0, why: 'A whole-history aggregate includes events after the prediction time. Use a window ending before each row\'s time.' },
      { q: 'With OneHotEncoder(dropLast=True) and the default handleInvalid="error", after a frequencyDesc StringIndexer, which category becomes the reference level?',
        options: ['The least frequent category in training', 'The most frequent category', 'The alphabetically first category', 'A random category'],
        answer: 0, why: 'frequencyDesc gives the least frequent label the highest index, and dropLast drops the highest index.' },
      { q: 'Why might FeatureHasher be chosen over StringIndexer + OneHotEncoder for merchant ids?',
        options: ['It needs no fitted vocabulary, handles unseen values automatically and keeps a fixed vector size, at the cost of collisions', 'It is more interpretable', 'It guarantees no two values share a slot', 'It produces dense vectors'],
        answer: 0, why: 'Hashing maps any value to one of a fixed number of slots without fitting, so new merchants need no handling, but different values can collide and slots have no names.' },
    ],
    practice: {
      type: 'code',
      prompt: `MLlib does not run in the browser, so you will implement what its feature stages do, with plain Python and numpy, and check them against the worked examples in this lesson.

1. **fit_string_indexer(values)**: return a dict label -> index, ordered by frequency descending with ties broken alphabetically. Mirrors StringIndexer(stringOrderType="frequencyDesc").fit(df).labels.
2. **index_values(values, mapping, handle_invalid="error")**: return a numpy int array of indices. For an unseen label, raise ValueError when handle_invalid is "error", and return len(mapping) when it is "keep". Mirrors StringIndexerModel.transform with handleInvalid.
3. **one_hot(indices, size, drop_last=True)**: return a float numpy array with one row per index. With drop_last it has size - 1 columns and the last index is all zeros; without it, size columns. Mirrors OneHotEncoder(dropLast=...), as dense arrays.
4. **assemble(columns)**: given a list of 1-D arrays (one value per row) and 2-D arrays (several columns per row), return their horizontal concatenation as a float array, raising ValueError if any value is NaN. Mirrors VectorAssembler(handleInvalid="error").`,
      setup: `import numpy as np
TRAIN_WARDS = ['ER', 'ICU', 'ER', 'WARD', 'ER', 'ICU', 'MATERNITY', 'WARD']
`,
      starter: `def fit_string_indexer(values):
    return {}

def index_values(values, mapping, handle_invalid='error'):
    return np.array([])

def one_hot(indices, size, drop_last=True):
    return np.zeros((len(indices), size))

def assemble(columns):
    return np.array([])
`,
      tests: `m = fit_string_indexer(TRAIN_WARDS)
assert m == {'ER': 0, 'ICU': 1, 'WARD': 2, 'MATERNITY': 3}, m
assert fit_string_indexer(['B', 'A', 'C', 'B', 'C', 'D', 'B']) == {'B': 0, 'C': 1, 'A': 2, 'D': 3}
idx = index_values(['WARD', 'ER', 'ONCOLOGY'], m, handle_invalid='keep')
assert idx.dtype.kind == 'i' and list(idx) == [2, 0, 4]
try:
    index_values(['ONCOLOGY'], m)
    raise AssertionError('unseen label must raise ValueError by default')
except ValueError:
    pass
oh = one_hot([0, 3, 2], 4)
assert oh.shape == (3, 3)
assert oh.tolist() == [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
assert one_hot([3, 1], 4, drop_last=False).tolist() == [[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]
X = assemble([np.array([67, 45]), np.array([4.0, 2.5]), one_hot([0, 3], 4)])
assert X.shape == (2, 5) and X.dtype == float
assert X.tolist() == [[67.0, 4.0, 1.0, 0.0, 0.0], [45.0, 2.5, 0.0, 0.0, 0.0]]
try:
    assemble([np.array([1.0, np.nan])])
    raise AssertionError('NaN must raise ValueError')
except ValueError:
    pass
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Feature Engineering for Machine Learning', by: 'Alice Zheng and Amanda Casari (O\'Reilly, 2018)', note: 'Categorical encodings, hashing, binning and scaling, with the reasoning behind each.' },
      { title: 'Extracting, transforming and selecting features (MLlib guide)', by: 'Apache Spark documentation', note: 'Reference for StringIndexer, OneHotEncoder, VectorAssembler, Imputer, Bucketizer, QuantileDiscretizer and FeatureHasher.' },
      { title: 'Spark: The Definitive Guide', by: 'Bill Chambers and Matei Zaharia (O\'Reilly, 2018)', note: 'The chapters on preprocessing and feature engineering walk through MLlib feature transformers with examples.' },
    ],
  },
};
