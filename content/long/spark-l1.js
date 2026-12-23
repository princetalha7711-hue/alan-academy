// Apache Spark, level 1 (long-form lessons). See content/SPEC.md.
// PySpark does not run in the browser. Exercises use MINI_SPARK (a small pure-Python
// engine with PySpark's RDD method names) or pandas equivalents.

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
  'sp-1-1': {
    minutes: 45,
    objectives: [
      'Explain when a single machine stops being enough and what Spark does about it',
      'Name the parts of a Spark application (driver, executors, cluster manager) and what each one does',
      'Work out how many partitions, tasks and waves a scan will produce, and why the last wave matters',
      'Describe how jobs split into stages at shuffle boundaries',
      'Judge when Spark is the wrong tool and a single-machine library is better',
    ],
    prerequisites: [],
    visual: 'spark', visualAt: 2,
    sections: [
      { h: 'When one machine is not enough', md: `Most data work starts on a laptop with pandas. Pandas holds the whole table in the memory of one process and uses one CPU core for most operations. That is a good design for data up to a few gigabytes. It breaks in two ways as data grows.

The first is **memory**. A pandas DataFrame usually needs several times the size of the file on disk once strings are turned into Python objects and intermediate copies are made during a join or a group-by. A 40 GB file will not fit on a 32 GB machine, no matter how patient you are.

The second is **time**. Suppose you need to scan 2 TB of hospital claims, and assume one machine can read from disk at about 500 MB per second. That machine needs 2,000,000 MB / 500 MB/s = 4,000 seconds, a little over an hour, just to read the bytes once, before any computation. If the same 2 TB is spread across 50 machines that each read their own 40 GB share at the same speed, the read takes 40,000 / 500 = 80 seconds. You did not make any disk faster. You used 50 of them at once.

That is the whole idea of distributed computing: split the data, send the work to where the data is, run the pieces in parallel, and combine the results. The hard parts are the coordination. Someone has to decide which machine reads which piece, notice when a machine dies halfway through, and move data between machines when a computation needs rows that live in different places.

**Apache Spark** is a system that does that coordination for you. It started at UC Berkeley's AMPLab in 2009, became an Apache top-level project in 2014, and is now the standard engine for large-scale batch processing, with APIs in Python (PySpark), SQL, Scala, Java and R. You write code that looks like single-machine DataFrame or SQL code, and Spark turns it into thousands of small tasks spread across a cluster.

A note on how this course runs: PySpark needs a Java runtime and a cluster (or at least a local JVM), so it cannot run inside your browser. The code blocks show real PySpark that you can run on your own machine or on a managed platform such as Databricks. The coding exercises use small pure-Python models of the same ideas, and each one says so.` },

      { h: 'The cluster: driver, executors and a cluster manager', md: `Every Spark application has the same three kinds of parts.

- The **driver** is the process that runs your program: the Python script or notebook that creates a **SparkSession**. It does not process the bulk of the data. It turns your code into an execution plan, splits the plan into tasks, sends tasks to executors, tracks which ones finished, and collects small results back.
- **Executors** are worker processes, usually one or a few per machine in the cluster. Each executor has a number of **cores** (task slots) and a slice of memory. An executor with 4 cores can run 4 tasks at the same time. Executors also hold cached data and write the intermediate files used by shuffles.
- The **cluster manager** hands out machines. Spark can run on its own standalone manager, on Hadoop YARN, or on Kubernetes; managed services such as Databricks, Amazon EMR and Google Dataproc wrap one of these for you. The cluster manager starts executors; it does not schedule individual Spark tasks. That is the driver's job.

The words to keep straight are **slots** and **tasks**. If you have 4 executors with 4 cores each, you have 16 slots, so at most 16 tasks run at any instant. Everything else waits in a queue on the driver.

There is one more running mode you will use constantly: **local mode**. With master set to local[*], the driver and a single executor live inside one process on your laptop and the executor gets one slot per CPU core. Nothing about your code changes between local mode and a 200-machine cluster, which is why local mode is the normal way to develop and test Spark code on small samples.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><rect x="20" y="105" width="140" height="90" rx="8" fill="var(--fig-soft)"/><text x="90" y="135" text-anchor="middle" fill="currentColor" stroke="none">Driver</text><text x="90" y="155" text-anchor="middle" fill="currentColor" stroke="none">your program,</text><text x="90" y="172" text-anchor="middle" fill="currentColor" stroke="none">plans and schedules</text><rect x="230" y="15" width="180" height="40" rx="8"/><text x="320" y="40" text-anchor="middle" fill="currentColor" stroke="none">Cluster manager</text><line x1="160" y1="120" x2="230" y2="45" marker-end="url(#a1)"/><text x="150" y="70" fill="currentColor" stroke="none">asks for executors</text><g><rect x="300" y="75" width="320" height="60" rx="8"/><text x="310" y="95" fill="currentColor" stroke="none">Executor 1 (2 cores)</text><rect x="470" y="85" width="65" height="40" rx="4" fill="var(--fig-accent)"/><text x="502" y="110" text-anchor="middle" fill="#fff" stroke="none">task P0</text><rect x="545" y="85" width="65" height="40" rx="4" fill="var(--fig-accent)"/><text x="577" y="110" text-anchor="middle" fill="#fff" stroke="none">task P1</text></g><g><rect x="300" y="150" width="320" height="60" rx="8"/><text x="310" y="170" fill="currentColor" stroke="none">Executor 2 (2 cores)</text><rect x="470" y="160" width="65" height="40" rx="4" fill="var(--fig-accent)"/><text x="502" y="185" text-anchor="middle" fill="#fff" stroke="none">task P2</text><rect x="545" y="160" width="65" height="40" rx="4" fill="var(--fig-accent)"/><text x="577" y="185" text-anchor="middle" fill="#fff" stroke="none">task P3</text></g><g><rect x="300" y="225" width="320" height="60" rx="8"/><text x="310" y="245" fill="currentColor" stroke="none">Executor 3 (2 cores)</text><rect x="470" y="235" width="65" height="40" rx="4" fill="var(--fig-accent)"/><text x="502" y="260" text-anchor="middle" fill="#fff" stroke="none">task P4</text><rect x="545" y="235" width="65" height="40" rx="4" fill="var(--fig-accent-2)"/><text x="577" y="260" text-anchor="middle" fill="currentColor" stroke="none">idle</text></g><line x1="160" y1="140" x2="298" y2="105" marker-end="url(#a1)"/><line x1="160" y1="150" x2="298" y2="180" marker-end="url(#a1)"/><line x1="160" y1="165" x2="298" y2="250" marker-end="url(#a1)"/><text x="170" y="225" fill="currentColor" stroke="none">sends tasks,</text><text x="170" y="242" fill="currentColor" stroke="none">gets status back</text></svg>`, caption: 'One Spark application. The driver asks the cluster manager for executors, then sends one task per partition to free cores. Five partitions on six slots leave one slot idle.' },
        check: { q: 'Your cluster has 5 executors with 8 cores each. What is the most tasks that can run at the same moment?', options: ['5', '8', '40', 'As many as there are partitions'], answer: 2, why: 'Each core is one task slot: 5 x 8 = 40. Extra tasks queue on the driver until a slot frees up.' } },

      { h: 'Partitions, tasks and waves', md: `Spark never processes a dataset as one block. It splits it into **partitions**, and within a stage of work **one task processes one partition**. Partitions are the unit of parallelism: if a dataset has 3 partitions, at most 3 tasks can work on it at once, however many cores you pay for.

When Spark reads files with the DataFrame API, it cuts them into splits of at most **spark.sql.files.maxPartitionBytes**, which defaults to 128 MB. (For small inputs Spark shrinks the split size so every core gets some work, and it packs many tiny files into one split, but for large inputs 128 MB is the number to remember.)

Work an example by hand. You read a 10 GB CSV file, which is 10 x 1,024 = 10,240 MB:

- partitions = ceil(10,240 / 128) = **80**
- your cluster has 4 executors x 4 cores = **16 slots**
- the 80 tasks run in **waves** of 16: ceil(80 / 16) = **5 waves**
- if each task takes about 30 seconds, the stage takes about 5 x 30 = **150 seconds**

Now add one more megabyte so the file is 10,241 MB. Partitions become ceil(10,241 / 128) = 81 and waves ceil(81 / 16) = 6, but the 81st task holds only 1 MB, so the sixth wave finishes almost at once and the stage still takes about 150 seconds. The wave count alone does not predict time; the size of the tasks in the last wave does. Now make the file one full block bigger, 10,368 MB: there are still 81 partitions and 6 waves, but the 81st task is a full 128 MB and takes the same 30 seconds, so the stage takes about 6 x 30 = **180 seconds**. The data grew by 1.25 percent and the runtime by 20 percent, because the sixth wave runs one full-size task while 15 slots sit idle. This is why people choose partition counts that are a multiple of the slot count, and why Spark's tuning guide suggests around 2 to 3 tasks per CPU core: with many small tasks, the half-empty last wave is a small fraction of the total.

The formula, symbol by symbol:

waves = ceil(P / (E x C))

where **P** is the number of partitions, **E** the number of executors, **C** the cores per executor, and **ceil** rounds up to the next whole number. The ideal stage time is roughly waves x (time per task). Reality is messier, because tasks are not all the same length. A single task that takes ten times longer than the rest, a **straggler**, holds the whole stage open while the other slots wait. Stragglers usually come from **skew**: one partition holding far more data than the others, such as one hospital that produces a third of all claims.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><line x1="90" y1="250" x2="610" y2="250"/><line x1="90" y1="250" x2="90" y2="30"/><text x="350" y="285" text-anchor="middle" fill="currentColor" stroke="none">time (seconds)</text><text x="30" y="140" fill="currentColor" stroke="none" transform="rotate(-90 30 140)" text-anchor="middle">task slots</text><text x="90" y="268" text-anchor="middle" fill="currentColor" stroke="none">0</text><text x="240" y="268" text-anchor="middle" fill="currentColor" stroke="none">10</text><text x="390" y="268" text-anchor="middle" fill="currentColor" stroke="none">20</text><text x="540" y="268" text-anchor="middle" fill="currentColor" stroke="none">30</text><text x="80" y="65" text-anchor="end" fill="currentColor" stroke="none">slot 1</text><text x="80" y="115" text-anchor="end" fill="currentColor" stroke="none">slot 2</text><text x="80" y="165" text-anchor="end" fill="currentColor" stroke="none">slot 3</text><text x="80" y="215" text-anchor="end" fill="currentColor" stroke="none">slot 4</text><g fill="var(--fig-accent)"><rect x="92" y="45" width="146" height="34"/><rect x="92" y="95" width="146" height="34"/><rect x="92" y="145" width="146" height="34"/><rect x="92" y="195" width="146" height="34"/><rect x="242" y="45" width="146" height="34"/><rect x="242" y="95" width="146" height="34"/><rect x="242" y="145" width="146" height="34"/><rect x="242" y="195" width="146" height="34"/><rect x="392" y="45" width="146" height="34"/><rect x="392" y="95" width="146" height="34"/></g><g fill="var(--fig-soft)" stroke-dasharray="4 3"><rect x="392" y="145" width="146" height="34"/><rect x="392" y="195" width="146" height="34"/></g><text x="165" y="40" text-anchor="middle" fill="currentColor" stroke="none">wave 1</text><text x="315" y="40" text-anchor="middle" fill="currentColor" stroke="none">wave 2</text><text x="465" y="40" text-anchor="middle" fill="currentColor" stroke="none">wave 3</text><text x="465" y="167" text-anchor="middle" fill="currentColor" stroke="none">idle</text><text x="465" y="217" text-anchor="middle" fill="currentColor" stroke="none">idle</text></svg>`, caption: 'Ten 10-second tasks on 4 slots need ceil(10/4) = 3 waves and 30 seconds. The last wave uses 2 of 4 slots, so the slots are busy 100 of 120 slot-seconds (83 percent).' },
        check: { q: 'A 25,600 MB input is read with the default 128 MB split size on a cluster with 50 slots. How many waves does the scan need?', options: ['2', '4', '5', '200'], answer: 1, why: '25,600 / 128 = 200 partitions, and 200 / 50 = 4 waves exactly.' } },

      { h: 'Jobs, stages and shuffles', md: `Spark organises work in a strict hierarchy, and you will see these exact words in the Spark UI.

1. An **application** is one SparkSession and its executors, from start to stop.
2. A **job** is triggered by each **action**: something that needs a result, such as count(), collect(), show() or a write. Code that only describes a computation (filter, select, groupBy) does not start a job. Lesson 2 covers this laziness in detail.
3. A job is split into **stages**. A stage is a run of steps that can each be done on one partition without looking at any other partition: read, parse, filter, compute a new column. Stages are separated by **shuffles**.
4. A stage is made of **tasks**, one per partition.

A **shuffle** happens when an operation needs rows that currently sit in different partitions to meet. Grouping claims by patient is the classic case: patient 1042's claims may be scattered over all 80 input partitions. To sum them, Spark must route every row for patient 1042 to the same place. It does this in two halves. At the end of the first stage, each task sorts its output by destination and writes **shuffle files** to the executor's local disk, one block per destination partition. The tasks of the next stage then fetch their block from every one of those files over the network.

The number of partitions after a DataFrame shuffle is set by **spark.sql.shuffle.partitions**, which defaults to **200**. With **Adaptive Query Execution** (on by default since Spark 3.2), Spark can merge small shuffle partitions at runtime, so 200 is a ceiling more than a promise.

Shuffles are expensive for three reasons that compound: data is written to disk, sent across the network, and read back, and the next stage cannot start until the previous stage has finished writing. When a Spark job is slow, the first question is almost always: how many shuffles does it have, and how much data does each move? Group-bys, joins, distinct, sorting and repartition() all shuffle. Filters, column expressions and reading files do not.`,
        check: { q: 'A job reads a table, filters it, groups by customer, then sorts the totals. How many stages would you expect (ignoring adaptive optimisations)?', options: ['1', '2', '3', '4'], answer: 2, why: 'Read and filter form stage 1. The group-by shuffles into stage 2. The global sort needs another shuffle (range partitioning), starting stage 3.' } },

      { h: 'Why Spark replaced MapReduce', md: `Before Spark, the standard way to process big data was **Hadoop MapReduce**, based on a 2004 Google paper by Jeffrey Dean and Sanjay Ghemawat. A MapReduce job has exactly one map phase and one reduce phase, and it writes its output to a distributed file system (HDFS), which stores three copies of every block by default. A pipeline with five group-bys becomes five separate jobs, each reading the previous job's output from disk and writing its own back.

That design is robust but slow for two kinds of work that became central to data science:

- **Iterative algorithms.** Logistic regression trained by gradient descent passes over the same data dozens of times. MapReduce re-reads it from disk on every pass.
- **Interactive analysis.** An analyst asking ten follow-up questions of the same table pays the full disk cost each time.

Spark's original paper (Zaharia and colleagues, NSDI 2012) introduced **Resilient Distributed Datasets** and made three changes:

1. **Keep data in memory when you can.** Intermediate results and explicitly cached datasets stay in executor memory between steps, spilling to disk only when memory runs out.
2. **Plan the whole pipeline as a DAG.** Spark sees all the steps before running any of them, chains narrow steps into one stage, and only writes to disk at shuffle boundaries.
3. **Recover by recomputation, not replication.** Spark records the **lineage** of every partition: the chain of steps that produced it from source files. If an executor dies, Spark reruns only the tasks needed to rebuild its partitions. A failed task is retried, by default up to 4 times, before the job is declared failed.

For iterative workloads the paper reported speedups of more than an order of magnitude over Hadoop. Today the gap matters less as a history lesson than as a mental model: Spark is fast when it can pipeline narrow steps in memory, and it slows down at exactly the places where it has to behave like MapReduce, the shuffles.`,
        check: { q: 'An executor holding 12 partitions of an intermediate result crashes. What does Spark do?', options: ['Restarts the whole application from the very first stage', 'Restores the partitions from replicas on other machines', 'Recomputes those partitions from lineage elsewhere', 'Skips the lost rows and logs a warning for you to read'], answer: 2, why: 'Spark keeps lineage, not copies. It reruns the tasks that produced the lost partitions, reading the source data again.' } },

      { h: 'Your first PySpark session', md: `Here is real PySpark you can run after pip install pyspark (it needs a Java runtime). It starts a local session, creates data, and shows the partition counts you have just learned to reason about.

~~~python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder
         .master("local[4]")            # 1 driver + 1 executor with 4 slots, all on this machine
         .appName("why-spark")
         .config("spark.sql.shuffle.partitions", "8")   # small data: 200 is far too many
         .getOrCreate())

print(spark.sparkContext.defaultParallelism)   # 4

df = spark.range(0, 10_000_000)                # a DataFrame with one column, id
print(df.rdd.getNumPartitions())               # 4: one per slot

agg = (df.withColumn("bucket", F.col("id") % 10)   # narrow: no data moves
         .groupBy("bucket")                         # wide: shuffle
         .count())
agg.show()                                     # the action: one job, two stages
~~~

While the session is open, the Spark UI runs at port 4040 on the driver machine. Open the Jobs tab after show(): you will see one job with two stages. The first stage has 4 tasks, one per input partition. The second has at most 8, from the shuffle partition setting (AQE may coalesce them further for such a small result).

On a real cluster, the only line that changes is the master, and on managed platforms you do not set it at all: the notebook is already attached to a cluster and the variable spark already exists.

Two habits to build from day one. First, develop on a sample in local mode and confirm the logic is right before you spend cluster money. Second, open the UI and look at the stage count, task count and shuffle sizes for every job that takes longer than you expected. Reading the UI is the core diagnostic skill of a Spark engineer, and it rests entirely on the vocabulary of this lesson.` },

      { h: 'When Spark is the wrong tool', md: `Spark has real costs. A cluster takes time to start, every job pays scheduling overhead, every shuffle pays for disk and network, and debugging a distributed program is harder than debugging a script. For small data those costs dominate.

A practical decision rule:

- **Data fits comfortably in one machine's memory** (say, under a few tens of gigabytes on a large machine): use pandas, Polars or DuckDB. A single process with no network hops will usually beat a cluster, often by a wide margin, and is far simpler to run.
- **Data does not fit, or the work is embarrassingly parallel over many files, or it is already in a data lake that Spark reads natively**: Spark is a strong choice.
- **You need sub-second answers to many small queries**: neither; that is the job of a database or a serving system.

Common mistakes of new Spark users follow from not knowing where the costs are:

- **Calling collect() on a large DataFrame.** It pulls every row into the driver's memory. The driver is one process, often with a few gigabytes; spark.driver.maxResultSize (1 GB by default) exists to stop you hurting yourself. Aggregate on the cluster, then collect the small answer.
- **Too few partitions.** 3 partitions on a 64-slot cluster leaves 61 slots idle.
- **Too many partitions.** 200 shuffle partitions for a 50 MB table creates 200 tiny tasks whose scheduling overhead exceeds their work.
- **Ignoring skew.** One giant partition makes one straggler task, and the stage waits for it.

None of this requires deep internals. It requires the habit of asking: how big is the data, how is it partitioned, and where does it shuffle?` },

      { h: 'Where Spark is used', md: `In **healthcare**, Spark is used to process claims, electronic health record extracts, lab results and device data at the scale of a whole insurer or hospital network. Typical work: building patient-level features from years of encounters, computing quality measures across millions of patients, de-identifying records before they reach analysts, and preparing training sets for risk models. These tasks are mostly large group-bys and joins on patient or encounter keys, which is exactly where the partition and shuffle reasoning of this lesson pays off.

In **business**, Spark processes clickstreams, transactions and logs: sessionising web events, computing customer lifetime value, joining orders with product and marketing data, and producing the daily tables that dashboards and ML models read. Many companies run their whole data platform as Spark jobs over files in cloud object storage (Amazon S3, Azure Data Lake Storage, Google Cloud Storage), a pattern you will meet as the lakehouse in level 3.

In **science and engineering**, Spark handles genomics variant data, telescope and sensor archives, and simulation outputs where the same computation must run over many terabytes of files.

The common thread is not the industry but the shape of the problem: too much data for one machine, work that can be split by rows, and a need to combine results by key. When you recognise that shape, you know Spark is a candidate, and you already know the three numbers that decide how well it will run: partitions, slots and shuffles.` },
    ],
    caseStudy: { title: 'Sizing a lab-results job for a hospital network', domain: 'medicine', md: `A regional hospital network wants, for each patient, the yearly average of every lab test they have had (HbA1c, creatinine, LDL and so on) over ten years. The raw extract is 4 TB of CSV files with 40 columns. The analytics team has a cluster of 20 executors with 8 cores each.

**Step 1: the scan.** 4 TB is 4 x 1,048,576 = 4,194,304 MB. With 128 MB splits that is 4,194,304 / 128 = **32,768 partitions**, so 32,768 tasks in the first stage. The cluster has 20 x 8 = **160 slots**, so the scan runs in ceil(32,768 / 160) = **205 waves**. If a task takes about 20 seconds to read and parse its 128 MB, the first stage alone takes roughly 205 x 20 = 4,100 seconds, about 68 minutes.

**Step 2: the shuffle.** The query groups by (patient_id, test_code, year). Rows for one patient are spread over thousands of input files, so this group-by shuffles. Spark's partial aggregation helps: each task first computes a running sum and count per key for the rows it holds, and only those partial results cross the network. With the default 200 shuffle partitions, each reducer would receive a large share; the team sets spark.sql.shuffle.partitions to 1,600 (10 per slot) so that reduce tasks stay a manageable size, and keeps AQE on to merge any that end up small.

**Step 3: the real fix.** The query needs only 4 of the 40 columns: patient_id, test_code, result_date and value. CSV cannot skip columns; every task reads and parses all 40. The team converts the extract once to Parquet (lesson 4), a columnar format where Spark reads only the columns a query uses. If the columns are of similar width, the scan now reads roughly 4 / 40 = 10 percent of the bytes it read before, and Parquet's compression shrinks that further. This is an estimate to verify in the Spark UI, where the stage page shows input bytes per task, not a promise.

**Step 4: the check.** Before running on the full 4 TB, they run the same code in local mode on one month of data, compare the averages for five patients against a hand calculation in pandas, and only then submit the full job.

The lesson for the team was that the biggest gain came from reasoning about bytes and partitions, not from buying more machines.` },
    mistakes: [
      'Treating Spark as a faster pandas for small data. Under a few tens of gigabytes, a single-machine tool is usually faster and simpler; reach for Spark when data or parallelism demands it.',
      'Calling collect() or toPandas() on a large result. It moves everything to the driver and can crash it. Aggregate or sample on the cluster first.',
      'Leaving spark.sql.shuffle.partitions at 200 for every job. Tiny jobs drown in task overhead and huge jobs get giant partitions. Size it to the data, and keep AQE on.',
      'Choosing partition counts without looking at slot counts. A partition count just above a multiple of the slot count adds an almost empty final wave.',
      'Blaming the cluster when one task is slow. A straggler usually means skewed data; check the task duration and input size distribution in the stage page of the Spark UI.',
    ],
    interview: [
      { q: 'What is the difference between the driver and an executor?', a: 'The driver runs the user program, builds the logical and physical plan, splits it into stages and tasks, schedules tasks and collects results. Executors are worker processes on cluster nodes that run tasks on partitions, cache data and write shuffle files. Losing an executor is recoverable through lineage; losing the driver ends the application.' },
      { q: 'How does Spark decide how many tasks a stage has?', a: 'One task per partition. For a file scan, partitions come from splitting files into chunks of up to spark.sql.files.maxPartitionBytes (128 MB by default), adjusted for small inputs. After a shuffle, the count comes from spark.sql.shuffle.partitions (200 by default) or the numPartitions argument, and AQE may coalesce them at runtime.' },
      { q: 'What causes a new stage?', a: 'A wide dependency, meaning a shuffle. Narrow operations such as filter, select and withColumn are pipelined in one stage because each output partition depends on one input partition. Operations that need rows from many partitions, such as groupBy, join, distinct, orderBy and repartition, end the stage and start a new one after the shuffle.' },
      { q: 'A stage has 400 tasks; 399 finish in 30 seconds and one takes 15 minutes. What is going on and what would you do?', a: 'A straggler, almost always caused by data skew: one key or one file holds far more data than the rest. I would confirm it in the Spark UI by comparing input or shuffle read size for that task. Fixes include enabling AQE skew join handling, salting the hot key, filtering out or handling the hot key separately, or fixing an upstream file layout problem such as one huge unsplittable file.' },
      { q: 'Why was Spark faster than Hadoop MapReduce for iterative machine learning?', a: 'MapReduce writes each job output to replicated distributed storage and re-reads it for the next pass. Spark plans the whole computation as a DAG, keeps intermediate and cached data in executor memory, and only materialises data at shuffle boundaries. It gets fault tolerance from lineage-based recomputation rather than from writing replicas after every step.' },
      { q: 'When would you not use Spark?', a: 'When the data fits in one machine, when latency must be sub-second for many small queries, or when the team cannot operate a cluster and the workload does not need one. In those cases pandas, Polars, DuckDB or a database are faster to run and easier to maintain.' },
    ],
    keyPoints: [
      'Spark splits data into partitions and runs one task per partition on executor cores, coordinated by the driver.',
      'Slots = executors x cores. Waves = ceil(partitions / slots). The last, partly empty wave and stragglers set the stage time.',
      'File scans split at about 128 MB per partition; DataFrame shuffles default to 200 partitions, adjusted by AQE.',
      'Each action starts a job; jobs split into stages at shuffles; stages are made of tasks.',
      'Shuffles write to disk and cross the network, so they are the first place to look when a job is slow.',
      'Lineage lets Spark recompute lost partitions instead of replicating data.',
      'For data that fits on one machine, single-machine tools are usually the better choice.',
    ],
    quiz: [
      { q: 'You have 6 executors with 4 cores each and a dataset with 12 partitions. What happens when you run a narrow transformation followed by count()?', options: ['12 tasks run in 1 wave, using half the slots', '24 tasks run, two for each of the partitions', '6 tasks run, one on each of the executors', '12 tasks run in 2 waves of 6 tasks each'], answer: 0, why: 'There are 24 slots and only 12 tasks (one per partition), so they run in one wave and 12 slots stay idle. More partitions would use the cluster better.' },
      { q: 'Which of these operations does NOT cause a shuffle?', options: ['groupBy("patient_id").count()', 'join on customer_id', 'filter(col("cost") > 100)', 'orderBy("date")'], answer: 2, why: 'A filter looks at each row on its own, so each output partition depends on exactly one input partition. The others need rows from many partitions to meet.' },
      { q: 'Why does growing a 10,240 MB input by one more 128 MB block, on a 16-slot cluster, make the scan about 20 percent slower?', options: ['Spark re-reads the whole file from the start for every new block', 'Partitions go from 80 to 81, so a sixth wave runs one full task', 'The number of shuffle partitions doubles when the input grows', 'The driver runs out of memory when it has to plan the new block'], answer: 1, why: 'ceil(10,368/128) = 81 partitions and ceil(81/16) = 6 waves instead of 5. The extra task is full-size, so the stage takes one more task duration: 180 s instead of 150 s. (One extra megabyte would also make 81 partitions, but that tiny task finishes almost at once.)' },
      { q: 'What starts a Spark job?', options: ['Creating a DataFrame from a CSV file', 'Calling filter() on a DataFrame', 'Calling an action, such as count()', 'Starting the SparkSession itself up'], answer: 2, why: 'Transformations only build a plan. An action needs a result, so the driver turns the plan into a job.' },
      { q: 'What does the cluster manager do?', options: ['Optimises each of the SQL queries', 'Allocates machines, starts executors', 'Schedules every single task in a stage', 'Stores the shuffle files between stages'], answer: 1, why: 'YARN, Kubernetes or the standalone manager provide resources and launch executors. Task scheduling is done by the driver.' },
      { q: 'A colleague calls collect() on a 300 GB DataFrame to compute a mean in Python. What is the best advice?', options: ['Increase the number of executors so that collect() finishes', 'Aggregate the mean on the cluster and collect one number', 'Use take(300) instead, which returns a fair random sample', 'Cache the DataFrame first so that collect() reads it faster'], answer: 1, why: 'collect() moves all rows to one driver process. An aggregation runs in parallel and returns a single row.' },
      { q: 'How does Spark mainly achieve fault tolerance for intermediate data?', options: ['Three replicas of every partition, as HDFS keeps them', 'Lineage: it recomputes lost partitions from inputs', 'Writing the output of every single stage to HDFS first', 'Checkpointing after every single transformation runs'], answer: 1, why: 'Spark records how each partition was built and reruns the needed tasks if it is lost. Replication is used by storage systems such as HDFS, not by Spark for each step.' },
    ],
    practice: {
      type: 'code',
      prompt: `PySpark does not run in the browser, so this exercise is a pure-Python model of how Spark schedules a stage. No Spark API is needed.

1. Write **plan_stage(input_mb, executors, cores_per_executor, partition_mb=128)** that returns a dict with keys **partitions**, **slots** and **waves**, using the formulas from the lesson (partitions = input divided by split size, rounded up; slots = executors x cores; waves = partitions divided by slots, rounded up).

2. Write **stage_seconds(task_seconds, slots)**. It receives a list of task durations in the order the driver hands them out and the number of slots. Each task starts on whichever slot becomes free first. Return the time at which the last task finishes. Hint: keep a list of the times at which each slot becomes free, or use heapq.

The starter's naive versions round down and assume perfectly even work. The tests include an 81-partition case and a straggler, where those assumptions break.`,
      starter: `import math

def plan_stage(input_mb, executors, cores_per_executor, partition_mb=128):
    partitions = input_mb // partition_mb
    slots = executors * cores_per_executor
    waves = partitions // slots
    return {'partitions': partitions, 'slots': slots, 'waves': waves}

def stage_seconds(task_seconds, slots):
    # naive: total work divided evenly over the slots
    return sum(task_seconds) / slots
`,
      tests: `p = plan_stage(10240, 4, 4)
assert p == {'partitions': 80, 'slots': 16, 'waves': 5}, p
p = plan_stage(10241, 4, 4)
assert p['partitions'] == 81 and p['waves'] == 6, p
assert plan_stage(4194304, 20, 8) == {'partitions': 32768, 'slots': 160, 'waves': 205}
assert plan_stage(1000, 2, 4, partition_mb=256)['partitions'] == 4
assert stage_seconds([30] * 80, 16) == 150
assert stage_seconds([30] * 81, 16) == 180, 'the 81st task needs its own wave'
assert stage_seconds([10] * 15 + [100], 16) == 100, 'a straggler holds the stage open'
assert stage_seconds([5, 5, 5, 5, 5], 2) == 15
assert stage_seconds([10, 10, 10], 8) == 10
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Spark: The Definitive Guide', by: 'Bill Chambers and Matei Zaharia (O\'Reilly, 2018)', note: 'Part I and the chapters on how Spark runs on a cluster cover drivers, executors, stages and tasks in depth.' },
      { title: 'Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster Computing', by: 'Matei Zaharia et al., NSDI 2012', note: 'The paper that introduced Spark\'s core abstraction, lineage and in-memory reuse.' },
      { title: 'MapReduce: Simplified Data Processing on Large Clusters', by: 'Jeffrey Dean and Sanjay Ghemawat, OSDI 2004', note: 'The model Spark generalised. Short and readable.' },
      { title: 'Apache Spark documentation: Cluster Mode Overview and Tuning Spark', by: 'The Apache Spark project', note: 'The official description of the driver, executors and cluster managers, and the parallelism guidance.' },
    ],
  },

  'sp-1-2': {
    minutes: 50,
    objectives: [
      'Define an RDD and explain what lineage buys you',
      'Tell transformations from actions and predict when Spark actually runs work',
      'Trace a word count through partitions and a shuffle by hand, counting the records that move',
      'Classify dependencies as narrow or wide and find the stage boundaries in a pipeline',
      'Compute per-key averages correctly with reduceByKey and explain when map-side combining helps',
    ],
    prerequisites: ['sp-1-1'],
    visual: 'lazy', visualAt: 1,
    sections: [
      { h: 'What an RDD is', md: `An **RDD**, a Resilient Distributed Dataset, is Spark's original and lowest-level abstraction: an immutable collection of records split into partitions spread across the cluster. Each word in the name carries meaning.

- **Distributed**: the records live in partitions on many executors, and work on them runs in parallel.
- **Dataset**: it is just a collection of records. Records can be any Python objects: strings, tuples, dicts. Spark knows nothing about their structure.
- **Resilient**: if a partition is lost, Spark can rebuild it, because it remembers how the partition was made.

Formally, the RDD paper describes every RDD through five properties. You will not implement them, but they explain everything Spark does with RDDs:

1. a list of **partitions**;
2. a **function to compute** each partition from its parent's partitions;
3. a list of **dependencies** on parent RDDs;
4. optionally, a **partitioner** saying which key goes to which partition (for key-value RDDs);
5. optionally, **preferred locations** for each partition, such as the machines that store the underlying file block.

Properties 2 and 3 together are the **lineage**. An RDD is not a pile of data so much as a recipe: start from these file blocks, apply this function, then this one. Because RDDs are immutable, the recipe always produces the same result, so recomputing a lost partition is safe.

Why learn RDDs when new code uses DataFrames? Three reasons. DataFrames are executed as RDDs underneath, so the RDD model is how Spark actually thinks. RDD vocabulary (narrow, wide, lineage, shuffle) is the vocabulary of the Spark UI and of every performance conversation. And RDD questions are standard in interviews, and RDD code is common in older pipelines you may inherit.` },

      { h: 'Transformations and actions', md: `Every RDD operation is one of two kinds.

- A **transformation** returns a new RDD: map, filter, flatMap, mapValues, reduceByKey, groupByKey, join, distinct, union. Transformations are **lazy**. Calling one does no work on the data; it only adds a step to the lineage and returns immediately.
- An **action** returns a value to the driver or writes to storage: collect, count, take, first, reduce, saveAsTextFile. An action makes the driver look at the lineage, build a plan, and run a job.

~~~python
rdd = sc.textFile("s3://logs/2025-06/*.gz")              # nothing read yet
errors = rdd.filter(lambda line: "ERROR" in line)          # nothing run yet
codes = errors.map(lambda line: line.split()[3])           # still nothing
codes.take(5)                                              # job 1 runs now
codes.count()                                              # job 2 runs the whole lineage again
~~~

Two things follow from laziness. The good one: Spark sees the whole chain before it runs anything, so it can **pipeline** filter and map into a single pass over each partition, with no intermediate collection in memory. It can even stop early: take(5) only computes as many partitions as it needs to find 5 rows.

The surprising one: **every action reruns the lineage from the source**. In the snippet, count() reads all the log files again, because nothing was kept from the take(). If you will use an RDD in several actions, tell Spark to keep it:

~~~python
codes.cache()        # mark for caching (lazy too); RDD cache() is memory-only
codes.count()        # computes and stores the partitions in executor memory
codes.distinct().count()   # reuses the cached partitions
codes.unpersist()    # free the memory when done
~~~

If cached partitions do not fit in memory, the memory-only level simply drops some, and Spark recomputes those from lineage when needed. persist() with a level such as MEMORY_AND_DISK spills them instead.`,
        check: { q: 'You run x = rdd.map(f).filter(g) and then x.count() twice without caching. How many times is f applied to each record?', options: ['0', '1', '2', 'It depends on the number of partitions'], answer: 2, why: 'Building x runs nothing. Each count() is a separate job that recomputes the lineage, so f runs once per record per action: twice.' } },

      { h: 'Word count by hand', md: `Word count is the hello world of Spark because it contains every idea in this lesson in four lines.

~~~python
lines = sc.parallelize(["spark is fast", "spark is lazy", "lazy is good"], 2)
counts = (lines.flatMap(lambda line: line.split())
               .map(lambda w: (w, 1))
               .reduceByKey(lambda a, b: a + b))
counts.collect()
~~~

parallelize slices the list into contiguous chunks: with 3 lines and 2 slices, Spark cuts at positions 3 × 1/2 = 1.5, rounded down to 1, so partition 0 (P0) gets the first line and partition 1 (P1) gets the other two. (You can check with lines.glom().collect().) Now trace it.

**flatMap** turns each line into many words (map would turn each line into one list; flatMap flattens):

- P0: spark, is, fast (3 words)
- P1: spark, is, lazy, lazy, is, good (6 words)

**map** makes pairs: P0 holds (spark,1), (is,1), (fast,1); P1 holds (spark,1), (is,1), (lazy,1), (lazy,1), (is,1), (good,1).

**reduceByKey** is where the shuffle happens, in two halves.

*Map side.* Before anything leaves an executor, each task combines values for the same key within its own partition with the function you passed. P0 has no repeated words, so it stays at 3 records. P1 becomes (spark,1), (is,2), (lazy,2), (good,1): 4 records instead of 6.

*Shuffle.* The 3 + 4 = 7 records are routed by a hash of the key, so all records for a given word land in the same output partition.

*Reduce side.* Each output partition combines what it received: is gets (is,1) from P0 and (is,2) from P1, giving 3; spark gets 1 + 1 = 2.

The result is spark 2, is 3, fast 1, lazy 2, good 1. Nothing at all ran until collect().

Count what crossed the network: 7 records. Had we used groupByKey and then summed, all 9 pairs would have been shuffled. On three lines that is trivia; on a billion lines it is the difference between a job that finishes and one that spills to disk for an hour.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><rect x="10" y="20" width="370" height="260" rx="10" fill="var(--fig-soft)" stroke-dasharray="5 4"/><text x="20" y="40" fill="currentColor" stroke="none">Stage 1 (narrow steps, pipelined)</text><rect x="440" y="20" width="190" height="260" rx="10" fill="var(--fig-soft)" stroke-dasharray="5 4"/><text x="450" y="40" fill="currentColor" stroke="none">Stage 2</text><text x="60" y="65" text-anchor="middle" fill="currentColor" stroke="none">lines</text><text x="170" y="65" text-anchor="middle" fill="currentColor" stroke="none">flatMap + map</text><text x="310" y="65" text-anchor="middle" fill="currentColor" stroke="none">map-side combine</text><text x="535" y="65" text-anchor="middle" fill="currentColor" stroke="none">reduce side</text><rect x="20" y="80" width="80" height="70" rx="5"/><text x="60" y="110" text-anchor="middle" fill="currentColor" stroke="none">P0</text><text x="60" y="128" text-anchor="middle" fill="currentColor" stroke="none">1 line</text><rect x="20" y="180" width="80" height="70" rx="5"/><text x="60" y="210" text-anchor="middle" fill="currentColor" stroke="none">P1</text><text x="60" y="228" text-anchor="middle" fill="currentColor" stroke="none">2 lines</text><rect x="125" y="80" width="90" height="70" rx="5"/><text x="170" y="120" text-anchor="middle" fill="currentColor" stroke="none">3 pairs</text><rect x="125" y="180" width="90" height="70" rx="5"/><text x="170" y="220" text-anchor="middle" fill="currentColor" stroke="none">6 pairs</text><rect x="245" y="80" width="125" height="70" rx="5" fill="var(--fig-accent)"/><text x="307" y="110" text-anchor="middle" fill="#fff" stroke="none">3 records</text><text x="307" y="128" text-anchor="middle" fill="#fff" stroke="none">spark1 is1 fast1</text><rect x="245" y="180" width="125" height="70" rx="5" fill="var(--fig-accent)"/><text x="307" y="210" text-anchor="middle" fill="#fff" stroke="none">4 records</text><text x="307" y="228" text-anchor="middle" fill="#fff" stroke="none">spark1 is2 lazy2 good1</text><line x1="100" y1="115" x2="123" y2="115" marker-end="url(#a2)"/><line x1="100" y1="215" x2="123" y2="215" marker-end="url(#a2)"/><line x1="215" y1="115" x2="243" y2="115" marker-end="url(#a2)"/><line x1="215" y1="215" x2="243" y2="215" marker-end="url(#a2)"/><rect x="465" y="80" width="140" height="70" rx="5" fill="var(--fig-accent-2)"/><text x="535" y="120" text-anchor="middle" fill="currentColor" stroke="none">keys hashed here</text><rect x="465" y="180" width="140" height="70" rx="5" fill="var(--fig-accent-2)"/><text x="535" y="220" text-anchor="middle" fill="currentColor" stroke="none">other keys</text><line x1="370" y1="110" x2="463" y2="110" marker-end="url(#a2)"/><line x1="370" y1="125" x2="463" y2="200" marker-end="url(#a2)"/><line x1="370" y1="205" x2="463" y2="130" marker-end="url(#a2)"/><line x1="370" y1="220" x2="463" y2="220" marker-end="url(#a2)"/><text x="410" y="275" text-anchor="middle" fill="currentColor" stroke="none">shuffle: 7 records</text></svg>`, caption: 'Word count on two partitions. flatMap, map and the map-side combine run in one stage per partition. Only the 7 combined records cross the shuffle into stage 2, instead of all 9 pairs.' } },

      { h: 'Narrow and wide dependencies', md: `The stage boundaries in the figure are not arbitrary. They come from the type of dependency between each RDD and its parent.

- A **narrow dependency**: each partition of the child depends on at most one partition of the parent (or a small fixed set, as in union). map, filter, flatMap, mapValues and mapPartitions are narrow. Spark can run a chain of narrow steps on one partition in one task, record by record, without waiting for anything else.
- A **wide dependency** (also called a shuffle dependency): a child partition needs data from many, potentially all, parent partitions. reduceByKey, groupByKey, distinct, join (unless both sides are already partitioned the same way), sortByKey and repartition are wide.

Spark's scheduler walks the lineage backwards from the action and cuts it at every wide dependency. Each piece is a **stage**. Within a stage, tasks are independent and run in parallel; between stages there is a barrier, because a reduce-side task cannot start until every map-side task has written its shuffle output.

Narrow and wide also differ in failure recovery. If a task in a narrow chain fails, Spark recomputes one parent partition. If a partition after a shuffle is lost and the shuffle files are gone too, rebuilding it may need many parent partitions, potentially a whole earlier stage. This is one reason Spark keeps shuffle files on executor disks after a stage finishes: they let it recover without rerunning the map side.

A useful habit is to annotate your pipelines as you read them: N, N, N, W, N, W. Each W is a stage boundary, a write to disk and a network transfer. Count the Ws before worrying about anything else.

One subtle point: mapValues preserves the partitioner, but map does not. After reduceByKey, Spark knows which partition each key lives in. If you then call map, Spark must assume you may have changed the keys and forgets that knowledge, so a later join or reduceByKey on the same keys shuffles again. If you only change values, use mapValues and the knowledge is kept.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><text x="160" y="30" text-anchor="middle" fill="currentColor" stroke="none">Narrow: map, filter</text><text x="480" y="30" text-anchor="middle" fill="currentColor" stroke="none">Wide: reduceByKey, join</text><text x="70" y="55" text-anchor="middle" fill="currentColor" stroke="none">parent</text><text x="250" y="55" text-anchor="middle" fill="currentColor" stroke="none">child</text><text x="390" y="55" text-anchor="middle" fill="currentColor" stroke="none">parent</text><text x="570" y="55" text-anchor="middle" fill="currentColor" stroke="none">child</text><g fill="var(--fig-soft)"><rect x="30" y="70" width="80" height="45" rx="5"/><rect x="30" y="140" width="80" height="45" rx="5"/><rect x="30" y="210" width="80" height="45" rx="5"/><rect x="350" y="70" width="80" height="45" rx="5"/><rect x="350" y="140" width="80" height="45" rx="5"/><rect x="350" y="210" width="80" height="45" rx="5"/></g><g fill="var(--fig-accent)"><rect x="210" y="70" width="80" height="45" rx="5"/><rect x="210" y="140" width="80" height="45" rx="5"/><rect x="210" y="210" width="80" height="45" rx="5"/><rect x="530" y="95" width="80" height="45" rx="5"/><rect x="530" y="185" width="80" height="45" rx="5"/></g><line x1="110" y1="92" x2="208" y2="92" marker-end="url(#a3)"/><line x1="110" y1="162" x2="208" y2="162" marker-end="url(#a3)"/><line x1="110" y1="232" x2="208" y2="232" marker-end="url(#a3)"/><line x1="430" y1="92" x2="528" y2="112" marker-end="url(#a3)"/><line x1="430" y1="98" x2="528" y2="200" marker-end="url(#a3)"/><line x1="430" y1="160" x2="528" y2="120" marker-end="url(#a3)"/><line x1="430" y1="165" x2="528" y2="205" marker-end="url(#a3)"/><line x1="430" y1="228" x2="528" y2="128" marker-end="url(#a3)"/><line x1="430" y1="235" x2="528" y2="212" marker-end="url(#a3)"/><text x="160" y="285" text-anchor="middle" fill="currentColor" stroke="none">one parent per child: same stage</text><text x="480" y="285" text-anchor="middle" fill="currentColor" stroke="none">many parents per child: shuffle, new stage</text></svg>`, caption: 'Narrow dependencies map partitions one to one and are pipelined inside a stage. Wide dependencies need every parent partition to send part of its data to every child partition, which forces a shuffle and a stage boundary.' },
        check: { q: 'Which pipeline needs exactly two stages?', options: ['textFile, map, filter, count', 'textFile, map, reduceByKey, collect', 'textFile, reduceByKey, map, reduceByKey with different keys, collect', 'parallelize, filter, take'], answer: 1, why: 'reduceByKey is the only wide step, so the lineage is cut once. Option 3 has two wide steps and needs three stages; options 1 and 4 have none and run in one stage.' } },

      { h: 'reduceByKey versus groupByKey, with real numbers', md: `Both of these compute total spend per customer:

~~~python
spend.reduceByKey(lambda a, b: a + b)          # combines before the shuffle
spend.groupByKey().mapValues(sum)              # ships every value, then sums
~~~

reduceByKey does a **map-side combine**: each task merges values that share a key inside its partition, so at most one record per distinct key per partition crosses the network. groupByKey ships every single record and builds, on the reduce side, a full list of values per key in memory. For a hot key with millions of values that list can exceed an executor's memory.

How much does the combine save? It depends entirely on how often keys repeat **within a partition**. Write it down: if a partition holds n records spread uniformly over K possible keys, the expected number of distinct keys in that partition is

K x (1 - (1 - 1/K)^n), which is close to K x (1 - e^(-n/K)) when K is large.

Here K is the number of possible keys, n the number of records in the partition, and e is about 2.718. The combined partition sends that many records instead of n.

Two concrete cases, each with 1 billion events in 400 partitions, so n = 2.5 million per partition:

- **Revenue per country, K = 200.** Every partition contains every country, so each sends at most 200 records: 400 x 200 = **80,000** records shuffled instead of 1,000,000,000. The combine removes over 99.99 percent of the traffic.
- **Events per user, K = 10 million users.** n / K = 0.25, and 1 - e^(-0.25) is about 0.221, so each partition holds about 2.21 million distinct users and sends that many records: about **885 million** in total. The combine saves only about 11.5 percent.

So reduceByKey is never worse than groupByKey for an associative aggregation and is sometimes dramatically better, but it is not magic. When keys rarely repeat within a partition, the shuffle stays big, and the real fix is to shuffle less data per record (fewer columns, smaller types) or to aggregate at a coarser key first.

The function you pass to reduceByKey must be **associative and commutative**, because Spark applies it in an unpredictable order, inside partitions first and across partitions later. Sum, max, min and set union qualify. Subtraction and naive averaging do not.`,
        check: { q: 'You count events per user where each user appears once or twice in the entire dataset. How much will reduceByKey reduce the shuffle compared with groupByKey?', options: ['By more than 99 percent', 'By about half, always', 'Very little, because keys rarely repeat inside a partition', 'Not at all, because both skip the shuffle'], answer: 2, why: 'Map-side combining only merges repeated keys within a partition. If nearly every key is unique per partition, almost every record still crosses the shuffle.' } },

      { h: 'Averages per key: the (sum, count) pattern', md: `Averaging is the classic place where the associativity rule bites. Say patient A has three lab values, two in partition 0 and one in partition 1:

- P0: 100, 120, so the partition mean is 110
- P1: 140, so the partition mean is 140

The mean of the partition means is (110 + 140) / 2 = **125**. The true mean is (100 + 120 + 140) / 3 = 360 / 3 = **120**. The mean of means is wrong whenever groups have different sizes, and in Spark you never control how records are split.

The fix is to aggregate quantities that **are** associative, the sum and the count, and divide only at the end:

~~~python
labs = sc.parallelize([("A", 100), ("A", 120), ("B", 7), ("A", 140)], 2)

means = (labs.mapValues(lambda v: (v, 1))                         # value -> (sum, count)
             .reduceByKey(lambda x, y: (x[0] + y[0], x[1] + y[1]))  # add sums and counts
             .mapValues(lambda s: s[0] / s[1]))                     # divide once, at the end
means.collect()     # [('A', 120.0), ('B', 7.0)] (order may vary)
~~~

Check it by hand: A starts as (100,1), (120,1) in P0 and (140,1) in P1. The map-side combine in P0 gives (220,2). The reduce side adds (220,2) and (140,1) to get (360,3), and 360 / 3 = 120. Correct, regardless of how records were split.

The same idea gives you variance (keep the sum, sum of squares and count), min and max together, or top-k per key. In general, design a small **accumulator** value that can be merged in any order, combine it with reduceByKey (or aggregateByKey when the accumulator type differs from the value type), and finish with mapValues.

This pattern is not only an RDD trick. DataFrame aggregations such as avg() are executed in exactly this way, as a partial aggregate on the map side and a final aggregate on the reduce side, and you will see those two steps in a DataFrame query plan in the next lesson.`,
        check: { q: 'Partition 0 holds values 2 and 4 for key k; partition 1 holds 9. Which per-partition accumulators let Spark compute the correct mean?', options: ['(3) and (9), then average them', '(6, 2) and (9, 1), then (15, 3) and 15/3 = 5', '(4) and (9), then take the max', '(2, 4) and (9), then sort'], answer: 1, why: 'Sums and counts merge correctly in any order: (6+9)/(2+1) = 5. Averaging the partition means gives (3+9)/2 = 6, which is wrong.' } },

      { h: 'Closures, the driver, and other traps', md: `RDD code looks like ordinary Python, which hides the fact that it runs in many processes on many machines. Three traps catch nearly everyone.

**Closures are copied, not shared.** The lambda you pass to map is serialised (pickled, in PySpark) together with any variables it references, and a copy is shipped to each executor. This code is wrong:

~~~python
bad_rows = 0
def check(line):
    global bad_rows
    if len(line.split(",")) != 12:
        bad_rows += 1          # increments a copy inside an executor's Python worker
    return line
rdd.map(check).count()
print(bad_rows)                # 0 on a cluster: the driver's variable never changed
~~~

Use an **accumulator** (sc.accumulator(0)) for counters, or better, compute the number with a filter and count. And keep big lookup tables out of closures: wrap them in sc.broadcast(table) so each executor receives them once instead of once per task.

**collect() brings everything to one place.** collect, and toPandas on DataFrames, pull the whole dataset into the driver. Use take(n) to look at a sample, and aggregate before collecting.

**Python RDDs pay a translation tax.** Spark's executors run on the JVM. For PySpark RDD operations, each executor starts Python worker processes and every record is serialised from the JVM to Python and back. DataFrame operations written with built-in functions stay inside the JVM and are optimised by Catalyst, which is the main reason new code uses DataFrames. Reach for RDDs when the data really is unstructured, or when you need control (custom partitioning, mapPartitions with expensive per-partition setup such as opening a connection or loading a model) that the DataFrame API does not give you.

In industry, RDD code mostly lives in two places: older pipelines from the Spark 1.x era, and low-level jobs that process raw text, binary records or nested objects before they are turned into tables. Both are worth being able to read fluently, and both are easier to reason about once you can trace partitions and shuffles by hand.` },
    ],
    caseStudy: { title: 'Daily revenue per store at a grocery chain', domain: 'business', md: `A grocery chain with 1,200 stores receives a nightly drop of point-of-sale line items: about 300 million lines per day, each a text record with store_id, product_id, quantity and price. A ten-year-old pipeline written with RDDs computes revenue per store per day, and the nightly run has crept from 40 minutes to over two hours.

The data team reads the code and annotates each step N or W. The core of it is:

~~~python
lines = sc.textFile("s3://pos/2025-06-14/*.csv")
pairs = lines.map(parse).map(lambda r: (r.store_id, r.qty * r.price))
by_store = pairs.groupByKey().mapValues(sum)          # W
ranked = by_store.map(lambda kv: (kv[0], kv[1]))       # N, drops the partitioner
joined = ranked.join(stores)                           # W again
~~~

**Finding 1: groupByKey on a low-cardinality key.** The input has 2,400 partitions of about 125,000 lines each, and only 1,200 possible stores. Every partition therefore contains at most 1,200 distinct stores, usually all of them. With groupByKey, all 300 million pairs are shuffled. With reduceByKey, at most 2,400 x 1,200 = 2.88 million records are shuffled, about 1 percent of the original. Worse, groupByKey built a list of up to a million values for the biggest stores on the reduce side, which explained the executor memory spills in the Spark UI.

**Finding 2: a needless second shuffle.** The map after the aggregation does not change keys, but map tells Spark nothing about that, so the partitioner is dropped and the join with the stores table shuffles the aggregated data again. Replacing it with mapValues, or partitioning the small stores table the same way, removes that stage. Since the stores table is tiny (1,200 rows), the team goes further and broadcasts it to every executor, so the join becomes a narrow map.

**Finding 3: rerunning the source.** The job called count() on pairs for a log message and then ran the aggregation, so the whole 300 million-line parse ran twice. The count is moved after the aggregation, where it is free.

After the changes the job has one shuffle instead of three, and the shuffled volume is roughly 1 percent of what it was. The team then ports the job to the DataFrame API, where Catalyst does the partial aggregation automatically, which is the subject of the next lesson.` },
    mistakes: [
      'Using groupByKey followed by sum, count or max. Use reduceByKey or aggregateByKey so values are combined before the shuffle and no per-key list is built in memory.',
      'Averaging partial averages. Carry (sum, count) through the aggregation and divide once at the end.',
      'Forgetting that every action recomputes the lineage. cache() or persist() an RDD you will use in several actions, and unpersist() it afterwards.',
      'Mutating driver variables inside map or foreach. Each executor gets its own copy. Use accumulators for counters and broadcast variables for lookup tables.',
      'Using map when only values change after a reduceByKey. map drops the partitioner and can cause an extra shuffle in a later join; mapValues keeps it.',
      'Calling collect() to inspect data. Use take(5) or a sample; collect pulls the full dataset into the driver.',
    ],
    interview: [
      { q: 'What is lineage and why does Spark use it instead of replication?', a: 'Lineage is the graph of transformations that produced each RDD from its sources. Because RDDs are immutable and transformations deterministic, Spark can rebuild any lost partition by rerunning the steps that produced it, on only the affected partitions. That avoids the cost of writing replicas of every intermediate result, which is what made MapReduce slow for multi-step jobs.' },
      { q: 'Explain the difference between a transformation and an action. Why are transformations lazy?', a: 'A transformation returns a new RDD and only extends the plan; an action returns a value to the driver or writes output and triggers a job. Laziness lets Spark see the whole pipeline first, pipeline narrow steps into one pass per partition, avoid materialising intermediates, and compute only what an action like take(n) actually needs.' },
      { q: 'Why is reduceByKey usually preferred over groupByKey?', a: 'reduceByKey combines values per key within each partition before the shuffle, so at most one record per key per partition is sent, and the reduce side never holds a full list of values. groupByKey sends every record and builds the full list per key, which can be huge for hot keys. The benefit of reduceByKey shrinks when keys rarely repeat within a partition, but it is never worse.' },
      { q: 'What is the difference between narrow and wide dependencies? Give examples.', a: 'In a narrow dependency each child partition depends on at most one parent partition, for example map, filter or flatMap, so steps are pipelined in one stage. In a wide dependency a child partition needs data from many parent partitions, for example reduceByKey, groupByKey, distinct or a join of differently partitioned inputs, which requires a shuffle and creates a stage boundary.' },
      { q: 'How would you compute the mean value per key with RDDs?', a: 'Map each value to (value, 1), reduceByKey by adding the two components, then mapValues to divide sum by count. This works because sums and counts are associative and commutative. Averaging per-partition averages would give the wrong answer when partitions hold different numbers of records for a key.' },
      { q: 'Why might a counter incremented inside rdd.foreach stay at zero on the driver?', a: 'The function is serialised and sent to executors with a copy of the variable; increments happen on those copies and are never sent back. Use an accumulator, which executors add to and the driver reads after the action, or compute the count with filter and count.' },
    ],
    keyPoints: [
      'An RDD is immutable, partitioned data plus lineage: the recipe for recomputing any partition.',
      'Transformations are lazy and only extend the plan; actions trigger jobs, and each action reruns the lineage unless you cache.',
      'Narrow dependencies are pipelined inside a stage; wide dependencies cause a shuffle and a new stage.',
      'reduceByKey combines values inside each partition before the shuffle; how much it saves depends on how often keys repeat per partition.',
      'Functions passed to reduceByKey must be associative and commutative; compute means from (sum, count).',
      'Closures are copied to executors: use accumulators and broadcast variables, never driver globals.',
      'New code should prefer DataFrames, but RDD reasoning explains how all Spark jobs execute.',
    ],
    quiz: [
      { q: 'Which line actually reads data from storage?', options: ['rdd = sc.textFile(path)', 'words = rdd.flatMap(str.split)', 'pairs = words.map(lambda w: (w, 1))', 'pairs.count()'], answer: 3, why: 'Only an action starts a job. textFile, flatMap and map just extend the lineage.' },
      { q: 'You need the maximum reading per sensor. Which is the best choice?', options: ['groupByKey().mapValues(max)', 'reduceByKey(max)', 'collect() then compute in Python', 'map(max)'], answer: 1, why: 'max is associative and commutative, so reduceByKey can combine inside each partition before shuffling one value per sensor per partition.' },
      { q: 'Partitions hold key k with values [10, 20] and [60]. A colleague computes the mean with reduceByKey(lambda a, b: (a + b) / 2) on the raw values. What do they get, compared with the true mean?', options: ['They get 30, the true mean', 'They get 37.5 in this order, while the true mean is 30', 'They get 15', 'Spark raises an error'], answer: 1, why: 'Within P0: (10+20)/2 = 15. Across partitions: (15+60)/2 = 37.5. The true mean is 90/3 = 30. The function is not associative, so the answer depends on the split.' },
      { q: 'Why does rdd.map(f).filter(g).count() run as a single stage?', options: ['Because count is lazy', 'Because map and filter are narrow and are pipelined per partition', 'Because the data is cached', 'Because the driver runs it alone'], answer: 1, why: 'No step needs data from another partition, so there is no shuffle and no stage boundary.' },
      { q: 'After pairs.reduceByKey(add), which next step avoids an extra shuffle before joining on the same key?', options: ['map(lambda kv: (kv[0], kv[1] * 2))', 'mapValues(lambda v: v * 2)', 'repartition(100)', 'sortByKey()'], answer: 1, why: 'mapValues cannot change keys, so Spark keeps the partitioner. map might change keys, so Spark drops it, and repartition and sortByKey shuffle by design.' },
      { q: 'You call cache() on an RDD and then nothing else. What has happened?', options: ['The RDD is now in memory', 'Nothing yet; it will be stored when the first action computes it', 'It was written to disk', 'An error, because cache needs an argument'], answer: 1, why: 'cache() is lazy, like a transformation. Partitions are stored as they are computed by the first action.' },
      { q: 'With 1,000 partitions and 50 distinct keys, what is the most records reduceByKey can shuffle?', options: ['50', '1,000', '50,000', 'Every record in the dataset'], answer: 2, why: 'After the map-side combine each partition holds at most one record per key: 1,000 x 50 = 50,000.' },
    ],
    practice: {
      type: 'code',
      prompt: `PySpark does not run in the browser. This exercise uses **MINI_SPARK**, a small pure-Python engine that is already loaded as **sc**. It has PySpark's method names (parallelize, map, filter, flatMap, mapValues, reduceByKey, groupByKey, collect, count, take) and keeps real partitions. It also keeps two counters you can inspect: **sc.jobs** (actions run) and **sc.shuffle_records** (records that crossed a shuffle). sc.reset_metrics() sets both to zero.

1. Write **word_count_rdd(lines)**. Build an RDD from the list of lines, lower-case and split each line into words, and count each word with flatMap, map and reduceByKey. **Return the RDD itself**, without calling any action: the tests check that no job ran.

2. The starter's **mean_by_key(rdd)** gives correct means but uses groupByKey, so every record is shuffled. Rewrite it with the (sum, count) pattern so that at most one record per key per partition crosses the shuffle. Return a dict {key: mean}.`,
      setup: MINI_SPARK,
      starter: `def word_count_rdd(lines):
    rdd = sc.parallelize(lines)
    # build the pipeline: flatMap -> map -> reduceByKey. Do not call an action here.
    return rdd

def mean_by_key(rdd):
    # correct, but shuffles every record. Rewrite with (sum, count) and reduceByKey.
    grouped = rdd.groupByKey().mapValues(lambda vs: sum(vs) / len(vs))
    return dict(grouped.collect())
`,
      tests: `sc.reset_metrics()
r = word_count_rdd(['Spark is fast', 'spark is LAZY', 'Fast is good'])
assert isinstance(r, RDD), 'return the RDD, not a result'
assert sc.jobs == 0, 'no action should run inside word_count_rdd'
assert dict(r.collect()) == {'spark': 2, 'is': 3, 'fast': 2, 'lazy': 1, 'good': 1}, dict(r.collect())
import random
random.seed(7)
pairs = [(random.choice(['p1', 'p2', 'p3', 'p4', 'p5']), random.randint(50, 150)) for _ in range(1000)]
rdd = sc.parallelize(pairs, 4)
expected = {}
for k, v in pairs:
    expected.setdefault(k, []).append(v)
sc.reset_metrics()
m = mean_by_key(rdd)
assert set(m) == set(expected)
for k in expected:
    assert abs(m[k] - sum(expected[k]) / len(expected[k])) < 1e-9, (k, m[k])
assert sc.shuffle_records <= 20, f'shuffled {sc.shuffle_records} records: combine before the shuffle'
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster Computing', by: 'Matei Zaharia et al., NSDI 2012', note: 'Sections on the RDD interface and narrow versus wide dependencies are the source of this lesson\'s model.' },
      { title: 'Learning Spark, 2nd Edition', by: 'Jules S. Damji, Brooke Wenig, Tathagata Das and Denny Lee (O\'Reilly, 2020)', note: 'Explains how the RDD model underlies the DataFrame API in Spark 3.' },
      { title: 'High Performance Spark', by: 'Holden Karau and Rachel Warren (O\'Reilly, 2017)', note: 'The chapter on key-value data covers reduceByKey, aggregateByKey, partitioners and shuffle costs in depth.' },
      { title: 'Apache Spark documentation: RDD Programming Guide', by: 'The Apache Spark project', note: 'Official reference for transformations, actions, persistence levels, accumulators and broadcast variables.' },
    ],
  },

  'sp-1-3': {
    minutes: 50,
    objectives: [
      'Explain what a schema gives Spark that an RDD of Python objects does not',
      'Write the same query with the DataFrame API and with Spark SQL, and predict its result on a small table by hand',
      'Describe the four phases of the Catalyst optimiser and name the main rewrite rules',
      'Read a physical plan from explain() and find the scan, pushed filters, partial aggregate and exchange',
      'Choose built-in functions over Python UDFs and explain the cost difference',
    ],
    prerequisites: ['sp-1-2'],
    visual: 'catalyst', visualAt: 3,
    sections: [
      { h: 'Why structure changes everything', md: `In the last lesson you wrote lambda functions and Spark ran them. Spark had no idea what those functions did. A lambda that keeps rows where cost is over 100 is, to Spark, an opaque piece of Python bytecode: it cannot move it, merge it with another step, or push it into the file reader. And every record had to travel from the JVM into a Python worker and back.

A **DataFrame** fixes this by giving data a **schema**: named columns with known types. A DataFrame is a distributed table, like a pandas DataFrame or a SQL table, but split into partitions across the cluster. Operations on it are written not as Python functions but as **expressions** that Spark can read: col("cost") > 100 is a tree with a column reference, a comparison and a literal. Because Spark can read your intentions, it can rewrite them.

Two consequences matter in practice.

- **You say what, Spark decides how.** You describe the result; the optimiser chooses the order of operations, which columns to read, how to join, and generates the code that runs on executors.
- **Data is stored compactly.** Since Spark knows the types, it stores rows in its own binary format (the Tungsten format) rather than as Python or Java objects, which uses much less memory and avoids most serialisation.

DataFrames are still lazy and still execute as stages and tasks over partitions. Everything you learned about shuffles applies. The difference is that the plan between your code and the tasks now passes through an optimiser, **Catalyst**, which is often better at arranging the work than you are.

(In Scala and Java there is also the typed **Dataset** API; a DataFrame is a Dataset of generic Row objects. In Python only DataFrames exist, so this course uses that word.)` },

      { h: 'Building a query with columns', md: `Here is a small visits table, small enough to compute by hand:

| patient_id | visit_date | department | cost |
|---|---|---|---|
| P01 | 2025-01-04 | cardiology | 1200 |
| P02 | 2025-01-09 | oncology | 3400 |
| P01 | 2025-02-11 | cardiology | 800 |
| P03 | 2025-02-15 | cardiology | 450 |
| P07 | 2024-12-30 | oncology | 5000 |
| P04 | 2025-03-02 | oncology | 2900 |

Question: for 2025, what is the total cost and the number of distinct patients per department, highest cost first?

By hand: drop the 2024 row (P07). Cardiology has 1200 + 800 + 450 = **2450** from patients P01 and P03, so **2** distinct patients (P01 appears twice). Oncology has 3400 + 2900 = **6300** from P02 and P04, so **2** patients. Sorted: oncology 6300, then cardiology 2450.

Notice that the filter must come before the aggregation. If you aggregated first and filtered afterwards, oncology would include the 5000 from 2024 and total 11,300. Order matters for meaning; Catalyst will only reorder operations when the result is guaranteed to be the same.

In PySpark:

~~~python
from pyspark.sql import functions as F

visits = spark.read.parquet("s3://clinic/visits/")
visits.printSchema()
# root
#  |-- patient_id: string
#  |-- visit_date: date
#  |-- department: string
#  |-- cost: double

result = (visits
    .filter(F.year("visit_date") == 2025)
    .groupBy("department")
    .agg(F.sum("cost").alias("total_cost"),
         F.countDistinct("patient_id").alias("patients"))
    .orderBy(F.desc("total_cost")))

result.show()
# +----------+----------+--------+
# |department|total_cost|patients|
# +----------+----------+--------+
# |  oncology|    6300.0|       2|
# |cardiology|    2450.0|       2|
# +----------+----------+--------+
~~~

Every argument here is a **Column expression** from pyspark.sql.functions (conventionally imported as F) or a column name. F.year, F.sum, F.countDistinct, F.when, F.coalesce, F.regexp_extract and a few hundred others are all built in. Each method returns a new DataFrame; none of them runs until show(), the action.`,
        check: { q: 'In the table above, what would total_cost for oncology be if you grouped first and then filtered on year?', options: ['6300', '11300', '5000', 'The query would fail'], answer: 1, why: 'Grouping first sums all oncology rows: 3400 + 5000 + 2900 = 11300. You cannot filter on visit year after the group-by removed that column, which is the point: filter first.' } },

      { h: 'Spark SQL: the same query in SQL', md: `Any DataFrame can be registered as a temporary view and queried with SQL:

~~~python
visits.createOrReplaceTempView("visits")

result_sql = spark.sql("""
    SELECT department,
           SUM(cost)                  AS total_cost,
           COUNT(DISTINCT patient_id) AS patients
    FROM visits
    WHERE year(visit_date) = 2025
    GROUP BY department
    ORDER BY total_cost DESC
""")
~~~

spark.sql returns an ordinary DataFrame, so you can mix the two freely: write a complicated window expression in SQL, then continue with .filter() in Python, or the reverse. A temporary view lives only in the current SparkSession; tables stored in a catalog (a metastore or Unity Catalog on Databricks) are visible to everyone with access and survive the session.

The important fact: **the SQL query and the DataFrame query produce the same optimised plan.** Both are parsed into the same logical plan tree and handed to Catalyst, so neither is faster than the other. Choose by readability and by who maintains the code. Analysts often prefer SQL; engineers building reusable pipelines often prefer the DataFrame API because it composes with Python functions, tests and version control more naturally.

Spark SQL follows ANSI SQL closely but not perfectly. Two differences worth knowing early. In Spark 3.x, ANSI mode (spark.sql.ansi.enabled) is off by default, so an invalid cast returns null and integer overflow wraps around silently; Spark 4.0 turns ANSI mode on by default, so the same queries raise errors instead. And column names are case-insensitive by default.`,
        check: { q: 'A colleague rewrites a DataFrame pipeline in Spark SQL to make it faster. What should you expect?', options: ['SQL is about twice as fast, because it skips Python entirely', 'The same speed: both compile to the same optimised plan', 'SQL is slower, because the query string must be parsed first', 'SQL skips the optimiser, so results come back with less delay'], answer: 1, why: 'Both APIs build the same logical plan and go through Catalyst. Parsing a query string is negligible next to running the job.' } },

      { h: 'Catalyst: four phases', md: `Catalyst is the query optimiser inside Spark SQL, described in the 2015 SIGMOD paper by Armbrust and colleagues. It turns your query into running code in four phases. Each phase works on a **tree**: operators such as Filter, Aggregate and Join, with expressions such as columns and literals as leaves.

**1. Analysis.** Your query begins as an *unresolved logical plan*: names like "cost" and "visits" are just strings. The analyser looks them up in the **catalog** and in the DataFrame's schema, resolves each to a specific column with a type, and checks that the query makes sense. A typo in a column name fails here, with an AnalysisException, before any job runs.

**2. Logical optimisation.** A set of rules rewrites the resolved plan into an equivalent but cheaper one. The rules you will hear about most:

- **Predicate pushdown**: move filters as close to the data source as possible, ideally into the file reader so that whole blocks of a Parquet file are skipped.
- **Column pruning** (projection pushdown): read only the columns that the query uses anywhere.
- **Constant folding**: compute expressions such as 60 * 60 * 24 once, at planning time.
- **Combining and simplifying**: merge adjacent filters or projections, remove no-op casts, simplify boolean expressions.

**3. Physical planning.** The optimised logical plan says what to compute; the physical plan says how. Catalyst generates candidate physical plans and picks one using rules and size estimates. The most important choice is the **join strategy**: if one side is estimated below spark.sql.autoBroadcastJoinThreshold (10 MB by default), Spark broadcasts it to every executor and avoids shuffling the large side; otherwise it typically uses a sort-merge join, which shuffles both sides. **Adaptive Query Execution** revisits these choices at runtime using the actual sizes of shuffle outputs.

**4. Code generation.** For the chosen plan, Spark's **whole-stage code generation** fuses the operators of a stage into a single Java function, compiled at runtime, that loops over rows with no virtual function calls between operators. This is part of the Tungsten project, and it is one reason a DataFrame filter-project-aggregate runs much faster than the equivalent chain of Python lambdas.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><defs><marker id="a4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs><rect x="10" y="20" width="120" height="50" rx="6"/><text x="70" y="42" text-anchor="middle" fill="currentColor" stroke="none">SQL query or</text><text x="70" y="60" text-anchor="middle" fill="currentColor" stroke="none">DataFrame code</text><rect x="10" y="110" width="120" height="50" rx="6" fill="var(--fig-soft)"/><text x="70" y="132" text-anchor="middle" fill="currentColor" stroke="none">unresolved</text><text x="70" y="150" text-anchor="middle" fill="currentColor" stroke="none">logical plan</text><rect x="180" y="110" width="120" height="50" rx="6" fill="var(--fig-soft)"/><text x="240" y="132" text-anchor="middle" fill="currentColor" stroke="none">resolved</text><text x="240" y="150" text-anchor="middle" fill="currentColor" stroke="none">logical plan</text><rect x="350" y="110" width="120" height="50" rx="6" fill="var(--fig-soft)"/><text x="410" y="132" text-anchor="middle" fill="currentColor" stroke="none">optimised</text><text x="410" y="150" text-anchor="middle" fill="currentColor" stroke="none">logical plan</text><rect x="510" y="110" width="120" height="50" rx="6" fill="var(--fig-soft)"/><text x="570" y="132" text-anchor="middle" fill="currentColor" stroke="none">selected</text><text x="570" y="150" text-anchor="middle" fill="currentColor" stroke="none">physical plan</text><rect x="510" y="225" width="120" height="50" rx="6" fill="var(--fig-accent)"/><text x="570" y="247" text-anchor="middle" fill="#fff" stroke="none">generated code</text><text x="570" y="265" text-anchor="middle" fill="#fff" stroke="none">runs as tasks</text><rect x="180" y="20" width="120" height="40" rx="6" fill="var(--fig-accent-2)"/><text x="240" y="45" text-anchor="middle" fill="currentColor" stroke="none">catalog, schema</text><line x1="70" y1="70" x2="70" y2="108" marker-end="url(#a4)"/><line x1="130" y1="135" x2="178" y2="135" marker-end="url(#a4)"/><line x1="240" y1="60" x2="240" y2="108" marker-end="url(#a4)"/><line x1="300" y1="135" x2="348" y2="135" marker-end="url(#a4)"/><line x1="470" y1="135" x2="508" y2="135" marker-end="url(#a4)"/><line x1="570" y1="160" x2="570" y2="223" marker-end="url(#a4)"/><text x="155" y="190" text-anchor="middle" fill="currentColor" stroke="none">1 analysis</text><text x="325" y="190" text-anchor="middle" fill="currentColor" stroke="none">2 logical rules</text><text x="325" y="207" text-anchor="middle" fill="currentColor" stroke="none">pushdown, pruning</text><text x="490" y="190" text-anchor="middle" fill="currentColor" stroke="none">3 physical</text><text x="490" y="207" text-anchor="middle" fill="currentColor" stroke="none">planning</text><text x="440" y="255" text-anchor="middle" fill="currentColor" stroke="none">4 codegen</text></svg>`, caption: 'Catalyst turns SQL or DataFrame code into a plan tree, resolves names against the catalog, rewrites the tree with logical rules, picks a physical plan (including the join strategy), and generates the code that executors run.' },
        check: { q: 'A query misspells a column as "csot". When does it fail?', options: ['When the first task tries to read that column', 'In analysis, before any job runs on the data', 'During code generation, after the plan is built', 'It never fails: it returns nulls silently'], answer: 1, why: 'The analyser resolves every name against the schema. An unknown column raises an AnalysisException immediately, even though DataFrames are lazy.' } },

      { h: 'Reading a plan with explain()', md: `You do not have to take Catalyst on trust. Every DataFrame has an explain() method, and explain(mode="formatted") (Spark 3.0 and later) prints a readable version. Here is an abridged physical plan for a simpler version of our query, total cost per department in 2025, reading a Parquet table in which year is a regular column. Exact text varies between versions.

~~~text
== Physical Plan ==
AdaptiveSparkPlan isFinalPlan=false
+- HashAggregate(keys=[department], functions=[sum(cost)])
   +- Exchange hashpartitioning(department, 200)
      +- HashAggregate(keys=[department], functions=[partial_sum(cost)])
         +- Project [department, cost]
            +- Filter (isnotnull(year) AND (year = 2025))
               +- FileScan parquet [year, department, cost]
                    PushedFilters: [IsNotNull(year), EqualTo(year,2025)]
                    ReadSchema: struct<year:int,department:string,cost:double>
~~~

Read it from the bottom up, because that is the direction data flows.

- **FileScan parquet [year, department, cost]**: column pruning at work. The table may have 60 columns; only 3 are read. **PushedFilters** shows the filter was handed to the Parquet reader, which can skip whole row groups whose statistics show no year equal to 2025 (lesson 4 explains how). The Filter operator above it still checks each row, because row-group skipping is coarse.
- **HashAggregate ... partial_sum(cost)**: the map-side combine from lesson 2, done for you. Each task sums cost per department within its partition.
- **Exchange hashpartitioning(department, 200)**: the shuffle. Exchange is the word to look for; each one is a stage boundary. 200 is spark.sql.shuffle.partitions.
- **HashAggregate ... sum(cost)**: the final aggregate on the reduce side adds the partial sums.
- **AdaptiveSparkPlan isFinalPlan=false**: AQE is on and may change the plan once the shuffle sizes are known. After the query runs, the Spark UI's SQL tab shows the final plan.

Two habits follow. When a query is slow, count the Exchange nodes and check whether the filters you expect appear in PushedFilters. If a filter is missing from PushedFilters, the usual cause is that you wrapped the column in something the reader cannot evaluate, such as a Python UDF or, for some sources, a function call. Filtering on year(visit_date) = 2025, for example, often cannot be pushed into Parquet as a simple comparison, while visit_date >= '2025-01-01' AND visit_date < '2026-01-01' can.`,
        check: { q: 'In a physical plan, what does an Exchange node indicate?', options: ['A cached DataFrame being read back', 'A shuffle, so a stage boundary', 'A broadcast variable in a closure', 'A filter pushed down into the scan'], answer: 1, why: 'Exchange is Spark SQL\'s name for redistributing rows between partitions. Each one is a shuffle that ends a stage.' } },

      { h: 'Built-in functions versus Python UDFs', md: `Sometimes you need logic that is not obviously a built-in function, and PySpark lets you wrap a Python function as a **UDF** (user-defined function):

~~~python
from pyspark.sql.types import StringType

@F.udf(returnType=StringType())
def age_band(age):
    if age is None:
        return None
    return "child" if age < 18 else ("adult" if age < 65 else "senior")

patients.withColumn("band", age_band("age"))
~~~

It works, but it has two costs. First, **every row is serialised** from the JVM's binary format into a Python worker, processed by the interpreter one row at a time, and serialised back. Second, the UDF is **a black box to Catalyst**: it cannot push a filter on band down to the reader, cannot reason about nulls, and cannot fuse the UDF into generated code.

The same logic with built-ins stays in the JVM and is fully optimisable:

~~~python
patients.withColumn("band",
    F.when(F.col("age") < 18, "child")
     .when(F.col("age") < 65, "adult")
     .when(F.col("age").isNotNull(), "senior"))
~~~

Rows with a null age match none of the branches and get null, the same behaviour as the UDF.

When you really need Python, for example to call a scikit-learn model or a specialised library, use a **pandas UDF** (F.pandas_udf). Spark sends data to Python in columnar batches using Apache Arrow, and your function receives whole pandas Series, so the per-row overhead largely disappears. It is still opaque to the optimiser, but it is usually much faster than a row-at-a-time UDF.

The decision order is simple: built-in function first; a combination of built-ins (when, coalesce, regexp_extract, higher-order functions such as transform on arrays) second; a pandas UDF third; a plain Python UDF last.` },

      { h: 'Pitfalls that come from schemas and nulls', md: `DataFrames remove whole categories of bugs, and introduce a few of their own.

**Wrong types from the source.** If a CSV is read without a schema, every column is a string. Then a sum over a string column of costs may cast silently, and comparisons such as col("cost") > 100 compare as strings or cast in ways you did not intend, depending on settings. Always look at printSchema() after reading, and supply an explicit schema for production jobs (lesson 4).

**Null semantics.** SQL uses three-valued logic. NULL = NULL is not true but NULL, so a filter col("x") == None keeps nothing; use isNull(). count("col") counts non-null values while count("*") counts rows. avg ignores nulls, which may or may not be what a clinical analysis needs: an average lab value over patients who had the test is not the same as one over all patients.

**Joins that multiply rows.** Joining visits to a diagnosis table where a visit has three diagnoses turns one visit into three rows, and a sum of cost afterwards triple counts it. Aggregate to the right grain before joining, or count rows before and after.

**Pulling results into pandas too early.** toPandas() collects everything to the driver. It is perfect for a 200-row aggregate and a disaster for the raw table. Aggregate on the cluster, then convert.

**Non-deterministic expressions.** F.rand(), current timestamps and row numbers over unordered windows can produce different values if a stage is recomputed after a failure. Use a seed, or write the result out before depending on it.

In industry these show up everywhere: in **business**, revenue dashboards built from DataFrame queries over order and event tables, with SQL for analysts and the DataFrame API for pipelines; in **medicine**, cohort definitions (patients with diagnosis X and at least two lab results above Y within a year) written in Spark SQL over claims and EHR extracts, where null handling and join grain decide whether the cohort count is right.` },
    ],
    caseStudy: { title: 'Cutting the bytes behind a retail revenue dashboard', domain: 'business', md: `An online retailer's finance dashboard shows monthly revenue by product category. It is fed by a Spark SQL query over an orders table: 2 billion rows, 60 columns, three years of history (36 months), about 1.2 TB on disk. The query ran for over 40 minutes each morning.

The team runs explain(mode="formatted") on the query and reads the plan from the bottom.

**Finding 1: no pushed filter.** The dashboard query filtered on date_format(order_ts, 'yyyy-MM') = '2025-06'. The FileScan node showed PushedFilters: [] because the comparison was on a function of the column, which the Parquet reader cannot evaluate against its statistics. Rewriting the condition as order_ts >= '2025-06-01' AND order_ts < '2025-07-01' made the filter appear in PushedFilters.

**Finding 2: too many columns.** An upstream view used SELECT *, and a Python UDF in that view took the whole row as input, so column pruning could not remove anything: the scan read all 60 columns. The UDF cleaned category names. The team replaced it with built-ins (F.lower, F.trim and a small mapping table joined by broadcast), after which the scan read 4 columns: order_ts, category, quantity and unit_price.

**What that is worth, roughly.** Assume months are similar in size and columns similar in width. Reading 1 month of 36 cuts the bytes by a factor of 36: 1,200 GB / 36 is about 33 GB. Reading 4 of 60 columns cuts them by another factor of 15: 33 GB x 4/60 is about 2.2 GB. Even if the true column widths differ, the scan moves from terabytes to a few gigabytes. (Strictly, the date filter only skips row groups if the files are laid out by date, which they were, because the table was written in order-date order. Lesson 4 shows how to guarantee this with partitioned writes.)

**Finding 3: a needless shuffle.** The plan had two Exchange nodes: one for the group-by and one for an ORDER BY over the whole result, which the dashboard re-sorted anyway. Removing the ORDER BY removed a stage.

The morning query now finishes in a small fraction of its old time on the same cluster. None of the changes required new hardware; all came from reading the plan and helping Catalyst do its job. The team added a test that fails if the plan for the dashboard query stops showing the order_ts filter in PushedFilters.` },
    mistakes: [
      'Wrapping filter columns in functions (year(), date_format(), a UDF) so the filter cannot be pushed into the reader. Compare the raw column with a range where you can, and check PushedFilters in explain().',
      'Using Python UDFs for logic that built-ins can express. They serialise every row to Python and block optimisation. Use F.when, F.coalesce, F.regexp_extract and similar first, and pandas UDFs if Python is unavoidable.',
      'Trusting inferred or string types. Run printSchema() after every read and supply explicit schemas in production.',
      'Comparing with None or == NULL. Use isNull() and isNotNull(), and remember that aggregates such as avg skip nulls.',
      'Joining before aggregating to the right grain, which multiplies rows and inflates sums. Count rows before and after every join while developing.',
    ],
    interview: [
      { q: 'What is the difference between an RDD and a DataFrame?', a: 'Both are lazy, partitioned and fault tolerant. An RDD is a collection of arbitrary objects processed by user functions that Spark cannot inspect. A DataFrame has a schema and is manipulated with expressions that Spark understands, so Catalyst can optimise the plan (pushdown, pruning, join selection, code generation) and Spark can store rows in a compact binary format. DataFrames are usually much faster, especially from Python.' },
      { q: 'Describe the phases of the Catalyst optimiser.', a: 'Analysis resolves column and table names against the schema and catalog and checks types. Logical optimisation applies rule-based rewrites such as predicate pushdown, column pruning, constant folding and combining filters. Physical planning generates physical plans and chooses among them, for example broadcast hash join versus sort-merge join, with AQE adjusting at runtime. Code generation fuses each stage into compiled Java code via whole-stage codegen.' },
      { q: 'Is Spark SQL faster than the DataFrame API?', a: 'No. Both are front ends that produce the same logical plan, which Catalyst optimises into the same physical plan. The choice is about readability, team skills and how the code is tested and composed.' },
      { q: 'What is predicate pushdown and how can you tell whether it happened?', a: 'It is moving filters as close to the data source as possible, so the source can skip data, for example Parquet row groups whose min and max statistics exclude the predicate, or a database that filters before sending rows. In the physical plan from explain(), the FileScan node lists PushedFilters; if your filter is missing, it was not pushed, often because it was wrapped in a function or UDF.' },
      { q: 'Why are Python UDFs slow, and what are the alternatives?', a: 'Rows must be serialised from the JVM to a Python worker and back, and the function is processed one row at a time by the interpreter. The UDF is also opaque to Catalyst, so it blocks pushdown and code generation. Prefer built-in functions; if Python is needed, use a pandas UDF, which transfers columnar batches via Arrow and processes whole Series.' },
      { q: 'You see two Exchange nodes in a plan for a group-by query. Where could the second come from?', a: 'Common sources are a global ORDER BY (range partitioning), a join that is not broadcast, a distinct, a window function partitioned by a different key, or an explicit repartition. I would check which operator sits directly above each Exchange and remove the ones the result does not need.' },
    ],
    keyPoints: [
      'A DataFrame is a lazy, partitioned table with a schema; expressions on columns let Spark understand and rewrite your query.',
      'Spark SQL and the DataFrame API compile to the same plan, so choose by readability.',
      'Catalyst runs analysis, logical optimisation, physical planning and code generation.',
      'Predicate pushdown and column pruning reduce the bytes read; check them in explain() under PushedFilters and the scan column list.',
      'Exchange nodes are shuffles; partial and final HashAggregate is the map-side combine done for you.',
      'Prefer built-in functions to Python UDFs; use pandas UDFs when Python is unavoidable.',
      'Check schemas, handle nulls explicitly, and aggregate to the right grain before joining.',
    ],
    quiz: [
      { q: 'Why can Catalyst optimise filter(col("cost") > 100) but not rdd.filter(lambda r: r.cost > 100)?', options: ['Because RDDs are not lazy, so the lambda runs at once and cannot be planned', 'The column expression is a tree Spark can read; the lambda is opaque code', 'Because RDDs have no partitions, so the filter cannot be spread over tasks', 'Because lambdas run on the driver, where Catalyst does not see the data'], answer: 1, why: 'Catalyst rewrites expression trees. It cannot look inside arbitrary Python functions.' },
      { q: 'Which rewrite reads fewer columns from a Parquet file?', options: ['Predicate pushdown', 'Constant folding', 'Column pruning', 'Broadcast join'], answer: 2, why: 'Column pruning keeps only columns used anywhere in the query, and columnar formats can skip the rest on disk.' },
      { q: 'Reading a plan, you see HashAggregate(partial_sum) below an Exchange and HashAggregate(sum) above it. What is happening?', options: ['The sum is computed twice by mistake, once before and once after the shuffle', 'Tasks pre-sum their partitions, those partials are shuffled, then summed', 'The data is cached between the two aggregates, so the second one is free', 'Two different queries were merged by Catalyst into a single physical plan'], answer: 1, why: 'This is partial (map-side) aggregation followed by final aggregation, the DataFrame form of reduceByKey.' },
      { q: 'A small dimension table of 2 MB is joined to a 500 GB fact table. What will Catalyst most likely choose by default?', options: ['A sort-merge join that shuffles both sides by the key', 'A broadcast hash join that sends the small table out', 'A Cartesian product followed by a filter on the key', 'Collecting both tables to the driver and joining there'], answer: 1, why: 'The small side is under the 10 MB default autoBroadcastJoinThreshold, so Spark broadcasts it and avoids shuffling the large table.' },
      { q: 'Which filter is most likely to be pushed into a Parquet scan?', options: ['my_udf(order_ts) == "2025-06", using a registered Python UDF', 'date_format(order_ts, "yyyy-MM") == "2025-06" on the column', 'order_ts >= "2025-06-01" AND order_ts < "2025-07-01"', 'All three equally, because Catalyst rewrites each to a range'], answer: 2, why: 'A direct range comparison on the raw column maps onto Parquet min/max statistics. Functions and UDFs around the column usually prevent pushdown.' },
      { q: 'What does F.col("x") == None return in a filter?', options: ['The rows where x is null', 'No rows: x == NULL is NULL', 'All rows, nulls included', 'An analysis error straight away'], answer: 1, why: 'Under SQL three-valued logic, x = NULL is NULL for every row, and filters keep only rows where the condition is true. Use isNull().' },
      { q: 'When is a pandas UDF a better choice than a plain Python UDF?', options: ['Never, because the two are compiled to exactly the same code by Spark', 'When Python is unavoidable: data moves in Arrow batches as whole Series', 'Only for string columns, because Arrow cannot move numbers efficiently', 'When you want Catalyst to push filters through the function into the scan'], answer: 1, why: 'Vectorised transfer removes most per-row overhead. Both kinds remain opaque to the optimiser.' },
    ],
    practice: {
      type: 'code',
      prompt: `PySpark does not run in the browser, so this exercise uses **pandas** to do what the Spark query in this lesson does. A pandas DataFrame named **visits** is already loaded from a small CSV with columns patient_id, visit_date, department, cost. Think of each pandas step as the matching Spark operator: boolean filter is Filter, groupby is the Exchange plus aggregate, sort_values is the ORDER BY.

1. Write **top_departments(visits, year, k)** returning a pandas DataFrame with exactly the columns **department, total_cost, patients** (distinct patient count), for visits in the given year only, sorted by total_cost descending (ties broken by department name ascending), keeping the top k rows, with a fresh 0..k-1 index. Filter before you aggregate.

2. Write **numeric_strings(df)** returning a sorted list of the column names that are stored as **non-numeric** dtype but whose every non-null value parses as a number. These are the columns a printSchema() check should flag. pd.to_numeric with errors="coerce" and pd.api.types.is_numeric_dtype will help.`,
      setup: `import io
import pandas as pd

VISITS_CSV = """patient_id,visit_date,department,cost
P01,2025-01-04,cardiology,1200
P02,2025-01-09,oncology,3400
P01,2025-02-11,cardiology,800
P03,2025-02-15,radiology,450
P04,2025-03-02,oncology,2900
P02,2025-03-20,oncology,3100
P05,2025-04-01,emergency,640
P06,2025-04-03,emergency,720
P03,2025-05-12,cardiology,1500
P07,2024-12-30,oncology,5000
P08,2025-06-18,radiology,380
P05,2025-06-21,emergency,590
P09,2024-11-02,cardiology,2200
P10,2025-07-07,radiology,410
"""
visits = pd.read_csv(io.StringIO(VISITS_CSV))
`,
      starter: `def top_departments(visits, year, k):
    # aggregates first and never filters by year: this is the bug from the lesson
    out = visits.groupby('department').agg(total_cost=('cost', 'sum'), patients=('patient_id', 'count'))
    return out.sort_values('total_cost', ascending=False).head(k).reset_index()

def numeric_strings(df):
    return []
`,
      tests: `t = top_departments(visits, 2025, 3)
assert list(t.columns) == ['department', 'total_cost', 'patients'], list(t.columns)
assert list(t['department']) == ['oncology', 'cardiology', 'emergency'], list(t['department'])
assert list(t['total_cost']) == [9400, 3500, 1950], list(t['total_cost'])
assert list(t['patients']) == [2, 2, 2], 'count distinct patients, not visits'
assert list(t.index) == [0, 1, 2]
t4 = top_departments(visits, 2025, 4)
assert t4.iloc[3]['department'] == 'radiology' and t4.iloc[3]['patients'] == 3
t24 = top_departments(visits, 2024, 5)
assert list(t24['department']) == ['oncology', 'cardiology'] and list(t24['total_cost']) == [5000, 2200]
raw = pd.DataFrame({'id': ['a', 'b', 'c'], 'cost': ['10.5', '20', None], 'age': [30, 41, 52], 'qty': ['1', '2', '3']})
assert numeric_strings(raw) == ['cost', 'qty'], numeric_strings(raw)
assert numeric_strings(visits) == []
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Spark SQL: Relational Data Processing in Spark', by: 'Michael Armbrust et al., SIGMOD 2015', note: 'The paper that introduced DataFrames in Spark and the Catalyst optimiser, with its analysis, optimisation, planning and codegen phases.' },
      { title: 'Learning Spark, 2nd Edition', by: 'Jules S. Damji, Brooke Wenig, Tathagata Das and Denny Lee (O\'Reilly, 2020)', note: 'Chapters on the structured APIs and Spark SQL, written for Spark 3.' },
      { title: 'Apache Spark documentation: Spark SQL, DataFrames and Datasets Guide', by: 'The Apache Spark project', note: 'Reference for the DataFrame API, SQL syntax, ANSI mode and performance tuning options such as the broadcast threshold and AQE.' },
    ],
  },

  'sp-1-4': {
    minutes: 50,
    objectives: [
      'Read CSV, JSON and Parquet with explicit options and schemas, and handle malformed records deliberately',
      'Explain with byte-level arithmetic why columnar Parquet beats CSV for analytics',
      'Recognise splittable and non-splittable inputs and predict how many tasks a read will use',
      'Write output with the right save mode and control the number and size of output files',
      'Design partitioned writes that enable partition pruning without creating a small-files problem',
    ],
    prerequisites: ['sp-1-3'],
    sections: [
      { h: 'The reader and writer API', md: `Every Spark job starts by reading data and most end by writing it. Both sides use one consistent API. Reading goes through **spark.read**, a DataFrameReader; writing goes through **df.write**, a DataFrameWriter.

~~~python
from pyspark.sql.types import StructType, StructField, StringType, DateType, DoubleType

schema = StructType([
    StructField("patient_id", StringType(), nullable=False),
    StructField("visit_date", DateType()),
    StructField("department", StringType()),
    StructField("cost", DoubleType()),
])

visits = (spark.read
          .format("csv")
          .option("header", "true")
          .option("mode", "FAILFAST")        # stop on the first malformed row
          .schema(schema)
          .load("s3://clinic/raw/visits/2025-06-*.csv"))

(visits.write
       .format("parquet")
       .mode("overwrite")
       .partitionBy("department")
       .save("s3://clinic/curated/visits/"))
~~~

The pattern is always format, options, schema (for reading), then load or save on a path. The path can be a single file, a directory, or a glob. Shortcuts exist (spark.read.csv(path, header=True), df.write.parquet(path)) and do exactly the same thing.

A schema can also be written as a DDL string, which is shorter and easy to keep in a config file:

~~~python
schema = "patient_id STRING, visit_date DATE, department STRING, cost DOUBLE"
~~~

Three things about paths surprise newcomers. First, the output of a write is a **directory**, never a single file: Spark writes one or more part files inside it, plus an empty **_SUCCESS** marker when the job commits. Second, reading a directory reads every data file in it, so stray files (an Excel export someone dropped there) will break or pollute the read. Third, the object stores used in the cloud (S3, ADLS, GCS) are not real file systems: listing directories and renaming files is slow, which is why the number of files you write matters later in this lesson.

This lesson covers the three formats you will meet most: CSV, JSON and Parquet. Delta Lake, which adds transactions on top of Parquet files, is covered in level 3.` },

      { h: 'CSV: universal, slow and fragile', md: `CSV is the format everyone can produce, which is why raw data so often arrives in it. It has three costs.

**No schema.** A CSV file is text. Without a schema, Spark reads every column as a string. With inferSchema set to true, Spark makes an **extra pass over the data** just to guess types, which on a large input means reading it twice, and the guess can be wrong: a zip code column becomes an integer and loses its leading zeros; a column that is numeric in the first files and has "N/A" in a later one gets a type that fits only part of the data. In production, always pass an explicit schema.

**Malformed rows.** Real CSV has broken quoting, missing fields and stray delimiters. The **mode** option decides what happens:

- **PERMISSIVE** (default): fields that cannot be parsed become null. If you add a string column to the schema and name it in the columnNameOfCorruptRecord option, the raw text of bad lines lands there so you can inspect them.
- **DROPMALFORMED**: bad rows are silently dropped.
- **FAILFAST**: the read fails on the first bad row.

Silent nulls and silent drops are how wrong numbers reach a dashboard. A good pattern for ingestion is PERMISSIVE with a corrupt-record column, then count the corrupt rows and fail the job if they exceed a threshold you choose.

**Size and parse cost.** Numbers stored as text take more space than in binary and must be parsed on every read. Work an example. A cost of 1234.56 is 7 characters, plus a comma: 8 bytes, the same as a binary double, but it has to be parsed character by character each time. A date like 2025-06-14 is 10 characters plus a delimiter, 11 bytes, versus 4 bytes for a date stored as days since 1970 in a 32-bit integer. A department name such as cardiology is 10 characters plus a comma on every row, while a columnar format can store it once in a dictionary (next section).

CSV files are also read row by row: to get one column, Spark must read and split every line. Use CSV at the edges of a system, for raw inputs and small exports, and convert to Parquet as the first step of any pipeline.`,
        check: { q: 'You read a 500 GB CSV with inferSchema=true. What extra cost does that add?', options: ['None, because CSV headers already store the column types', 'An extra pass over the data to infer types before the read', 'It disables partitioning, so one task reads the whole file', 'It forces a shuffle of the data to sample values evenly'], answer: 1, why: 'CSV carries no types, so Spark must scan the data to guess them. An explicit schema avoids the extra pass and the risk of a wrong guess.' } },

      { h: 'JSON and semi-structured data', md: `JSON is the native format of APIs, logs and many event systems. Its advantage over CSV is structure: nested objects and arrays, and field names in every record.

By default Spark expects **JSON Lines**: one complete JSON object per line. That layout is splittable, because Spark can start reading at any line boundary. A file that is one big JSON array, or objects pretty-printed over several lines, needs option("multiLine", "true"), and then each file is parsed as a whole by a single task.

~~~python
events = spark.read.json("s3://app/events/2025-06-14/")      # infers schema by scanning
events.printSchema()
# root
#  |-- user_id: string
#  |-- ts: string
#  |-- device: struct
#  |    |-- os: string
#  |    |-- version: string
#  |-- items: array
#  |    |-- element: struct
#  |    |    |-- sku: string
#  |    |    |-- qty: long

flat = (events
        .select("user_id", F.col("device.os").alias("os"), F.explode("items").alias("item"))
        .select("user_id", "os", "item.sku", "item.qty"))
~~~

Nested fields are reached with dot notation, and **explode** turns each element of an array into its own row (one event with three items becomes three rows, which is exactly the row-multiplication you watch for before summing).

JSON has the same schema problem as CSV, in a sharper form: inference scans the data, and if one record has qty as a string while the rest have numbers, the field type is widened to string for everyone. It is also verbose. Every record repeats every field name, so a reading such as {"hr":88} stores the 4 characters "hr" (with quotes) on every row. For analytics, the pattern is the same as for CSV: read with an explicit schema, flatten what you need, and write Parquet.` },

      { h: 'Parquet: a columnar file format', md: `**Apache Parquet** is the default storage format for analytics in the Spark ecosystem, and Spark's default for df.write.save(). Its design comes from Google's Dremel paper. Four ideas make it fast.

**1. Columnar layout.** A CSV file stores row 1, then row 2, and so on. Parquet stores the values of each column together. A file is split into **row groups** (often around 128 MB each); inside each row group there is one **column chunk** per column. A query that needs 3 of 40 columns reads only those 3 column chunks from each row group and skips the rest on disk. This is how column pruning in the Catalyst plan turns into fewer bytes read.

**2. Encodings that exploit columns.** Values in one column are similar to each other, so they encode well. With **dictionary encoding**, a column with few distinct values stores each distinct value once, then a small integer per row. Work it out for 1,000,000 rows of a department column with 12 distinct names averaging 10 characters:

- CSV: 10 characters plus a delimiter per row, about 11 bytes x 1,000,000 = **11 MB**.
- Parquet dictionary: 12 distinct values need 4 bits each (2^4 = 16 is the smallest power of two of at least 12), so 1,000,000 x 4 bits = 4,000,000 bits = **500 KB**, plus a dictionary of 12 short strings, before any compression. Run-length encoding shrinks it further when equal values sit next to each other, as they do in sorted data.

**3. Compression.** Each column chunk is then compressed; Spark uses Snappy by default, which favours speed over ratio. Gzip and Zstandard compress more at more CPU cost.

**4. Statistics and a schema in the file.** Each column chunk records its **min and max** values (and null count). When a query filters on year = 2025, the reader checks each row group's min and max for year and skips any row group whose range excludes 2025. This is predicate pushdown in action. It helps most when the data is sorted or clustered on the filter column; if every row group contains every year, there is nothing to skip. The file footer also stores the schema, so reading Parquet needs no inference and types are exact.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><text x="150" y="25" text-anchor="middle" fill="currentColor" stroke="none">Row layout (CSV)</text><text x="470" y="25" text-anchor="middle" fill="currentColor" stroke="none">Column layout (one Parquet row group)</text><g><rect x="20" y="40" width="260" height="36" fill="var(--fig-soft)"/><text x="30" y="63" fill="currentColor" stroke="none">P01, 2025-01-04, cardiology, 1200</text><rect x="20" y="80" width="260" height="36" fill="var(--fig-soft)"/><text x="30" y="103" fill="currentColor" stroke="none">P02, 2025-01-09, oncology, 3400</text><rect x="20" y="120" width="260" height="36" fill="var(--fig-soft)"/><text x="30" y="143" fill="currentColor" stroke="none">P01, 2025-02-11, cardiology, 800</text><rect x="20" y="160" width="260" height="36" fill="var(--fig-soft)"/><text x="30" y="183" fill="currentColor" stroke="none">P03, 2025-02-15, cardiology, 450</text></g><text x="150" y="225" text-anchor="middle" fill="currentColor" stroke="none">to sum cost, every byte</text><text x="150" y="243" text-anchor="middle" fill="currentColor" stroke="none">of every row is read</text><g><rect x="330" y="40" width="65" height="156" fill="var(--fig-soft)"/><rect x="400" y="40" width="80" height="156" fill="var(--fig-soft)"/><rect x="485" y="40" width="70" height="156" fill="var(--fig-soft)"/><rect x="560" y="40" width="65" height="156" fill="var(--fig-accent)"/></g><text x="362" y="60" text-anchor="middle" fill="currentColor" stroke="none">patient</text><text x="440" y="60" text-anchor="middle" fill="currentColor" stroke="none">date</text><text x="520" y="60" text-anchor="middle" fill="currentColor" stroke="none">dept</text><text x="592" y="60" text-anchor="middle" fill="#fff" stroke="none">cost</text><text x="362" y="95" text-anchor="middle" fill="currentColor" stroke="none">P01 P02</text><text x="362" y="115" text-anchor="middle" fill="currentColor" stroke="none">P01 P03</text><text x="440" y="95" text-anchor="middle" fill="currentColor" stroke="none">4 dates</text><text x="520" y="95" text-anchor="middle" fill="currentColor" stroke="none">dict:</text><text x="520" y="113" text-anchor="middle" fill="currentColor" stroke="none">0=card</text><text x="520" y="131" text-anchor="middle" fill="currentColor" stroke="none">1=onco</text><text x="520" y="149" text-anchor="middle" fill="currentColor" stroke="none">0 1 0 0</text><text x="592" y="95" text-anchor="middle" fill="#fff" stroke="none">1200</text><text x="592" y="113" text-anchor="middle" fill="#fff" stroke="none">3400</text><text x="592" y="131" text-anchor="middle" fill="#fff" stroke="none">800</text><text x="592" y="149" text-anchor="middle" fill="#fff" stroke="none">450</text><text x="592" y="185" text-anchor="middle" fill="#fff" stroke="none">min 450</text><text x="592" y="215" text-anchor="middle" fill="currentColor" stroke="none">max 3400</text><text x="470" y="250" text-anchor="middle" fill="currentColor" stroke="none">to sum cost, only the cost chunk is read;</text><text x="470" y="268" text-anchor="middle" fill="currentColor" stroke="none">min/max stats let filters skip whole row groups</text></svg>`, caption: 'The same four rows stored by row and by column. A columnar file reads only the column chunks a query needs, dictionary-encodes repeated strings, and keeps min and max statistics per chunk for skipping.' },
        check: { q: 'A Parquet table has 50 columns of similar width. A query reads 5 of them and filters on a column whose values are randomly scattered across row groups. Roughly what fraction of the data does the scan read?', options: ['About 10 percent: column pruning works, but the min/max statistics skip little', 'Under 1 percent, because column pruning and the statistics together skip almost all', '100 percent, because Parquet must read every column to find the requested ones', 'About 50 percent, because statistics let Spark skip about half of the row groups'], answer: 0, why: '5 of 50 columns is about a tenth. With randomly scattered values, every row group spans most of the filter range, so row-group skipping removes almost nothing.' } },

      { h: 'Splittable files and compression', md: `How many tasks read a dataset? From lesson 1: one per split of up to 128 MB. That assumes Spark can **split** a file, start a task in the middle of it, and still decode valid records. Not every file allows that.

- **Uncompressed CSV and JSON Lines** are splittable: a task seeks to its byte offset and skips forward to the next line break.
- **Parquet** is splittable at row-group boundaries, whichever codec compresses the column chunks inside, because the compression is applied per chunk.
- **Gzip-compressed text** (visits.csv.gz) is **not splittable**. Gzip is a single stream that must be decompressed from the start. The whole file goes to one task.
- **Bzip2** text is splittable but slow to decompress. Zstandard and Snappy as whole-file text compression are generally not splittable either.

Work through the consequence. A vendor sends one 20 GB gzip file a day. Spark reads it with **1 task**, on one core, however big the cluster. If that task decompresses and parses at, say, 100 MB per second of uncompressed output, and the file expands to 80 GB, the read alone takes 80,000 / 100 = 800 seconds, over 13 minutes, with every other slot idle. The same data as 160 gzip files of 125 MB compressed would give 160 tasks and run in parallel.

The fixes, in order of preference: ask the producer for Parquet, or for many smaller files; if you must accept one gzip file, read it once, repartition, and write Parquet immediately, so every later job reads a splittable copy.

~~~python
raw = spark.read.option("header", "true").schema(schema).csv("s3://vendor/drop/2025-06-14.csv.gz")
print(raw.rdd.getNumPartitions())      # 1
(raw.repartition(64)                   # spread the rows before the expensive work
    .write.mode("overwrite").parquet("s3://clinic/bronze/vendor/2025-06-14/"))
~~~

The repartition costs one shuffle, but everything after it runs with 64-way parallelism, and every future read of the Parquet copy is fast.`,
        check: { q: 'A directory holds 10 gzip CSV files of 2 GB each. How many tasks does Spark use to read it?', options: ['1', '10', '160', '200'], answer: 1, why: 'Gzip is not splittable, so each file becomes exactly one partition: 10 files, 10 tasks, regardless of the 128 MB split size.' } },

      { h: 'Writing output: modes and file counts', md: `A write is an action. It runs the plan and has each task write its partition as one or more files, then commits.

**Save modes** decide what happens if the target path already exists:

- **errorifexists** (the default, also spelled error): fail.
- **append**: add new files next to the existing ones.
- **overwrite**: replace the existing data.
- **ignore**: do nothing if the path exists.

Overwrite deserves care. On a partitioned table, the default (spark.sql.sources.partitionOverwriteMode = static) **deletes every existing partition** under the path, not only the ones you are writing. A job meant to rewrite yesterday's data can wipe three years of history. Set the mode to **dynamic** so that only the partitions present in your DataFrame are replaced, or use a table format with transactional overwrite (Delta Lake, level 3).

**File count.** Without partitionBy, each task that holds data writes one file. If your last stage had 200 shuffle partitions, you get up to 200 part files, whatever the data size. Write 2 GB that way and each file is about 10 MB. Write 20 MB and each file is about 100 KB.

Two tools control it:

- **coalesce(n)** merges partitions down to n **without a shuffle**. It is cheap, but it also reduces the parallelism of the stage that computes the data, since that stage now runs with n tasks.
- **repartition(n)** does a full shuffle into n evenly sized partitions. It costs a shuffle but keeps the upstream stage parallel and produces even files.

A common target is files between roughly 128 MB and 1 GB: large enough that listing and opening files is a small part of the read, small enough that a read still splits into many tasks. For 2 GB of output, 2 to 16 files is sensible; 200 is wasteful; 1 makes the next read single-threaded unless the format is splittable.

Spark also has option("maxRecordsPerFile", n), which caps the rows per file, useful as a safety net when partitions are uneven.`,
        check: { q: 'A job writes its final result with mode("overwrite") and partitionBy("date") to a path holding 365 dates, but the DataFrame contains only yesterday. With default settings, what remains afterwards?', options: ['All 365 dates, with only yesterday\'s partition replaced by the new data', 'Only yesterday: static overwrite deletes every partition first', 'Nothing at all, because the write fails when the dates do not match', 'Two copies of yesterday, the old one and the new one side by side'], answer: 1, why: 'The default partitionOverwriteMode is static, which clears the whole output path. Set it to dynamic to replace only the partitions in the DataFrame.' } },

      { h: 'Partitioned writes and partition pruning', md: `**partitionBy** splits the output into a directory per value of one or more columns, in a layout called Hive-style partitioning:

~~~text
s3://clinic/curated/labs/
    year=2025/month=5/part-00000-....snappy.parquet
    year=2025/month=5/part-00001-....snappy.parquet
    year=2025/month=6/part-00000-....snappy.parquet
~~~

The partition columns are removed from the files and encoded in the directory names. On read, Spark discovers them from the paths and adds them back as columns (inferring year and month as integers by default).

The pay-off is **partition pruning**. A query with WHERE year = 2025 AND month = 6 never lists or opens anything outside year=2025/month=6. In the explain() output, these appear as **PartitionFilters** on the scan, distinct from PushedFilters. With 36 months of data, a one-month query reads 1/36 of the files before any row-group statistics are even consulted.

Choosing partition columns is a trade-off:

- Partition by columns that are **frequently filtered** and of **low cardinality**: date (or year and month), region, source system.
- Never partition by a high-cardinality column such as patient_id or order_id. 5 million patients means 5 million directories, each with a tiny file.
- Aim for each partition to hold at least a few hundred megabytes; smaller partitions mean many small files.

**The small-files trap.** With partitionBy, every task writes one file **for each partition value it holds**. Say a job's last stage has 200 tasks and the data covers 365 dates spread across all of them. Each task holds rows for all 365 dates, so the write creates up to 200 x 365 = **73,000 files**. For 73 GB of output that is about 1 MB per file, which is slow to write, slow to list in object storage, and slow to read.

The fix is to arrange rows so that each date sits in few tasks before writing:

~~~python
(labs.repartition("year", "month")       # all rows of one month go to one task
     .sortWithinPartitions("patient_id")  # cluster rows so min/max stats help patient filters
     .write.mode("overwrite")
     .option("maxRecordsPerFile", 5_000_000)
     .partitionBy("year", "month")
     .parquet("s3://clinic/curated/labs/"))
~~~

Now each month is written by one task, so file count is roughly one per month (plus splits from maxRecordsPerFile for large months). A month with very many rows can become a straggler, which is why the cap on records per file, or repartitioning by month plus a salt column, is used for skewed data.`,
        figure: { svg: `<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-size="13" fill="none" stroke="currentColor"><rect x="20" y="20" width="170" height="34" rx="5" fill="var(--fig-soft)"/><text x="105" y="42" text-anchor="middle" fill="currentColor" stroke="none">labs/</text><rect x="230" y="70" width="140" height="34" rx="5" fill="var(--fig-soft)"/><text x="300" y="92" text-anchor="middle" fill="currentColor" stroke="none">year&#61;2024/</text><rect x="230" y="170" width="140" height="34" rx="5" fill="var(--fig-soft)"/><text x="300" y="192" text-anchor="middle" fill="currentColor" stroke="none">year&#61;2025/</text><rect x="420" y="40" width="200" height="30" rx="5" fill="var(--fig-soft)" stroke-dasharray="4 3"/><text x="520" y="60" text-anchor="middle" fill="currentColor" stroke="none">month&#61;11/ skipped</text><rect x="420" y="80" width="200" height="30" rx="5" fill="var(--fig-soft)" stroke-dasharray="4 3"/><text x="520" y="100" text-anchor="middle" fill="currentColor" stroke="none">month&#61;12/ skipped</text><rect x="420" y="140" width="200" height="30" rx="5" fill="var(--fig-soft)" stroke-dasharray="4 3"/><text x="520" y="160" text-anchor="middle" fill="currentColor" stroke="none">month&#61;5/ skipped</text><rect x="420" y="180" width="200" height="30" rx="5" fill="var(--fig-accent)"/><text x="520" y="200" text-anchor="middle" fill="#fff" stroke="none">month&#61;6/ read</text><rect x="420" y="220" width="200" height="30" rx="5" fill="var(--fig-soft)" stroke-dasharray="4 3"/><text x="520" y="240" text-anchor="middle" fill="currentColor" stroke="none">month&#61;7/ skipped</text><path d="M105 54 V87 H228"/><path d="M105 87 V187 H228"/><path d="M370 87 H395 V55 H418"/><path d="M395 87 V95 H418"/><path d="M370 187 H395 V155 H418"/><path d="M395 187 V195 H418"/><path d="M395 195 V235 H418"/><text x="20" y="280" fill="currentColor" stroke="none">WHERE year = 2025 AND month = 6: only one directory is listed and read (PartitionFilters).</text></svg>`, caption: 'Hive-style partitioned layout. Partition values live in directory names, so a filter on partition columns skips whole directories before any file is opened.' },
        check: { q: 'A final stage of 50 tasks writes data covering 30 dates with partitionBy("date"), and every task holds rows of every date. How many files are written, and what is the standard fix?', options: ['30 files, one per date, so there is nothing to fix', '1,500 files; repartition by date before writing', '50 files, one per task; use coalesce(1) to merge', '80 files; increase the number of shuffle partitions'], answer: 1, why: 'Each task writes one file per date it holds: 50 x 30 = 1,500. Repartitioning by the partition column puts each date in one task, giving about 30 files.' } },
    ],
    caseStudy: { title: 'Turning ICU monitor feeds into a queryable archive', domain: 'medicine', md: `A hospital's 200 intensive care beds each send one record per second from bedside monitors: heart rate, oxygen saturation, systolic and diastolic blood pressure, respiratory rate and temperature. The feed lands in cloud storage as JSON Lines, one directory per day. Clinical researchers want to query months of history, typically "one bed, one week" or "all beds, one vital sign, one month".

**The raw volume.** 200 beds x 86,400 seconds = **17,280,000 records per day**. A typical record looks like {"bed":"ICU-017","ts":"2025-03-01T14:05:09Z","hr":88,"spo2":97,"sbp":121,"dbp":74,"rr":16,"temp":37.1}, which is 102 characters plus a newline, 103 bytes. That is 17,280,000 x 103 bytes, about **1.78 GB per day** of JSON, or about 650 GB per year.

**The columnar estimate.** In Parquet, before compression, the six vitals as 4-byte floats take 24 bytes per row, the timestamp 8 to 12 bytes depending on the timestamp type, and the bed id a byte or less thanks to dictionary encoding over 200 values (8 bits). Call it about 36 bytes per row, so 17,280,000 x 36 bytes is about **0.62 GB per day** before Snappy compression, roughly a third of the JSON, and a query that needs only heart rate reads a small fraction of even that.

**The write design.** The daily ingestion job reads the day's JSON with an explicit schema (no inference pass over 1.78 GB), parses ts into a timestamp, and writes Parquet partitioned by date. Two choices matter:

- **Not by bed.** 200 beds x 365 days would be 73,000 directories per year, each with about 3 MB per day. Instead, the job sorts within each day by bed and timestamp, so each row group covers a narrow range of beds and the min/max statistics let a one-bed query skip most of each day's file.
- **File count.** The job's last stage has 200 shuffle partitions, which would write 200 files of about 3 MB per day. The team repartitions the day into 5 files: 0.62 GB / 5 is about 125 MB each, inside the usual target range.

**The query.** One bed for one week now reads 7 date partitions out of 365 (partition pruning), and within each, only the row groups whose bed range includes that bed (row-group skipping), and only the needed columns (column pruning). The three mechanisms multiply.

**Data quality.** Monitors occasionally send truncated lines. The job reads in PERMISSIVE mode with a corrupt-record column, writes bad lines to a quarantine path, and fails if more than 0.1 percent of a day's records are corrupt, a threshold the clinical engineering team chose. Silent drops would bias exactly the periods (alarms, transfers) researchers care about most.` },
    mistakes: [
      'Relying on inferSchema or JSON inference in production. It costs an extra pass and can guess wrong types; supply an explicit schema and check printSchema().',
      'Using DROPMALFORMED or default PERMISSIVE without counting bad rows. Capture corrupt records in a column, count them, and fail above a threshold.',
      'Partitioning by a high-cardinality column such as patient_id. Partition by low-cardinality, frequently filtered columns like date, and use sorting plus Parquet statistics for the rest.',
      'Writing partitioned output straight after a 200-partition shuffle, producing tasks x values tiny files. Repartition by the partition columns, or coalesce, before writing.',
      'Running mode("overwrite") on a partitioned path with static partition overwrite, which deletes partitions you did not mean to touch. Use dynamic partition overwrite or a transactional table format.',
      'Accepting a single huge gzip file and processing it as is. It reads with one task; convert it once to splittable Parquet with a repartition.',
    ],
    interview: [
      { q: 'Why is Parquet usually preferred to CSV for analytical workloads?', a: 'Parquet is columnar, so queries read only the needed columns. It stores typed data with the schema in the footer, so there is no inference or text parsing. It encodes columns efficiently (dictionary, run-length, bit-packing) and compresses each column chunk. And it keeps min/max statistics per row group, which enables predicate pushdown to skip data. CSV has none of these, and must be read and parsed row by row.' },
      { q: 'What is the difference between partitionBy on write and repartition?', a: 'repartition changes how rows are distributed across in-memory partitions and tasks, with a shuffle. partitionBy on the writer changes the directory layout on disk, creating a directory per value of the partition columns. They are often used together: repartition by the partition columns so that each value is held by few tasks, then partitionBy so the files land in the right directories without creating tasks x values small files.' },
      { q: 'What is partition pruning and how is it different from predicate pushdown?', a: 'Partition pruning skips whole directories based on filters on partition columns, using only the directory names, before any file is opened; it shows as PartitionFilters in the plan. Predicate pushdown hands filters on regular columns to the file reader, which uses row-group statistics to skip parts of files that are opened; it shows as PushedFilters. Both reduce bytes read, and they work together.' },
      { q: 'How do you control the number of output files, and what is the trade-off between coalesce and repartition?', a: 'Each task writes at least one file, so you control files by controlling the partitions of the final stage. coalesce(n) merges partitions without a shuffle, which is cheap but lowers the parallelism of the stage computing the data. repartition(n) shuffles into n even partitions, costing a shuffle but keeping upstream parallelism and producing even files. maxRecordsPerFile caps file size as a safety net.' },
      { q: 'Your job reads one 30 GB .csv.gz file and is slow even on a big cluster. Why?', a: 'Gzip is not splittable, so the whole file is one partition read by one task on one core. I would read it once, repartition, and write Parquet so later steps and jobs run in parallel, and ask the producer to send many smaller files or a splittable format.' },
      { q: 'How do you handle malformed records when reading CSV or JSON?', a: 'Choose the mode deliberately. In production I use PERMISSIVE with an explicit schema that includes a corrupt-record column, then route rows with a non-null corrupt value to a quarantine location, count them, and fail the job if they exceed an agreed threshold. FAILFAST is good for inputs that must be perfect; DROPMALFORMED hides data loss and I avoid it.' },
    ],
    keyPoints: [
      'Read and write through one API: format, options, schema, then load or save. Writes produce directories of part files.',
      'CSV and JSON carry no reliable types; inference costs an extra pass and can be wrong, so pass explicit schemas.',
      'Parquet is columnar, typed, encoded, compressed and has row-group min/max statistics, enabling column pruning and predicate pushdown.',
      'Gzip text files are not splittable: one file, one task. Convert to Parquet early.',
      'Each task writes at least one file; with partitionBy, one per partition value it holds. Repartition by the partition columns before writing.',
      'Partition by low-cardinality, frequently filtered columns such as date; partition pruning then skips whole directories.',
      'Overwrite on partitioned data is static by default and deletes all partitions; use dynamic mode or a transactional table format.',
    ],
    quiz: [
      { q: 'A department column with 12 distinct values over 1,000,000 rows is dictionary-encoded in Parquet. About how much space do the per-row indices take before compression?', options: ['12 MB', '1 MB', '500 KB', '12 bytes'], answer: 2, why: '12 values need 4 bits per index; 1,000,000 x 4 bits = 4,000,000 bits = 500,000 bytes.' },
      { q: 'Which of these inputs produces the most read tasks with default settings?', options: ['One 4 GB .csv.gz file', 'One 4 GB uncompressed CSV file', 'One 4 GB JSON file read with multiLine=true', 'All produce the same number'], answer: 1, why: 'The uncompressed CSV splits into about 32 partitions of 128 MB. The gzip file and the multi-line JSON file are each read whole by one task.' },
      { q: 'A table is partitioned by date. Which query benefits from partition pruning?', options: ['WHERE patient_id = "P01" AND cost > 100 AND ward = "A"', 'WHERE date BETWEEN "2025-06-01" AND "2025-06-07"', 'WHERE cost > 100, which is very selective on this table', 'SELECT COUNT(*) with no filter, which reads only metadata'], answer: 1, why: 'Only filters on the partition column can skip directories. Filters on other columns may use row-group statistics but not pruning.' },
      { q: 'You write 3 GB with partitionBy("country") from a stage of 200 tasks, each holding rows from all 40 countries. What is the problem?', options: ['Up to 8,000 small files of about 375 KB each', 'The write fails, because 200 tasks is too many', 'Only 40 files are written, which are too large', 'Country cannot be used as a partition column'], answer: 0, why: '200 tasks x 40 values = 8,000 files; 3,000 MB / 8,000 is about 0.375 MB each. Repartition by country first.' },
      { q: 'What does coalesce(4) before a write do that repartition(4) does not?', options: ['It shuffles the rows evenly across the four new partitions before writing them', 'It merges partitions without a shuffle, which also limits the upstream parallelism', 'It sorts the output rows by the partition key so that each written file is in order', 'It writes four separate directories instead of four files in one directory'], answer: 1, why: 'coalesce merges existing partitions without moving data across the network, so the stage runs with 4 tasks. repartition shuffles and keeps upstream parallelism.' },
      { q: 'Why are Parquet min/max statistics nearly useless for a filter on a column whose values are randomly spread across the file?', options: ['Parquet only stores statistics for string columns, never for numbers', 'Each row group spans almost the whole range, so none can be skipped', 'Parquet does not store any statistics unless you ask for them by hand', 'Statistics are only used when the file is read as CSV, not as Parquet'], answer: 1, why: 'Skipping needs row groups whose ranges exclude the predicate. Sorting or clustering on the column before writing makes the ranges narrow.' },
      { q: 'Which save mode is the default for df.write?', options: ['overwrite (replace whatever is there)', 'append (add to whatever is there)', 'errorifexists (fail if data exists)', 'ignore (do nothing if data exists)'], answer: 2, why: 'By default Spark refuses to write to an existing path, which protects data from accidental overwrites.' },
    ],
    practice: {
      type: 'code',
      prompt: `PySpark does not run in the browser, so this exercise models a partitioned write with **pandas**. A DataFrame named **readings** is preloaded with columns year, month, unit, value and **task** (which of 4 write tasks currently holds the row, like the partition it sits in at the end of a Spark stage).

1. Write **partition_layout(df, cols)** returning a dict that maps each Hive-style partition path to its row count, for example {'year=2025/month=3': 210, ...}. Join "column=value" pieces with "/" in the order given by cols.

2. Write **prune(paths, **filters)** that takes a list of such paths and equality filters (for example prune(paths, year=2025, month=4)) and returns the paths that match every filter, in their original order. With no filters, return all paths. Compare values as strings, as Spark does when reading directory names.

3. Write **count_output_files(df, task_col, cols)**: the number of files Spark would write with partitionBy(*cols), which is the number of distinct (task, partition value) combinations present in the data.

Hint: groupby(...).size() gives counts per combination. Be careful that grouping by a single column can return plain values rather than tuples as keys.`,
      setup: `import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 600
_dates = rng.choice(3, n)
readings = pd.DataFrame({
    'year': np.where(_dates == 2, 2024, 2025),
    'month': np.array([3, 4, 12])[_dates],
    'unit': rng.choice(['icu', 'ward'], n),
    'value': rng.normal(100, 15, n).round(1),
    'task': np.arange(n) % 4,
})
`,
      starter: `def partition_layout(df, cols):
    # wrong: counts rows per task, not per partition directory
    return {f'task={t}': int(c) for t, c in df['task'].value_counts().items()}

def prune(paths, **filters):
    return paths

def count_output_files(df, task_col, cols):
    return df[task_col].nunique()
`,
      tests: `small = pd.DataFrame({'year': [2025, 2025, 2025, 2024], 'month': [3, 3, 4, 12], 'task': [0, 1, 1, 1], 'v': [1, 2, 3, 4]})
lay = partition_layout(small, ['year', 'month'])
assert lay == {'year=2024/month=12': 1, 'year=2025/month=3': 2, 'year=2025/month=4': 1}, lay
paths = sorted(lay)
assert prune(paths, year=2025) == ['year=2025/month=3', 'year=2025/month=4']
assert prune(paths, year=2025, month=4) == ['year=2025/month=4']
assert prune(paths, month=7) == []
assert prune(paths) == paths
assert count_output_files(small, 'task', ['year', 'month']) == 4
assert count_output_files(small, 'task', ['year']) == 3
big = partition_layout(readings, ['year', 'month'])
assert sum(big.values()) == len(readings)
assert set(big) == {'year=2025/month=3', 'year=2025/month=4', 'year=2024/month=12'}
assert partition_layout(readings, ['unit']).keys() == {'unit=icu', 'unit=ward'}
assert count_output_files(readings, 'task', ['year', 'month']) == 12, 'every task holds every month'
fixed = readings.assign(task=readings['month'].map({3: 0, 4: 1, 12: 2}))
assert count_output_files(fixed, 'task', ['year', 'month']) == 3, 'after repartitioning by month'
print('All tests passed!')
`,
    },
    reading: [
      { title: 'Dremel: Interactive Analysis of Web-Scale Datasets', by: 'Sergey Melnik et al., VLDB 2010', note: 'The columnar storage design for nested data that Parquet is based on.' },
      { title: 'Designing Data-Intensive Applications', by: 'Martin Kleppmann (O\'Reilly, 2017)', note: 'Chapter 3 explains column-oriented storage, compression and why it suits analytics.' },
      { title: 'Apache Parquet documentation: File Format', by: 'The Apache Parquet project', note: 'Row groups, column chunks, pages, encodings and statistics, from the source.' },
      { title: 'Apache Spark documentation: Data Sources', by: 'The Apache Spark project', note: 'Options for CSV, JSON and Parquet, save modes, partition discovery and partitioned writes.' },
    ],
  },
};
