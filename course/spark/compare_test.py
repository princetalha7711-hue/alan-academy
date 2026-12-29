"""Run the same small programs in real Spark and in minispark, and compare what they give.

    /home/claude/vs/bin/python compare_test.py          real Spark (one process), then minispark, then the comparison
    ... compare_test.py group join                      only programs whose name starts with one of these words
    ... compare_test.py --run mini|real out.json        one side only (used by this script and by the browser test)

A program is plain PySpark text. What is compared: everything it prints, and the value of `r` if it sets it: a DataFrame
(column names, types, NULL flags, rows and the text of show()), an RDD (its partitions) or any Python value. An error is
compared by its class and its error condition. Marks after the name: `~` rows in any order, `!` an error is expected,
`?` Spark can do it, but minispark must refuse it with NotImplementedError."""
import contextlib, io, json, math, os, re, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
START = """
from pyspark.sql import SparkSession, functions as F, Window, Row
from pyspark.sql.types import *
from pyspark.sql.functions import col, lit, when, udf, broadcast
from pyspark import StorageLevel
import datetime as dt, math
from decimal import Decimal
sc = spark.sparkContext
d = spark.createDataFrame([(1, "a", 2.0), (2, "b", 3.0), (3, "a", None), (4, "c", 1.5), (5, "b", 7.0)], ["id", "k", "v"])
e = spark.createDataFrame([("a", "Ali"), ("b", "Bo"), ("z", "Zoe"), (None, "No")], ["k", "name"])
s = spark.createDataFrame([(1, "north", "pen", 10, 1.25, dt.date(2024, 1, 31)), (2, "south", "ink", 5, 8.5, dt.date(2024, 2, 1)), (3, "north", "ink", None, 8.5, dt.date(2024, 2, 29)), (4, None, "pen", 7, 1.25, None), (5, "west", "cup", 7, None, dt.date(2023, 12, 25)), (6, "south", "pen", 3, 1.1, dt.date(2024, 1, 31))], "id int, area string, item string, qty int, price double, day date")
t = spark.createDataFrame([("Anna Lee", " x ", "2024-03-05", "12"), ("bob", "", "2024-12-31", "7"), (None, None, None, None), ("Zoë", "a,b,c", "1999-01-01", "-3")], ["name", "txt", "day", "num"])
for x, n in ((d, "d"), (e, "e"), (s, "s"), (t, "t")): x.createOrReplaceTempView(n)
"""
CASES = {}
VERSION = "2"   # change this when the form of the saved answers changes
def case(text):
    """Programs in one text; a line `## name marks` starts each one."""
    for part in re.split(r"^## ", text, flags=re.M)[1:]:
        head, body = part.split("\n", 1); assert head not in CASES, head; CASES[head.strip()] = body.strip()
def many(name, lines, form="r = {}"):   # one program for each line
    for i, x in enumerate(filter(None, map(str.strip, lines.strip().splitlines()))): CASES[f"{name} {i + 1}: {x[:70]}"] = form.format(x)
# ---------------------------------------------------------------- lesson 1 and 2: RDDs
case(r'''
## rdd basics
r = sc.parallelize(range(10), 3)
print(r.getNumPartitions(), r.glom().collect(), r.count(), r.sum(), r.first(), r.take(4), r.max(), r.min(), r.isEmpty())
print(r.map(lambda x: x * 2).filter(lambda x: x > 5).collect(), r.reduce(lambda a, b: a + b), r.top(2), r.takeOrdered(2), r.takeOrdered(2, key=lambda x: -x))
print(r.mean(), r.stdev(), r.variance(), r.sampleStdev(), r.stats())
## rdd list partitions
for n in (0, 1, 5, 9, 10, 11): print([sc.parallelize(list("abcdefghijk")[:n], k).glom().collect() for k in (1, 2, 3, 4)])
## rdd words
w = sc.parallelize(["to be or not to be", "that is the question", "to do", "is it"], 2)
c = w.flatMap(lambda x: x.split()).map(lambda x: (x, 1)).reduceByKey(lambda a, b: a + b)
print(c.collect(), c.glom().collect(), c.getNumPartitions())
print(c.sortBy(lambda x: (-x[1], x[0])).collect(), c.sortByKey().glom().collect(), c.sortByKey(ascending=False).take(3))
r = c.sortBy(lambda x: x[1], ascending=False, numPartitions=3)
## rdd keys
p = sc.parallelize([("a", 1), ("b", 2), ("a", 3), ("c", 4), ("b", 5), (None, 6), ((1, "x"), 7), (2.5, 8)], 2)
print(p.groupByKey().mapValues(list).collect(), p.mapValues(lambda v: v * 2).collect(), p.keys().collect(), p.values().collect())
q = sc.parallelize([("a", "x"), ("c", "y"), ("d", "z"), ("a", "w")])
print(p.join(q).collect(), p.leftOuterJoin(q).collect(), p.rightOuterJoin(q).collect(), p.fullOuterJoin(q).collect())
print(p.subtractByKey(q).collect(), p.countByKey(), p.collectAsMap(), p.lookup("a"))
print(p.aggregateByKey((0, 0), lambda a, v: (a[0] + v, a[1] + 1), lambda a, b: (a[0] + b[0], a[1] + b[1])).collect(), p.foldByKey(0, lambda a, b: a + b).collect())
print([(k, [list(x) for x in v]) for k, v in p.cogroup(q).collect()])
r = p.partitionBy(4)
## rdd sets
a, b = sc.parallelize([1, 2, 3, 3, 4], 2), sc.parallelize([3, 4, 5], 2)
print(a.union(b).glom().collect(), a.distinct().collect(), a.intersection(b).collect(), a.subtract(b).collect(), sorted(a.cartesian(b).collect()), a.zipWithIndex().collect(), a.countByValue())
print(a.keyBy(lambda x: x % 2).collect(), a.groupBy(lambda x: x % 2).mapValues(sorted).collect(), a.zip(a.map(str)).collect(), a.fold(0, lambda x, y: x + y), a.aggregate(0, lambda x, y: x + y, max))
print(a.mapPartitions(lambda it: [sum(it)]).collect(), a.mapPartitionsWithIndex(lambda i, it: [(i, list(it))]).collect(), a.coalesce(1).glom().collect(), sc.parallelize(range(12), 6).coalesce(4).glom().collect())
## rdd repartition
r = sc.parallelize(range(60), 3).repartition(4)
## rdd sample
print(sc.parallelize(range(50), 2).sample(False, 0.3, 7).collect())
## rdd big sort
r = sc.parallelize([(x * 7919) % 1009 for x in range(300)], 3).sortBy(lambda x: x)
## rdd lazy
seen = sc.accumulator(0)
def f(x): seen.add(1); return x + 1
m = sc.parallelize(range(8), 4).map(f); print(seen.value); m.count(); print(seen.value); m.count(); print(seen.value); m.take(1); print(seen.value)
## rdd cache
seen = sc.accumulator(0)
def f(x): seen.add(1); return x + 1
m = sc.parallelize(range(8), 4).map(f).cache(); m.count(); m.count(); print(seen.value, m.is_cached); m.unpersist(); m.count(); print(seen.value, m.is_cached)
## rdd error!
sc.parallelize([1, 0]).map(lambda x: 1 / x).collect()
## rdd error late
m = sc.parallelize([1, 0]).map(lambda x: 1 / x); print("no error yet")
## rdd empty reduce!
sc.parallelize([]).reduce(lambda a, b: a)
## rdd empty first!
sc.parallelize([]).first()
## rdd to dataframe
r = sc.parallelize([(1, "a"), (2, "b")]).toDF(["n", "s"])
## rdd rows to dataframe
r = spark.createDataFrame(sc.parallelize([Row(a=1, b="x"), Row(a=2, b=None)]))
## rdd of dataframe
print(d.rdd.map(lambda x: (x.k, x.v or 0)).reduceByKey(lambda a, b: a + b).collect(), d.rdd.getNumPartitions(), d.rdd.first())
## rdd text file
open("w.txt", "w").write("one two\nthree\n\nfour five six\n"); x = sc.textFile("w.txt"); print(x.collect(), x.count(), x.getNumPartitions(), x.glom().collect())
sc.parallelize(["a", "b"]).saveAsTextFile("out"); print(sorted(sc.textFile("out").collect()))
## rdd broadcast
b = sc.broadcast({"a": 1}); print(sc.parallelize(["a", "b"]).map(lambda x: b.value.get(x)).collect())
# ---------------------------------------------------------------- lesson 3: DataFrames
## create names
r = spark.createDataFrame([(1, "a", 2.5, True, None), (2, "b", None, False, "z")], ["i", "s", "f", "b", "n"]); r.printSchema()
## create types
r = spark.createDataFrame([(1, Decimal("1.5"), dt.date(2024, 1, 2), dt.datetime(2024, 1, 2, 3, 4, 5, 600), [1, 2], {"a": 1}, (1, "x"), b"ab")], ["i", "dec", "da", "ts", "arr", "m", "st", "bin"]); r.printSchema()
## create ddl
r = spark.createDataFrame([(1, 2.0, "x"), (None, None, None)], "a INT, b DOUBLE, c STRING"); print(r.schema, r.dtypes, r.columns, r)
## create struct type
sch = StructType([StructField("a", IntegerType(), False), StructField("b", ArrayType(StringType())), StructField("c", MapType(StringType(), LongType()))]).add("d", "float")
r = spark.createDataFrame([(1, ["x", None], {"k": 5}, 0.1)], sch); print(r.schema.simpleString(), sch["a"], sch.fieldNames(), len(sch), r.schema.json()); r.printSchema()
## create nested
r = spark.createDataFrame([((1, ("a", [1.5])),)], "s struct<x:int, y:struct<z:string, w:array<double>>>"); r.printSchema()
## create dicts
r = spark.createDataFrame([{"b": 1, "a": "x"}, {"a": "y", "c": 2.0}])
## create Row
r = spark.createDataFrame([Row(z=1, a="x"), Row(z=None, a="y")])
## create one type
r = spark.createDataFrame([1, 2, None], IntegerType())
## create mixed text
r = spark.createDataFrame([(1, "t"), ("b", 2.5), ("c", True)], ["x", "y"])
## create pandas
import pandas as pd
r = spark.createDataFrame(pd.DataFrame({"a": [1, 2, 3], "b": [1.5, None, 3.0], "c": ["x", None, "z"], "d": pd.to_datetime(["2024-01-01 00:00", "2024-02-01 10:30", None]), "e": [True, False, True]})); print(r.rdd.getNumPartitions())
## create pandas schema
import pandas as pd
r = spark.createDataFrame(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), "n double, s string")
## create empty
r = spark.createDataFrame([], "a int, b string")
## to pandas
r = s.withColumn("x", col("qty") > 5).withColumn("ts", col("day").cast("timestamp")).withColumn("f", lit(1.5).cast("float")).withColumn("n", lit(3)).toPandas()
## to pandas empty
r = d.filter("id > 100").toPandas()
## row object
x = Row(a=1, b="z"); P = Row("p", "q"); y = P(1, 2); print(x, x.a, x["b"], x[0], x.asDict(), "a" in x, len(x), y, x == (1, "z"), Row(1, 2)); print(d.first(), d.head(2), d.take(1), d.first().asDict(), tuple(d.first()), d.tail(1))
print(spark.createDataFrame([(1, (2, "a"))], "x int, s struct<b:int,c:string>").first().asDict(True))
## range
print(spark.range(5).collect(), spark.range(2, 9, 3).collect(), spark.range(0, 10, 1, 4).rdd.glom().collect()); r = spark.range(3)
## show wide
spark.createDataFrame([("x" * 30, "日本", "a\nb", 12345678901)], ["long", "wide", "line", "n"]).show(); spark.createDataFrame([("x" * 30, 1)], ["a", "b"]).show(truncate=False); d.show(2); d.show(1); d.show(0); d.show(3, truncate=2); d.show(5, vertical=True); d.show(2, vertical=True); spark.createDataFrame([], "a int").show(); d.filter("id>9").show(vertical=True)
## show values
spark.createDataFrame([(1e10, 1e-5, 123456.789, float("nan"), float("inf"), -0.0, 100.0, 1e7, 0.001, None)], "a double, b double, c double, d double, e double, f double, g double, h double, i double, j double").show()
spark.createDataFrame([([1, None], {"a": None}, (1, None), dt.datetime(2024, 1, 1, 10, 0, 0, 120000), Decimal("1.50"), True, bytearray(b"hi"))], "a array<int>, m map<string,int>, s struct<x:int,y:string>, t timestamp, d decimal(5,2), b boolean, y binary").show(truncate=False)
## select
r = d.select("id", col("k"), d.v, d["v"].alias("w"), (d.id * 2).alias("dbl"), "id")
## select star
r = d.select("*", (col("id") + 1).alias("n"))
## select list
r = d.select(["k", "id"]); print(d.select("ID", "K").columns)
## selectExpr
r = d.selectExpr("id", "id + 1 as n", "upper(k) as u", "v * 1.1", "case when v > 2 then 'big' else 'small' end size")
## names of columns
print(d.select(F.col('id')+1,-F.col('id'),F.col('id')==1,F.col('id')!=1,~(F.col('id')>1),(F.col('id')>1)&(F.col('k')=='a'),(F.col('id')>1)|(F.col('k')=='a'),F.col('k').isNull(),F.col('k').isNotNull(),F.col('k').isin('a','b'),F.col('id').between(1,2),F.when(F.col('id')>1,'x').otherwise('y'),F.when(F.col('id')>1,'x'),F.upper('k'),F.round('v',1),F.lit('q'),F.lit(None),F.lit(1.5),F.lit(True),F.col('k').like('a%'),F.col('k').rlike('a'),F.col('k').substr(1,2),F.concat('k',F.lit('-'),'k'),F.col('id').cast('string'),F.col('id').cast('string')+1,F.col('v')%2,F.col('v')**2,F.array('id','id'),F.struct('id','k'),F.col('k').startswith('a'),F.expr('id div 2'),F.coalesce('v',F.lit(0)),F.split('k',','),F.regexp_replace('k','a','b'),F.to_date(F.lit('2024-01-01')),F.lit(dt.date(2024,1,1)),F.lit(dt.datetime(2024,1,1,5)),F.length('k'),F.sqrt('v'),F.log('v'),F.exp('v'),F.ceil('v'),F.isnull('v'),F.isnan('v'),F.year(F.lit('2024-01-01')),F.col('k').contains('a'),F.trim('k'),F.nanvl('v',F.lit(1.0)),F.hash('id'),F.abs('v'),F.array('id')[0],F.struct('id')['id'],F.create_map('k','v')['a'],F.element_at(F.array('id'),1)).columns)
print(d.agg(F.sum('v'),F.countDistinct('k'),F.countDistinct('k','id'),F.count('*'),F.count('k'),F.count(F.lit(1)),F.mean('v'),F.avg('v'),F.stddev('v'),F.variance('v'),F.collect_list('k'),F.collect_set('k'),F.first('k'),F.first('k',True),F.last('k'),F.percentile_approx('v',0.5),F.max(F.col('id')*2),F.sum(F.when(F.col('id')>1,1).otherwise(0)),F.sum_distinct('id'),F.expr('count(distinct k)'),F.expr('sum(id) filter (where id>1)'),F.corr('id','v'),F.median('v'),F.max_by('k','v'),F.stddev_pop('v'),F.min('v')).columns)
print(d.select(F.count('id').over(Window.partitionBy('k')),F.lag('v').over(Window.partitionBy('k').orderBy(F.desc('id'))),F.sum('id').over(Window.orderBy('id').rowsBetween(-1,0)),F.row_number().over(Window.partitionBy('k').orderBy('id')),F.sum('id').over(Window.partitionBy('k').orderBy('id')),F.max('id').over(Window.orderBy('id').rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)),F.ntile(2).over(Window.orderBy('id')),F.rank().over(Window.orderBy('id')),F.dense_rank().over(Window.orderBy('id')),F.lead('id').over(Window.orderBy('id')),F.first('id').over(Window.orderBy('id'))).columns)
## column repr
print(col("id") == 1, ~(col("id") > 1), (col("id") > 1) & (col("k") == "a"), when(col("id") > 1, "x").otherwise("y"), F.sum("v").alias("x"), col("x").cast("int"), lit("a"), col("x").isNull(), col("x").desc(), F.upper("k"), F.row_number().over(Window.partitionBy("k").orderBy("v")), F.expr("a+1"), 1 - col("x"), col("x").isin(1, 2), lit(None), lit(1.5), col("x").like("a"), F.round("x", 2), d.k, d.k + 1)
## withColumn
r = d.withColumn("w", col("v") * 2).withColumn("id", col("id") + 100).withColumns({"a": lit(1), "b": col("k")})
## rename and drop
r = d.withColumnRenamed("id", "nr").withColumnRenamed("nope", "x").drop("v").withColumnsRenamed({"k": "kk"}); print(d.drop("id", "k").columns, d.drop(d.k).columns, d.drop("nope").columns, d.toDF("x", "y", "z").columns)
## filter
print([d.filter(c).count() for c in ("id > 2", col("k") == "a", (col("v") > 2) & (col("k") != "a"), "k in ('a','c')", "k like 'b%' or v is null", "not (v > 2)", "v <> 2", "id between 2 and 4")]); r = d.where(d.k.isin("a", "b") & d.v.isNotNull())
## order
r = d.orderBy("k", col("id").desc())
## order nulls
print([x.id for x in d.orderBy("v").collect()], [x.id for x in d.orderBy(col("v").desc()).collect()], [x.id for x in d.orderBy(col("v").asc_nulls_last()).collect()], [x.id for x in d.orderBy(F.desc_nulls_first("v")).collect()], [x.id for x in d.sort("k", "v", ascending=[False, True]).collect()], [x.id for x in d.orderBy("k", ascending=False).collect()], [x.id for x in d.orderBy(-col("id")).collect()])
## order missing column
r = d.select("id").orderBy("v"); print(d.select("id").filter(d.v > 2).collect())
## limit
print(d.limit(3).collect(), d.limit(0).collect(), d.orderBy(col("id").desc()).limit(2).collect(), d.limit(3).count(), d.limit(2).filter("id > 1").collect())
## distinct~
r = d.select("k").union(d.select("k")).distinct()
## dropDuplicates
r = d.dropDuplicates(["k"]).orderBy("k"); print(d.dropDuplicates().count(), d.union(d).dropDuplicates().count(), d.drop_duplicates(["k"]).count())
## union types
r = d.select("id").union(spark.range(2).select((col("id") + 0.5).alias("x"))); print(spark.range(1).union(spark.sql("select '7' a")).collect())
## unionByName
r = d.unionByName(d.select("v", "k", "id")); print(d.unionByName(e, allowMissingColumns=True).collect())
## intersect and subtract~
r = d.select("k").intersect(e.select("k")).union(d.select("k").subtract(e.select("k")))
## count and empty
print(d.count(), d.isEmpty(), d.filter("id > 9").isEmpty(), d.filter("false").count(), d.select("k").count())
## partitions
print(d.rdd.getNumPartitions(), d.repartition(3).rdd.getNumPartitions(), d.coalesce(1).rdd.getNumPartitions(), d.repartition(4, "k").rdd.getNumPartitions(), d.groupBy("k").count().rdd.getNumPartitions(), d.orderBy("id").rdd.getNumPartitions(), d.union(d).rdd.getNumPartitions(), d.coalesce(9).rdd.getNumPartitions(), d.repartition("k").rdd.getNumPartitions(), spark.range(0, 9, 1, 3).rdd.getNumPartitions(), d.limit(2).rdd.getNumPartitions(), d.distinct().cache().rdd.getNumPartitions())
## partitions without AQE
spark.conf.set("spark.sql.adaptive.enabled", "false"); spark.conf.set("spark.sql.shuffle.partitions", 5)
print(d.groupBy("k").count().rdd.glom().collect(), d.repartition("k").rdd.glom().collect(), d.orderBy("id").rdd.glom().collect(), d.orderBy("k").rdd.glom().collect(), d.repartition(3, "id").rdd.glom().collect(), d.repartitionByRange(3, "id").rdd.glom().collect(), s.repartition(4, "day", "price", "qty").rdd.glom().collect())
print(spark.range(100).orderBy(-col("id")).rdd.map(lambda x: x.id).glom().collect(), d.join(e, "k").rdd.glom().collect())
## partition sizes
print(spark.range(50).repartition(4).rdd.glom().map(len).collect(), spark.range(7).repartition(3).rdd.glom().map(len).collect(), d.repartition(8).rdd.glom().map(len).collect())
## partition functions
r = spark.range(0, 6, 1, 3).select("id", F.spark_partition_id(), F.monotonically_increasing_id().alias("m"))
## cache
x = d.filter("id > 1").cache(); print(x.is_cached, x.count(), x.storageLevel, x.groupBy("k").count().orderBy("k").collect()); x.unpersist(); print(x.is_cached, d.persist(StorageLevel.MEMORY_ONLY).is_cached)
## views
d.createOrReplaceTempView("vv"); print(spark.table("vv").count(), spark.sql("select max(id) m from vv").collect(), spark.catalog.tableExists("vv"), spark.catalog.dropTempView("vv"), spark.catalog.tableExists("vv"))
## random numbers
r = d.select("id", F.rand(1), F.randn(5).alias("n")); print(spark.range(20).sample(fraction=0.4, seed=3).collect(), spark.range(20).sample(False, 0.4, 11).collect(), [x.collect() for x in spark.range(20).randomSplit([0.7, 0.3], seed=1)], [x.count() for x in d.randomSplit([1.0, 1.0, 2.0], 42)])
## transform and conf
print(d.transform(lambda x: x.limit(1)).collect(), spark.conf.get("spark.sql.shuffle.partitions"), spark.conf.get("spark.sql.nope", "x"), spark.version, sc.defaultParallelism)
# ---------------------------------------------------------------- errors
''')
many("error!", r'''
d.select("nope")
d.select("nope.x")
d.filter("nope > 1")
d["nope"]
d.nope
d.filter(col("k") == 1).collect()
d.select(col("k").cast("int")).collect()
d.select(col("id") / 0).collect()
d.select(col("v") / 0.0).collect()
d.select(col("id") % 0).collect()
d.select(col("id") + 9223372036854775807).collect()
spark.sql("select 2147483647 + 1").collect()
spark.sql("select cast(300 as tinyint)").collect()
spark.sql("select cast(1.5e20 as bigint)").collect()
spark.sql("select cast('x' as double)").collect()
spark.sql("select cast('maybe' as boolean)").collect()
spark.sql("select cast('2024-13-01' as date)").collect()
spark.sql("select cast('x' as timestamp)").collect()
spark.sql("select cast(12345.6 as decimal(4,1))").collect()
spark.sql("select -(-9223372036854775807 - 1)").collect()
spark.sql("select sum(x) from values (9223372036854775807), (1) as t(x)").collect()
spark.sql("select array(1,2)[5]").collect()
spark.sql("select element_at(array(1,2), 5)").collect()
spark.sql("select element_at(array(1,2), 0)").collect()
spark.sql("select to_date('2024/01/01')").collect()
spark.sql("select to_date('2024-01-01', 'dd/MM/yyyy')").collect()
spark.sql("select make_date(2024, 13, 1)").collect()
spark.sql("select k from")
spark.sql("selec 1")
spark.sql("select k frm d x y")
spark.sql("select * from nosuch")
spark.sql("select k, v from d group by k")
spark.sql("select upper(k, 2) from d")
spark.sql("select k from d order by 3")
spark.sql("select k from d where sum(v) > 1")
spark.sql("select sum(sum(v)) from d")
spark.sql("select x.k from d x join d y on x.k = y.k where k = 'a'")
spark.sql("select row_number() over (partition by k) from d")
d.select("id", F.sum("v"))
d.groupBy("k").agg("v")
d.groupBy("k").sum("k")
d.filter("k")
d.filter(col("id") + 1)
d.select(col("id").cast("date"))
d.select(col("id") & col("k"))
d.select(~col("id"))
d.select(when(col("id"), 1))
d.withColumn("z", "k")
d.select(5)
F.upper(5)
d.union(e)
d.unionByName(e)
d.join(e, "id")
d.join(e, d.k == e.k, "sideways")
d.join(e, d.k == e.k).select("k")
d.join(d.filter("id > 1"), d.id > d.filter("id > 1").id)
d.dropDuplicates(["nope"])
s.select(F.sum("qty").over(Window.orderBy("day").rangeBetween(-30, 0)))
d.fillna(0, subset=["nope"])
d.limit(-1)
col("x") and col("y")
"a" in col("x")
bool(col("x"))
spark.createDataFrame([(1,), (2.5,)], ["x"])
spark.createDataFrame([(None,)], ["x"])
spark.createDataFrame([], ["x"])
spark.createDataFrame([("a",)], "x int")
spark.createDataFrame([(1,)], "x double")
spark.createDataFrame([(3000000000,)], "x int")
spark.createDataFrame([(None,)], "x int not null")
spark.createDataFrame([(1, 2)], "x int")
spark.createDataFrame([1, 2], ["x"])
spark.conf.get("spark.nope")
d.first().nope
d.select(F.explode("k"))
d.select(F.explode(F.array("id")), F.explode(F.array("id")))
d.select(F.array("id", "k", F.create_map("k", "v")))
d.toDF("a")
d.replace("a")
d.replace({"a": 1})
d.repartition(0)
d.select(F.row_number())
d.select(F.sum("v").over(Window.orderBy("id").rowsBetween(1, 0)))
d.select(col("k").substr(1, lit(2)))
d.select(F.regexp_extract("k", "(a)", 3)).collect()
spark.sql("select date_format(date'2024-01-01', 'YYYY')").collect()
''')
# ---------------------------------------------------------------- functions: one SQL expression in each line, on the tables d, s and t
FROM = {"d": r'''
id + 1, id - 0.5, id * v, id / 2, id % 2, -id, id div 2, 7 / 2, 7 % -3, -7 % 3, pmod(-7, 3), 2 + 3.5, 1.5 * 2.25, 10 / 3.0, cast(1 as decimal(10,2)) / 3
1.1 + 2.2, 1.1D + 2.2D, 1.10 = 1.1, 5 / 2.0, 1e3, 1L, 2S, 3.5F, 1.5BD, -5 div 2, 0.1 + 0.2 = 0.3, 3 * 1.05, id * 1.5, v * 1.5, 10 % 2.5
v = 2, v <=> null, v is null, v > 2 and k = 'a', v > 2 or k = 'a', not v > 2, null and false, null or true, null and true, v != 2, null = null, null <=> null, true and null
id in (1, 2), id in (1, null), v in (2.0, 3), k in ('a'), id not in (1, 2), id not in (1, null), v between 2 and 3, id not between 2 and 3
id = '1', '10' > 9, '2' + 1, '3' * 4, '1.5' + 1.0D, k || id, concat(k, id, v), '5' / 2, 1 = 1.0, 2 > 1.5
case when id < 3 then 'low' when id < 5 then 'mid' else 'high' end, case k when 'a' then 1 when 'b' then 2 end, if(id > 2, 1, 2.5), coalesce(null, v, 0), ifnull(v, -1), nvl(v, id), nvl2(v, 1, 0), nullif(k, 'a')
cast(v as int), cast(id as double), cast(v as string), cast(id as string), cast('12' as int), cast(' 12 ' as bigint), cast('1e3' as double), cast(true as int), cast(0 as boolean), cast('yes' as boolean), int('5'), double(3), string(1.50), cast(2.7 as int), cast(-2.7D as int)
try_cast('abc' as int), try_cast('3000000000' as int), try_cast(k as double), try_divide(1, 0), try_add(2147483647, 1), try_subtract(5, 2), try_multiply(3, 2), cast(1.005 as decimal(5,2)), cast('2.345' as decimal(5,2)), cast(1/3D as decimal(6,3))
round(2.5), round(-2.5D), round(v / 3, 2), round(1234.5678, -2), round(1234, -2), bround(2.5D), bround(3.5D), round(2.675D, 2), ceil(v), floor(v), ceil(2.1), floor(-2.1), ceil(id), round(id), round(1.005, 2), round(null)
abs(-3), abs(-2.5D), sqrt(16), exp(0), ln(1), log(10, 100), log10(1000), log2(8), log(-1), sqrt(-1), power(2, 10), pow(v, 2), sign(-3), signum(2.5), greatest(1, 5, 3), least(id, 2), greatest(v, 2.5), greatest(null, 1), cbrt(27), sin(0), degrees(3.14159D), isnan(v)
array(1, 2, 3), array(1, 2.5), array('a', null), size(array(1, 2)), array(5, 6)[1], array_contains(array(1, 2), 2), sort_array(array(3, null, 1)), sort_array(array('b', 'a'), false), array_max(array(1, 9)), array_min(array(3, 2)), array_distinct(array(1, 1, 2)), array_join(array('a', null, 'b'), '-'), array_join(array('a', null, 'b'), '-', '?'), element_at(array(1, 2), -1), slice(array(1, 2, 3, 4), 2, 2), size(null)
struct(id, k), struct(id, k).k, struct(id as a, 1 as b), named_struct('x', 1, 'y', 'z'), map('a', 1, 'b', 2), map('a', 1)['a'], map('a', 1)['z'], map_keys(map('a', 1)), map_values(map('a', 1)), flatten(array(array(1), array(2, 3))), sequence(1, 5), sequence(5, 1, -2), array_union(array(1, 2), array(2, 3)), array_except(array(1, 2), array(2)), array_intersect(array(1, 2), array(2)), get(array(1), 5), try_element_at(array(1), 5), reverse(array(1, 2)), array_position(array(3, 4), 4), array_remove(array(1, 2, 1), 1), concat(array(1), array(2, 3))
hash(id), hash(k), hash(v), hash(id, k, v), hash(cast(id as int)), hash(null), hash('hello world'), hash(true), hash(date'2024-01-01'), hash(timestamp'2024-01-01 00:00:00'), hash(1.5), hash(cast(1.5 as decimal(30,2))), hash(array(1, 2)), hash(cast(2.5 as float)), hash('é日本')
1 as a, a + 1 as b, 'x' 'y', "dq", 'it\'s', 'a\nb', r'a\d', `id`, d.id, true, null, date'2024-01-05', timestamp'2024-01-05 10:00:00'
5 & 3, 5 | 3, 5 ^ 1, bin(10), hex(255), format_number(1234567.891, 2), format_number(id, 0), format_string('%s has %d and %.2f', k, id, v + 0.0), md5('a'), sha2('a', 256), sha1('a'), 'abc' rlike 'b', 'a.c' like 'a_c', 'A' ilike 'a', '10%' like '10\\%'
''', "t": r'''
upper(name), lower(name), length(name), initcap(name), reverse(name), trim(txt), ltrim(txt), rtrim(txt), concat(name, '-', txt), concat_ws('-', name, txt, num), left(name, 2), right(name, 3), ascii(name)
substring(name, 1, 3), substring(name, -3, 2), substring(name, 0, 2), substring(name, 2), substr(name, 5, 100), instr(name, 'e'), locate('n', name), locate('n', name, 3), replace(name, 'n', 'm'), translate(name, 'ne', 'x'), lpad(num, 5, '0'), rpad(num, 4, '*'), lpad(name, 2, '0'), repeat(num, 2)
split(txt, ','), split(name, ''), split('a1b22c', '[0-9]+'), split('a,b,c', ',', 2), split(',a,,', ','), split_part('a.b.c', '.', 2), regexp_replace(name, '[aeiou]', '_'), regexp_replace(name, '(\\w)(\\w)', '$2$1'), regexp_extract(name, '^(\\w+)', 1), regexp_extract(name, 'zzz', 0), regexp_extract_all(day, '(\\d+)', 1), rlike(name, '^A')
startswith(name, 'A'), endswith(name, 'b'), contains(name, 'nn'), name like '%b%', name like '_ob', levenshtein(name, 'bob'), length(txt), txt = '', cast(num as int) + 1, num + 1, num > 5, sum(num) over ()
to_date(day), to_date(day, 'yyyy-MM-dd'), cast(day as date), year(day), month(day), day(day), dayofweek(day), dayofyear(day), weekofyear(day), quarter(day), last_day(day), date_add(day, 10), date_sub(day, 5), datediff('2024-12-31', day), add_months(day, 2), months_between('2024-12-31', day), trunc(day, 'month'), trunc(day, 'year'), trunc(day, 'week'), next_day(day, 'Mon'), weekday(day)
date_format(day, 'dd/MM/yyyy'), date_format(day, 'EEEE d MMMM yy'), date_format(day, 'EEE, MMM dd'), date_format(timestamp'2024-01-05 15:04:05.123', 'hh:mm a, HH:mm:ss.SSS'), date_format(day, 'D'), date_format(day, "yyyy 'year'"), unix_timestamp(day, 'yyyy-MM-dd'), from_unixtime(0), from_unixtime(86400, 'yyyy-MM-dd'), to_timestamp(day), to_timestamp('05/01/2024 10:30', 'dd/MM/yyyy HH:mm'), date_trunc('hour', timestamp'2024-01-05 15:04:05'), date_trunc('month', day), date_trunc('week', day)
to_date(day) + interval 1 day, to_date(day) - interval 1 month, to_timestamp(day) + interval 2 hours, to_date(day) + 1, date'2024-01-31' + interval 1 month, hour(timestamp'2024-01-05 15:04:05'), minute(timestamp'2024-01-05 15:04:05'), second(timestamp'2024-01-05 15:04:05'), cast(timestamp'2024-01-05 15:04:05' as date), cast(to_date(day) as timestamp), cast(timestamp'1970-01-02' as bigint), extract(year from to_date(day)), make_date(2024, 2, 29), sequence(date'2024-01-30', date'2024-02-02'), dayname(to_date(day)), monthname(to_date(day))
try_to_timestamp('x'), try_to_timestamp('2024-01-01', 'yyyy-MM-dd'), cast('2024-1-5' as date), cast('2024' as date), cast('2024-01-05 10:11:12.5' as timestamp), cast('2024-01-05T10:00:00Z' as timestamp), cast('2024-01-05 10:00:00+02:00' as timestamp), to_date(day) = '2024-03-05', to_date(day) > date'2000-01-01'
'''}
for _t, _x in FROM.items(): many(f"sql {_t}", _x, f"r = spark.sql(r'''select {{}} from {_t}''')")
many("python function", r'''
d.select(F.upper("k"), F.lit(5), F.lit(2**40), F.lit([1, 2]), F.lit(dt.date(2024, 1, 1)), F.concat_ws("-", "k", "id"), F.substring("k", 1, 1), F.lpad("k", 3, "*"), F.round(col("v") / 3, 2), F.pow("v", 2), F.greatest("id", "v"), F.round(F.log(2.0, "v"), 9))
d.select(col("v") ** 2, 2 ** col("id"), 10 / col("id"), 10 % col("id"), 1 - col("id"), col("k").eqNullSafe(None), col("k").substr(1, 1), col("id").bitwiseAND(1), col("k").contains("a"), col("k").endswith("b"), col("id").between(2, 3))
d.select(F.when(col("v") > 5, "big").when(col("v") > 2, "mid").otherwise("small").alias("size"), F.coalesce("v", F.lit(0)).alias("z"), F.expr("id * 2 + 1"), F.isnull("v"), F.nanvl("v", F.lit(0.0)))
s.select(F.year("day"), F.date_add("day", 1), F.date_add("day", "qty"), F.datediff(F.lit("2024-12-31"), "day"), F.date_format("day", "yyyy-MM"), F.trunc("day", "month"), F.months_between(F.lit(dt.date(2024, 6, 1)), "day"), F.add_months("day", 1), F.dayofweek("day"))
s.select(F.struct("id", "area").alias("x"), F.array("qty", "id").alias("a"), F.create_map("item", "price").alias("m")).select("x.id", col("x.area"), col("x")["id"], col("a")[0], col("a").getItem(1), col("m")["pen"], col("m").getItem("ink"), "x.*", F.size("a"), F.map_keys("m"))
d.select("id", F.explode(F.array("id", "v")))
d.select("id", F.explode(F.array(F.lit("p"), F.lit("q"))).alias("x"), "k")
d.select("k", F.posexplode(F.split(F.lit("a b"), " ")))
d.select("id", F.explode(F.create_map("k", "id")))
d.select("id", F.explode_outer(when(col("id") > 3, F.array("k"))).alias("x"))
d.select("id", F.explode(when(col("id") > 3, F.array("k"))))
t.select(F.split("txt", ",").alias("p")).select(col("p")[0], F.size("p"), F.explode("p").alias("one"))
t.select(F.regexp_replace("name", "[A-Z]", "#"), F.regexp_extract("name", r"(\w+) (\w+)", 2), F.initcap("name"), F.translate("name", "abc", "xyz"), F.trim("txt"), F.split("txt", ",", 2), F.length("txt"), F.instr("name", "o"))
d.select(udf(lambda x: x.upper())("k"), udf(lambda x: x * 2, "int")("id"), udf(lambda x: None if x is None else x + 0.5, DoubleType())("v"), udf(lambda a, b: f"{a}-{b}", StringType())("k", "id"), udf(lambda x: [x, x], ArrayType(LongType()))("id"))
d.select(udf(lambda x: x, "string")("id"), udf(lambda x: x, "int")("v"), udf(lambda x: x, "double")("id"), udf(lambda x: x > 1, "string")("id"), udf(lambda x: x > 1, "boolean")("id"), udf(lambda x: (x, "q"), "a int, b string")("id"), udf(lambda x: {"a": x}, "map<string,int>")("id"))
d.filter(udf(lambda x: x in ("a", "b"), "boolean")("k")).withColumn("n", udf(len, "int")("k"))
d.orderBy(F.desc("k"), F.asc("id"))
s.select("id", F.to_date(F.lit("05-02-2024"), "dd-MM-yyyy"), F.to_timestamp(F.lit("2024-01-01 10:00:00")), F.hour(F.lit("2024-01-01 10:00:00")), F.unix_timestamp(F.lit("1970-01-02 00:00:00")), F.from_unixtime(F.lit(0)), F.date_trunc("month", "day"))
''')
case(r'''
## udf error!
d.select(udf(lambda x: 1 / 0, "int")("id")).collect()
## udf null error!
d.select(udf(lambda x: x + 1, "double")("v")).collect()
## udf wrong type!
d.select(udf(lambda x: x, "int")("k")).collect()
## udf decorator and sql
@udf("int")
def plus(x): return x + 1
@F.udf(returnType=StringType())
def hi(x): return "hi " + x
spark.udf.register("twice", lambda x: x * 2, "long"); print(spark.sql("select twice(id) t from d").collect(), plus.__name__)
r = d.select(plus("id"), hi(col("k")), plus(d.id).alias("p"))
# ---------------------------------------------------------------- lesson 5: groups, joins, windows
## group all
r = s.groupBy("item").agg(F.count("*").alias("n"), F.count("qty"), F.sum("qty"), F.avg("qty"), F.sum("price"), F.avg("price"), F.min("price"), F.max("day"), F.min("area"), F.stddev("price"), F.variance("qty"), F.first("area"), F.last("qty"), F.sum("price").cast("int").alias("c")).orderBy("item")
## group lists
r = s.orderBy("id").coalesce(1).groupBy("item").agg(F.collect_list("qty"), F.sort_array(F.collect_set("price")), F.max_by("id", "price"), F.min_by("id", "price"), F.median("price"), F.percentile_approx("price", 0.5), F.percentile_approx("price", [0.25, 0.75]), F.percentile("price", 0.3), F.stddev_pop("price"), F.var_pop("price"), F.corr("id", "price"), F.covar_samp("id", "price"), F.count_if(col("qty") > 5), F.bool_and(col("qty") > 5), F.bool_or(col("qty") > 5)).orderBy("item")
## group shortcuts
print(s.groupBy("item").count().orderBy("item").collect(), s.groupBy("item").sum("qty", "price").orderBy("item").collect(), s.groupBy("item").avg().orderBy("item").columns, s.groupBy("item").max("qty").orderBy("item").collect(), s.groupBy().sum("qty").collect(), s.groupBy("item").agg({"qty": "sum", "*": "count"}).orderBy("item").columns)
## group expression
r = s.groupBy(F.year("day").alias("y"), col("qty") > 5).agg(F.sum(col("qty") * col("price")).alias("money"), (F.sum("qty") / F.count("*") + 1).alias("x")).orderBy("y", "money")
## group nothing
r = s.agg(F.sum("qty"), F.countDistinct("item"), F.count("*"), F.sum(lit(1.0)), F.sum(col("price").cast("decimal(6,2)")), F.avg(col("price").cast("decimal(6,2)")), F.max("area"))
## group empty
r = s.filter("id > 99").agg(F.sum("qty"), F.count("*"), F.max("area"), F.collect_list("id"), F.countDistinct("id")); print(s.filter("id > 99").groupBy("area").count().collect())
## group distinct
r = s.groupBy("area").agg(F.countDistinct("item"), F.sum("qty"), F.sum_distinct("qty"), F.count("id")).orderBy("area"); print(s.agg(F.countDistinct("item"), F.countDistinct("area"), F.countDistinct("area", "item"), F.count("*")).collect())
## group null and nan keys
x = spark.createDataFrame([(float("nan"), 1), (float("nan"), 2), (0.0, 3), (-0.0, 4), (None, 5), (None, 6)], ["f", "n"]); r = x.groupBy("f").agg(F.sum("n")).orderBy("f"); print(x.select("f").distinct().count(), x.agg(F.max("f"), F.min("f")).collect(), x.orderBy(col("f").desc()).select("n").collect())
## group order kept
spark.conf.set("spark.sql.shuffle.partitions", 200); spark.createDataFrame([(x, i) for i, x in enumerate("the quick brown fox jumps over the lazy dog the end fox".split())], ["w", "i"]).groupBy("w").count().show(); d.groupBy("k").agg(F.max("k"), F.sum("v")).show(); s.select("item").distinct().show(); d.join(e, "k").show(); s.groupBy("qty", "item").count().show(); s.groupBy("area").agg(F.collect_list("id")).show()
## having
r = d.groupBy("k").agg(F.sum("v").alias("t")).filter(col("t") > 1.6).orderBy("t")
## pivot
r = s.groupBy("area").pivot("item").sum("qty").orderBy("area"); print(s.groupBy("area").pivot("item", ["pen", "ink", "cap"]).agg(F.sum("qty").alias("q"), F.count("id")).orderBy("area").collect(), s.groupBy("area").pivot("item", ["pen"]).count().orderBy("area").columns, s.groupBy("item").pivot("qty").count().columns)
## rollup and cube
r = s.rollup("area", "item").agg(F.sum("qty").alias("q"), F.grouping_id().alias("g")).orderBy("area", "item", "g"); print(s.cube("area", "item").count().orderBy("area", "item", "count").collect(), s.rollup("item").agg(F.grouping("item"), F.count("*")).orderBy("item").collect())
''')
for _h in "inner left right outer semi anti cross full left_outer leftsemi left_anti".split():
    CASES[f"join {_h}~"] = f"r = d.join(e, d.k == e.k, '{_h}')"
    if _h != "cross": CASES[f"join on name {_h}~"] = f"r = d.join(e, 'k', '{_h}')"
    CASES[f"join more conditions {_h}~"] = f"r = d.join(e, (d.k == e.k) & (d.v > 2) & (F.length(e['name']) < d.id), '{_h}')"
    CASES[f"join without equality {_h}~"] = f"r = d.join(e, d.k < e.k, '{_h}')"
    CASES[f"join broadcast {_h}~"] = f"r = d.join(broadcast(e), d.k == e.k, '{_h}').union(broadcast(d).join(e, (d.k == e.k) & (d.id > 1), '{_h}'))"
    if _h != "cross": CASES[f"join plan {_h}"] = f"d.join(e, 'k', '{_h}').explain(); d.join(broadcast(e), 'k', '{_h}').explain(); d.join(e, d.k < e.k, '{_h}').explain(); spark.range(3).join(d, 'id', '{_h}').explain()"
case(r'''
## join names~
r = d.alias("a").join(d.alias("b"), col("a.id") == col("b.id") + 1, "left").select("a.id", col("b.id").alias("prev"), "a.k", "b.*")
## join two columns~
r = s.join(s.select("area", "item", col("qty").alias("q2")), ["area", "item"])
## join null safe~
r = e.alias("g").join(e.alias("f"), col("g.k").eqNullSafe(col("f.k"))).select("g.name", "f.k")
## join and drop~
r = d.join(e, d.k == e.k).drop(e.k)
## join self~
f = d.filter("id > 2"); r = d.join(f, "id")
## join self columns!
f = d.filter("id > 2"); d.join(f, d.id == f.id).select(d.k)
## join types~
r = d.join(spark.createDataFrame([("1", "x"), ("5", "y")], ["id", "t"]), "id") ; print(d.join(spark.range(3).select(col("id").cast("int").alias("id")), "id").dtypes)
## join three~
r = d.join(e, "k").join(s.select(col("id"), "item"), "id").select("id", "name", "item"); print(d.crossJoin(e).count(), d.join(e).count())
## join after group~
g = d.groupBy("k").agg(F.sum("v").alias("t")); r = d.join(g, "k").select("id", (col("v") / col("t")).alias("share"))
## join hints~
r = d.join(e.hint("shuffle_hash"), "k").union(d.hint("merge").join(e, "k"))
## window rank
w = Window.partitionBy("item").orderBy(col("price").desc()); r = s.select("id", "item", "price", F.row_number().over(w).alias("rn"), F.rank().over(w).alias("r"), F.dense_rank().over(w).alias("dr"), F.percent_rank().over(w), F.cume_dist().over(w), F.ntile(2).over(w)).orderBy("id")
## window lag
w = Window.partitionBy("item").orderBy("id"); r = s.select("id", F.lag("qty").over(w), F.lead("qty").over(w), F.lag("qty", 1, 0).over(w), F.lead("id", 2, -1).over(w), (col("qty") - F.lag("qty").over(w)).alias("diff"), F.first("qty").over(w), F.last("qty").over(w), F.last("qty", True).over(w), F.nth_value("id", 2).over(w)).orderBy("id")
## window frames
w = Window.orderBy("id"); p = Window.partitionBy("k"); r = d.select("id", F.sum("v").over(w.rowsBetween(Window.unboundedPreceding, 0)).alias("run"), F.avg("v").over(w.rowsBetween(-1, 1)), F.count("*").over(p), F.max("v").over(p), F.sum("id").over(p.orderBy("id")), F.sum("id").over(w.rowsBetween(1, 2)), F.sum("id").over(w.rowsBetween(0, Window.unboundedFollowing)), F.collect_list("k").over(w.rowsBetween(-1, 0)), F.sum("id").over(w.rangeBetween(-2, 0)), F.min("k").over(p)).orderBy("id")
## window ties
x = spark.createDataFrame([(1, 10), (2, 10), (3, 20), (4, None), (5, None), (6, 30)], ["id", "g"]); w = Window.orderBy("g"); r = x.select("id", F.sum("id").over(w), F.count("id").over(w), F.sum("id").over(w.rangeBetween(-10, 0)), F.sum("id").over(w.rangeBetween(0, 10)), F.rank().over(w), F.sum("id").over(Window.orderBy(col("g").desc()).rangeBetween(-10, 0))).orderBy("id")
## window dates
r = s.select("id", F.sum("qty").over(Window.orderBy(F.datediff("day", lit("2024-01-01"))).rangeBetween(-30, 0)).alias("m"), F.count("id").over(Window.orderBy(F.unix_timestamp(col("day").cast("timestamp"))).rangeBetween(-86400, 0))).orderBy("id")
## window top one
w = Window.partitionBy("item").orderBy(col("price").desc(), "id"); r = s.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn").orderBy("id")
## window of aggregate
r = s.groupBy("item").agg(F.sum("qty").alias("q")).withColumn("share", col("q") / F.sum("q").over(Window.partitionBy())).withColumn("rk", F.rank().over(Window.orderBy(col("q").desc()))).orderBy("item"); print(s.groupBy("item").agg(F.sum("qty").alias("q"), F.rank().over(Window.orderBy(F.sum("qty").desc())).alias("rk")).orderBy("item").collect())
# ---------------------------------------------------------------- lesson 6: cleaning
## nulls fill
r = s.fillna(0).fillna("?", subset=["area"]); print(s.na.fill({"qty": 1, "area": "none"}).collect(), s.fillna(1.7, ["qty"]).select("qty").collect(), d.fillna(9).collect(), spark.createDataFrame([(True,), (None,)], ["b"]).fillna(False).collect())
## nulls drop
print([s.dropna(**x).count() for x in ({}, {"how": "all"}, {"thresh": 5}, {"subset": ["area"]}, {"subset": ["area", "qty"], "how": "all"})], spark.createDataFrame([(float("nan"), 1), (1.0, 2)], ["a", "b"]).na.drop().collect()); r = s.na.drop()
## replace
r = s.replace("pen", "PEN").replace({"north": "N", "south": "S"}, subset=["area"]); print(s.replace([5, 7], [50, 70], "qty").select("qty").collect(), d.replace("a", None).select("k").collect(), s.na.replace(8.5, 9.0).select("price").collect(), d.replace(["a", "b"], "z").select("k").collect())
## describe
r = s.describe(); print(s.describe("qty").collect(), d.summary().collect(), s.summary("count", "min", "75%").collect())
## quantile and corr
print(d.approxQuantile("v", [0.25, 0.5, 0.75], 0.0), d.stat.approxQuantile(["id", "v"], [0.5], 0.0), d.corr("id", "v"), d.stat.cov("id", "v"), spark.range(100).approxQuantile("id", [0.0, 0.1, 0.5, 0.99, 1.0], 0.0))
## quantile error
print(spark.range(1000).approxQuantile("id", [0.1, 0.25, 0.5, 0.9], 0.01), spark.range(300).approxQuantile("id", [0.1, 0.25, 0.5, 0.9], 0.1))
## percentile many rows
print(spark.range(2000).selectExpr("percentile_approx(id, 0.5)", "percentile_approx(id, 0.9, 100)", "median(id)", "percentile(id, 0.25)").collect())
## text cleaning
r = t.select(F.trim(F.lower("name")).alias("n"), when(F.trim("txt") == "", None).otherwise(col("txt")).alias("txt"), col("num").cast("int").alias("num"), F.to_date("day").alias("day")).orderBy("n")
## try functions
r = spark.createDataFrame([("1",), ("x",), (None,)], ["a"]).select(col("a").try_cast("int"), F.expr("try_cast(a as double)"), F.try_divide(lit(1), lit(0)), F.try_to_timestamp("a"))
## many small numbers
r = spark.range(0, 1000, 1, 4).select((col("id") % 7).alias("g"), (col("id") * 0.1).alias("x")).groupBy("g").agg(F.sum("x"), F.avg("x"), F.stddev("x")).orderBy("g")
# ---------------------------------------------------------------- SQL
## sql group
r = spark.sql("select item, count(*) n, sum(qty * price) as total from s where qty is not null group by item having count(*) > 0 order by total desc, item")
## sql group by position
r = spark.sql("select upper(item) it, max(price) from s group by 1 order by 1"); print(spark.sql("select year(day) y, count(1) from s group by y order by y nulls last").collect(), spark.sql("select item from s group by item order by sum(id) desc").collect())
## sql join
r = spark.sql("select a.id, b.name, a.v from d a left join e b on a.k = b.k where a.id > 1 order by a.id")
## sql join using
r = spark.sql("select k, id, name from d join e using (k) order by id"); print(spark.sql("select * from d full outer join e using (k) order by id, name").collect(), spark.sql("select d.k from d left semi join e on d.k = e.k order by 1").collect(), spark.sql("select count(*) from d cross join e").collect(), spark.sql("select count(*) from d, e where d.k = e.k").collect())
## sql cte
r = spark.sql("with x as (select k, sum(v) as t from d group by k), y as (select * from x where t > 2) select y.k, t, name from y left join e on y.k = e.k order by y.k")
## sql subquery
r = spark.sql("select q.k, q.n + 1 as m from (select k, count(*) n from d group by k) q where q.n > 1 order by q.k")
## sql window
r = spark.sql("select id, k, row_number() over (partition by k order by v desc nulls last) rn, sum(v) over (order by id rows between 1 preceding and current row) s2, sum(id) over (partition by k) p, rank() over w r, lag(id) over w l from d window w as (order by k, id) order by id")
## sql union
r = spark.sql("select k from d union select k from e order by k"); print(spark.sql("select 1 a union all select 2 union all select 1").collect(), spark.sql("select k from d intersect select k from e order by k").collect(), spark.sql("select k from d except select k from e").collect())
## sql distinct limit
r = spark.sql("select distinct k from d order by k desc limit 2"); print(spark.sql("select count(distinct k), count(distinct k, v), sum(distinct id) from d").collect())
## sql values and explode
r = spark.sql("select * from values (1, 'a'), (2, null) as t(x, y)"); print(spark.sql("select id, x from d lateral view explode(array(id, 10)) q as x order by id, x").collect(), spark.sql("select explode(array(1, 2)) as z").collect(), spark.sql("select * from range(3)").collect())
## sql rollup
r = spark.sql("select area, item, sum(qty) q from s group by rollup(area, item) order by area nulls first, item nulls first, q")
## sql misc
r = spark.sql("select -- a comment\n id, /* another */ d.k as `my key`, d.* from d where k = 'a' and not id = 3 or id in (4, 5) order by d.id"); print(spark.sql("SELECT Id FROM D WHERE ID < 3").columns, spark.sql("select 1").collect(), d.filter("k = 'a' AND v IS NOT NULL").count())
## sql case in aggregate
r = spark.sql("select sum(case when k = 'a' then 1 else 0 end) a, avg(if(v > 2, 1, 0)) b, max(v) - min(v) c, count(v) filter (where id > 2) d, first(k), any_value(k) from d")
# ---------------------------------------------------------------- lesson 4: files
## file csv
s.coalesce(1).write.csv("a", header=True); import glob; print(open(glob.glob("a/part*")[0]).read()); r = spark.read.csv("a", header=True, inferSchema=True); print(spark.read.csv("a").columns, spark.read.option("header", "true").csv("a").dtypes)
## file csv schema
s.write.option("header", True).mode("overwrite").csv("a"); r = spark.read.schema("id int, area string, item string, qty double, price double, day date").option("header", True).csv("a").orderBy("id")
## file csv odd
open("o.csv", "w").write('a,b,c,d\n1,"x, y",2.5,2024-01-01\n2,,3,2024-01-02\n"3","say \\"hi\\"",x,\n4,z\n5,q,1e3,2024-01-03 10:00:00,extra\n\n'); r = spark.read.csv("o.csv", header=True, inferSchema=True); r.printSchema(); print(spark.read.csv("o.csv", header=True).collect(), spark.read.schema("a int, b string, c double, d date").csv("o.csv", header=True).collect(), spark.read.schema("a int, b string, c double, d date").option("mode", "DROPMALFORMED").csv("o.csv", header=True).collect())
## file csv failfast!
open("o.csv", "w").write("a,b\n1,2\nx,3\n"); spark.read.schema("a int, b int").option("mode", "FAILFAST").csv("o.csv", header=True).collect()
## file csv types
open("o.csv", "w").write("i;l;f;b;d;t;s;n;m\n1;3000000000;1.5;true;2024-01-01;2024-01-01 10:00:00;x;;1\n-2;4;2;false;2024-12-31;2024-01-01T11:00:00;007;;a\n"); r = spark.read.csv("o.csv", sep=";", header=True, inferSchema=True); r.printSchema(); print(spark.read.csv("o.csv", sep=";", header=True, nullValue="x").select("s").collect())
## file csv write odd
x = spark.createDataFrame([("a,b", 'q"t', None, "", 1.0, dt.datetime(2024, 1, 1, 10, 0), True)], "a string, b string, c string, d string, e double, f timestamp, g boolean"); x.coalesce(1).write.csv("a", header=True); import glob; print(open(glob.glob("a/part*")[0]).read()); r = spark.read.csv("a", header=True)
## file json
s.coalesce(1).write.json("j"); import glob; print(open(glob.glob("j/part*")[0]).read()); r = spark.read.json("j").orderBy("id")
## file json nested
open("n.json", "w").write('{"id": 1, "tags": ["a", "b"], "who": {"name": "Al", "age": 3}, "x": 1}\n{"id": 2, "tags": [], "who": {"name": "Bo"}, "x": 2.5, "z": null}\n'); r = spark.read.json("n.json"); r.printSchema(); print(r.select("who.name", F.explode("tags")).collect(), spark.read.schema("id int, x double, who struct<age:int>").json("n.json").collect())
## file json write
spark.createDataFrame([(1, [1, 2], {"a": 1.5}, (1, None), dt.datetime(2024, 1, 1, 10, 0, 0, 5000), Decimal("1.10"), None)], "a int, b array<int>, c map<string,double>, d struct<x:int,y:string>, e timestamp, f decimal(5,2), g string").coalesce(1).write.json("j"); import glob; print(open(glob.glob("j/part*")[0]).read())
## file parquet
s.write.parquet("p"); r = spark.read.parquet("p").orderBy("id"); r.printSchema(); print(spark.read.parquet("p").select("area").distinct().count(), spark.read.load("p").count(), spark.read.format("parquet").load("p").filter("qty > 5").count())
## file parquet types
x = spark.createDataFrame([(1, Decimal("1.50"), dt.date(2024, 1, 2), dt.datetime(2024, 1, 2, 3, 4, 5, 6), [1, None], {"a": 1}, (1, "x"), 1.5, True, float("nan"))], "i int, dec decimal(5,2), da date, ts timestamp, arr array<int>, m map<string,int>, st struct<a:int,b:string>, f float, b boolean, n double"); x.write.parquet("p"); r = spark.read.parquet("p")
## file folders
s.write.partitionBy("item").parquet("p"); import os; print(sorted(x for x in os.listdir("p") if x[0] != "."), spark.read.parquet("p").columns); r = spark.read.parquet("p").filter("item = 'pen'").orderBy("id")
## file folders two
s.withColumn("y", F.year("day")).write.partitionBy("y", "area").csv("p", header=True); import os; print(sorted(x for x, _, _ in os.walk("p"))); r = spark.read.csv("p", header=True, inferSchema=True).orderBy("id")
## file modes
d.write.parquet("p"); d.write.mode("append").parquet("p"); print(spark.read.parquet("p").count()); d.limit(1).write.mode("overwrite").parquet("p"); print(spark.read.parquet("p").count()); d.write.mode("ignore").parquet("p"); print(spark.read.parquet("p").count())
## file exists!
d.write.csv("p"); d.write.csv("p")
## file missing!
spark.read.csv("nothing_here")
## file overwrite itself!
d.write.parquet("p"); spark.read.parquet("p").write.mode("overwrite").parquet("p")
## file csv array!
d.select(F.array("id")).write.csv("p")
## file partition count
import glob; d.repartition(3).write.csv("a"); print(len(glob.glob("a/part*"))); d.groupBy("k").count().write.csv("b"); print(len(glob.glob("b/part*"))); d.write.partitionBy("k").csv("c"); print(sorted(x.split("/")[1] for x in glob.glob("c/*/part*")))
## file scan partitions
import os
for i in range(7): open(f"f{i}.csv", "w").write("a\n" + "1\n" * (i + 1))
print(spark.read.csv("f*.csv", header=True).rdd.getNumPartitions(), spark.read.csv(["f1.csv", "f2.csv"], header=True).count(), spark.read.csv("f0.csv", header=True).rdd.getNumPartitions(), spark.read.csv("f*.csv", header=True).rdd.glom().map(len).collect())
## file text
open("w.txt", "w").write("one\ntwo words\n\n"); r = spark.read.text("w.txt"); r.write.text("o"); print(spark.read.text("o").count())
# ---------------------------------------------------------------- jobs, stages, tasks, shuffled rows
## work narrow
work(lambda: d.collect()); work(lambda: d.count()); work(lambda: d.show()); work(lambda: d.take(1)); work(lambda: d.filter("id > 2").select("k").collect()); work(lambda: d.filter("id > 9").show()); work(lambda: spark.range(0, 100, 1, 10).filter("id > 95").take(2)); work(lambda: d.toPandas())
## work groups
work(lambda: d.groupBy("k").count().collect()); work(lambda: d.groupBy("k").count().show()); work(lambda: d.distinct().count()); work(lambda: d.groupBy("k").agg(F.countDistinct("v"), F.sum("v")).collect()); work(lambda: d.agg(F.sum("v")).collect()); g = d.groupBy("k").count(); g.collect(); work(lambda: g.collect()); work(lambda: g.filter("count > 1").collect())
## work sort and join
spark.conf.set("spark.sql.shuffle.partitions", 200)   # with few partitions adaptive execution would turn the join into a broadcast join, see README
work(lambda: d.orderBy("id").collect()); work(lambda: d.orderBy("id").show()); work(lambda: d.orderBy("id").limit(2).collect()); work(lambda: d.join(e, "k").collect()); work(lambda: d.join(broadcast(e), "k").collect()); work(lambda: d.crossJoin(e).collect()); work(lambda: d.repartition(3).collect()); work(lambda: d.repartition("k").groupBy("k").count().collect()); work(lambda: d.join(e, "k").groupBy("name").count().orderBy("name").collect())
## work without AQE
spark.conf.set("spark.sql.adaptive.enabled", "false"); spark.conf.set("spark.sql.shuffle.partitions", 5)
work(lambda: d.groupBy("k").count().collect()); work(lambda: d.groupBy("k").count().show()); work(lambda: d.orderBy("id").collect()); work(lambda: d.join(e, "k").collect()); work(lambda: d.join(broadcast(e), "k").collect()); work(lambda: d.count()); work(lambda: d.limit(3).count()); work(lambda: d.groupBy("k").count().orderBy("k").collect()); work(lambda: d.withColumn("r", F.row_number().over(Window.partitionBy("k").orderBy("v"))).collect()); g = d.groupBy("k").count(); g.collect(); work(lambda: g.collect())
## work cache
x = d.filter("id > 1").groupBy("k").count().cache(); work(lambda: x.count()); work(lambda: x.count()); work(lambda: x.collect()); y = d.filter("id > 1").cache(); work(lambda: y.show()); work(lambda: y.collect()); z = d.filter("id > 2").cache(); work(lambda: z.collect()); work(lambda: z.groupBy("k").count().collect())
## work rdd
p = sc.parallelize(range(20), 4).map(lambda x: (x % 3, x)); r2 = p.reduceByKey(lambda a, b: a + b)
work(lambda: p.collect(), False); work(lambda: r2.collect(), False); work(lambda: r2.count(), False); work(lambda: p.groupByKey(2).mapValues(len).collect(), False); work(lambda: p.sortByKey(), False); q = p.sortByKey(); work(lambda: q.collect(), False); work(lambda: p.take(2), False); work(lambda: p.take(12), False); work(lambda: p.join(r2).count(), False); work(lambda: p.distinct().count(), False)
c = p.cache(); c.count(); work(lambda: c.count(), False)
# ---------------------------------------------------------------- plans
## plan simple
d.explain(); d.filter(d.v > 2).select("id", (d.v * 2).alias("w")).explain(); d.select("id", "k").filter("id > 1 and k = 'a'").select("k").explain(); d.limit(3).explain(); d.union(d).explain(); d.coalesce(1).explain(); d.select((col("id") + 1).alias("a")).filter("a > 3").explain()
## plan group
d.groupBy("k").count().explain(); d.filter("id > 1").groupBy("k").agg(F.sum("v"), F.avg("id")).explain(); d.distinct().explain(); d.agg(F.count("*")).explain(); d.groupBy("k").agg(F.max("k")).explain(); d.groupBy("k").agg(F.collect_list("id")).explain(); d.groupBy("k").agg(F.countDistinct("v"), F.sum("v")).explain()
## plan sort
d.orderBy("id").explain(); d.orderBy(col("v").desc()).select("id").explain(); d.orderBy("id").limit(3).explain(); d.repartition(3).explain(); d.repartition("k").explain(); d.repartition(4, "k").explain(); d.sortWithinPartitions("id").explain()
## plan join
d.join(e, "k").explain(); d.join(e, d.k == e.k, "left").filter("id > 1").select("id", "name").explain(); d.join(d.groupBy("k").count(), "k").explain(); d.crossJoin(e).explain()
## plan reuse
d.repartition("k").groupBy("k").count().explain(); d.groupBy("k", "id").count().groupBy("k").count().explain()
## plan window
d.withColumn("r", F.row_number().over(Window.partitionBy("k").orderBy("v"))).explain(); d.select("id", F.sum("v").over(Window.orderBy("id"))).explain()
## plan file
s.write.parquet("p"); s.write.csv("c"); s.write.partitionBy("item").parquet("q"); spark.read.parquet("p").filter("qty > 5 and item = 'pen'").select("id").explain(); spark.read.parquet("q").filter("item = 'pen' and id > 2").select("id").explain()
## plan range
spark.range(10).filter("id > 5").explain(); spark.range(10).selectExpr("id * 2 as x").explain(); spark.range(3).join(d, "id").explain()
## plan order of range
spark.range(3).orderBy(col("id").desc()).explain(); print(spark.range(5).orderBy("id").rdd.glom().collect(), spark.range(5, 0, -2).orderBy("id").collect())
## plan cache
x = d.filter("id > 1").cache(); x.count(); x.groupBy("k").count().explain()
''')

# ---------------------------------------------------------------- a second round: programs as a student may write them
many("mix", r'''
d.select(d.id.alias("x")).filter("x > 1").orderBy(col("x").desc())
d.agg({"v": "max", "id": "mean", "k": "count"})
d.groupBy("k").agg(F.expr("max(v) as m"), F.expr("count(*) n")).orderBy("k")
d.groupBy(F.upper("k").alias("u")).count().orderBy("u")
d.groupBy("k").agg((F.max("v") - F.min("v")).alias("spread"), F.round(F.avg("v"), 1).alias("a")).orderBy(col("spread").desc(), "k")
d.withColumn("big", F.when(col("v") > 2, True).otherwise(False)).groupBy("big").agg(F.sum("id")).orderBy("big")
s.withColumn("m", F.date_format("day", "yyyy-MM")).groupBy("m").agg(F.sum(col("qty") * col("price")).alias("rev"), F.count("*")).orderBy("m")
s.filter(col("day") >= "2024-01-31").select("id", "day").orderBy("id")
s.filter((col("day") > dt.date(2024, 1, 1)) & (col("day") < "2024-02-15")).count()
s.filter(col("day").between("2024-01-01", "2024-01-31")).select("id").orderBy("id")
s.select(F.max("day"), F.min("day"), F.countDistinct("day"))
s.orderBy(col("day").desc(), "id").select("id", "day")
s.select("id", (col("qty") * 2 + 1).alias("a"), (col("qty") / 3).alias("b"), (col("qty") % 4).alias("c"), (-col("qty")).alias("e"), (col("price") * col("qty")).alias("f"), (col("qty") * col("qty")).alias("g"))
s.select(F.sum("qty") / F.count("qty"), F.avg("qty"), F.sum("id").alias("s"), F.avg("id"))
s.select(F.concat("area", F.lit(" "), "item"), F.concat_ws(" ", "area", "item"), F.upper(F.substring("item", 1, 1)), F.initcap("area"))
s.withColumn("n", F.coalesce("area", "item")).withColumn("l", F.length("n")).select("n", "l").orderBy("n", "l")
s.filter("area is null or qty is null").select("id").orderBy("id")
s.filter(~col("area").isin("north")).select("id").orderBy("id")
s.filter(~(col("area") == "north")).select("id").orderBy("id")
s.filter(col("area").isin(["north", None])).select("id").orderBy("id")
s.filter(col("area").eqNullSafe(None) | (col("qty") > 9)).select("id").orderBy("id")
s.select("id", F.when(col("qty").isNull(), "none").when(col("qty") > 6, "many").alias("w")).orderBy("id")
s.select(F.count("area"), F.count("*"), F.count(col("qty") > 5), F.sum((col("qty") > 5).cast("int")), F.countDistinct("area", "qty"))
s.groupBy("area").agg(F.collect_set("item").alias("x")).select("area", F.size("x"), F.sort_array("x")).orderBy("area")
s.groupBy("area", "item").count().groupBy("area").agg(F.max("count"), F.count("*")).orderBy("area")
s.select("area").distinct().orderBy("area")
s.select("area", "item").distinct().orderBy(col("area").desc_nulls_last(), "item")
s.select(col("price").cast("float").alias("p")).agg(F.sum("p"), F.max("p"), F.avg("p"))
s.select(col("price").cast("float"), col("price").cast("float") * 2, col("price").cast("float") + col("qty"), col("price").cast("float") + col("price"))
s.select(col("price").cast("decimal(6,2)").alias("p")).select(col("p") * 2, col("p") + 1, col("p") / 3, col("p") * col("p"), col("p") - F.lit(0.5), F.round("p", 1), F.floor("p"), -col("p"), F.abs("p"))
s.select(col("price").cast("decimal(6,2)").alias("p"), "item").groupBy("item").agg(F.sum("p"), F.avg("p"), F.max("p"), F.stddev("p")).orderBy("item")
s.select(F.lit(7).cast("tinyint") + F.lit(1).cast("smallint"), F.lit(100).cast("tinyint").cast("string"), F.lit(1.0) / 4, F.lit(5) / 2, F.lit(5) % 3, F.lit(-5) % 3).limit(1)
t.select(F.lower("name"), F.col("num").cast("int") * 2, F.to_date("day").alias("dd"), F.year("day")).orderBy("dd")
t.select(F.explode(F.split("name", "")).alias("c")).groupBy("c").count().orderBy(col("count").desc(), "c")
t.select(F.regexp_replace(F.lower("name"), "[^a-z]", "").alias("x"), F.regexp_extract("day", r"(\d+)-(\d+)", 2)).orderBy("x")
t.orderBy("name").select("name")
t.filter(col("txt") != "").select("name").orderBy("name")
t.select(F.sum("num"), F.avg("num"), F.max("num"), F.min("num"), F.stddev("num"))
t.groupBy("num").count().orderBy("num")
t.orderBy(col("num").cast("int")).select("num")
spark.createDataFrame([("b",), ("B",), ("a",), ("é",), ("Z",), ("",), ("日",)], ["x"]).orderBy("x")
d.select("*", F.lit(1).alias("one")).drop("v").toDF("a", "b", "c").select("c", "a")
d.select(col("id").alias("a b"), "k").select("a b", F.upper(col("`a b`").cast("string")))
d.select(F.struct("id", "k").alias("s")).select("s.*", "s.k").orderBy("id")
d.select(F.struct("id", F.struct("k").alias("in")).alias("s")).select("s.in.k", col("s.in"), col("s")["in"]["k"])
d.join(e, "k", "left").groupBy("name").agg(F.sum("v")).orderBy("name")
d.join(e, d["k"] == e["k"], "left").select(d["k"], e["name"], "id").orderBy("id")
d.join(e, d.k == e.k, "left").filter(e.k.isNull()).select("id", "name")
d.join(e, (d.k == e.k) & (e.name == "Ali"), "left").select("id", "name").orderBy("id")
d.join(e, F.upper(d.k) == F.upper(e.k)).select("id", "name").orderBy("id")
d.join(e.withColumnRenamed("k", "key"), col("k") == col("key")).drop("key").orderBy("id")
d.join(e, "k", "outer").orderBy(F.col("id").asc_nulls_last(), "name")
d.join(d.select("id", col("v").alias("w")), "id").select("id", "w").orderBy("id")
d.join(d.withColumn("id", col("id") + 1).select("id", col("v").alias("w")), "id", "left").orderBy("id")
d.alias("a").join(d.alias("b"), (col("a.k") == col("b.k")) & (col("a.id") < col("b.id"))).select(col("a.id").alias("i"), col("b.id").alias("j")).orderBy("i", "j")
d.crossJoin(spark.range(2).withColumnRenamed("id", "n")).orderBy("id", "n")
s.join(s.groupBy("item").agg(F.avg("price").alias("ap")), "item").filter(col("price") > col("ap")).select("id").orderBy("id")
d.union(d.limit(1)).groupBy("id").count().filter("count > 1")
d.select("k").union(e.select("k")).distinct().orderBy("k")
d.orderBy("id").limit(3).orderBy(col("id").desc())
d.limit(4).groupBy().count()
d.withColumn("n", F.row_number().over(Window.orderBy(col("v").desc()))).filter("n <= 2").select("id", "n")
d.withColumn("t", F.sum("v").over(Window.partitionBy("k").orderBy("id").rowsBetween(Window.unboundedPreceding, Window.currentRow))).orderBy("id")
d.withColumn("p", F.lag("v").over(Window.orderBy("id"))).withColumn("g", col("v") / col("p") - 1).orderBy("id")
d.withColumn("m", F.avg("v").over(Window.partitionBy("k"))).filter(col("v") > col("m")).orderBy("id")
d.withColumn("pct", F.round(col("v") / F.sum("v").over(Window.partitionBy("k")) * 100, 1)).orderBy("id")
s.withColumn("d", F.datediff("day", F.lag("day").over(Window.orderBy("day")))).select("id", "d").orderBy("id")
d.fillna({"v": 0.5, "k": "x"})
d.na.fill(0, ["v"]).agg(F.avg("v"))
spark.createDataFrame([(1, None), (None, 2)], "a int, b int").select(col("a") + col("b"), F.coalesce("a", "b"), F.greatest("a", "b"), col("a") == col("b"), col("a").eqNullSafe(col("b")), F.concat(col("a"), lit("x")), F.array("a", "b"))
spark.createDataFrame([(float("nan"), None), (1.0, 2.0)], "a double, b double").select(F.isnan("a"), F.isnan("b"), col("a") > 100, col("a") == col("a"), F.coalesce("a", "b"), F.nanvl("a", "b"), F.greatest("a", "b"), col("a") + 1, F.round("a"))
spark.createDataFrame([(float("nan"),), (1.0,), (None,)], "a double").fillna(0)
spark.createDataFrame([(float("nan"),), (1.0,), (None,)], "a double").describe()
spark.createDataFrame([(1.5,), (2.5,)], "a float").select("a", F.sum("a").over(Window.partitionBy()), col("a") * 0.1)
spark.createDataFrame([(2147483647,), (1,)], "a int").agg(F.sum("a"), F.avg("a"))
spark.createDataFrame([(dt.datetime(2024, 3, 10, 23, 59, 59), dt.date(2024, 3, 11))], ["t", "d"]).select(F.to_date("t"), F.hour("t"), col("t") < col("d"), F.datediff("d", "t"), F.date_add("t", 1), F.unix_timestamp("t"), F.date_trunc("day", "t"), col("t").cast("long"), col("t").cast("string"), F.date_format("t", "h:mm a"), F.last_day("d"), F.weekofyear("d"))
spark.createDataFrame([(1, [3, 1, None]), (2, []), (3, None)], "i int, a array<int>").select("i", F.size("a"), F.sort_array("a"), F.array_contains("a", 1), F.explode_outer("a"), F.array_max("a"))
spark.createDataFrame([(1, {"a": 1, "b": 2}), (2, {})], "i int, m map<string,int>").select("i", col("m")["a"], F.size("m"), F.map_keys("m"), F.element_at("m", "b"))
spark.range(5).withColumn("sq", col("id") ** 2).withColumn("even", col("id") % 2 == 0).groupBy("even").agg(F.sum("sq")).orderBy("even")
spark.range(1000).select(F.sum("id"), F.avg("id"), F.stddev("id"), F.variance("id"), F.max("id"))
spark.range(20).filter(col("id") > 4).filter("id < 9").select((col("id") * 10).alias("x")).collect()
spark.createDataFrame([("the cat the dog",), ("a cat",)], ["line"]).select(F.explode(F.split("line", " ")).alias("w")).groupBy("w").count().orderBy(F.desc("count"), "w")
s.selectExpr("item", "price * coalesce(qty, 0) as total", "area = 'north' as n").orderBy("total", "item")
s.selectExpr("max(price)", "min(qty)", "count(distinct item)")
s.select(F.expr("day + 7"), F.expr("day - interval 1 day"), F.expr("day - 1"))
d.sample(fraction=0.5, seed=9).union(d.sample(fraction=0.99, seed=1))
d.withColumns({"a": col("id") + 1, "v": lit(0)}).select("a", "v")
d.schema["id"].dataType, d.schema.fields[1].name, d.schema == d.select("*").schema, d.dtypes, str(d.schema), d.select("id").schema.simpleString()
[x["k"] for x in d.orderBy("id").collect()], {x.k: x.v for x in d.collect()}, d.first()["id"] + 1, [tuple(x) for x in d.take(2)]
Row(a=1, b=2) == Row(a=1, b=2), Row(a=1) < Row(a=2), sorted([Row(a=2), Row(a=1)]), hash(Row(a=1)) == hash(Row(a=1)), Row("a")(5), Row(a=1, b=Row(c=2)).asDict(True)
''')
many("query", r'''
select substring('abcdef', id, 2), substring('abcdef', 2.7D, 2), repeat('a', id), left('abc', id), date_add(date'2024-01-01', int(id)), k like 'a%', k like '%a', k like '%a%', k like 'a', k like '%', k like '' from d
select year(day) y, count(*) from s group by year(day) having count(*) > 1 and year(day) > 2000 order by y
select k, count(*) as n, round(avg(v), 2) as a from d where v is not null group by k having avg(v) > 1.6 order by a desc
select item, sum(coalesce(qty, 0)) q from s group by item having q > 4 order by q
select area, count(*) from s where day between '2024-01-01' and '2024-02-28' group by area order by area
select date_format(day, 'yyyy-MM') m, sum(price) from s group by date_format(day, 'yyyy-MM') order by m
select x.item, y.id from s x left join s y on x.item = y.item and x.id < y.id order by x.id, y.id
select a.k, a.v, b.v from d a join d b on a.k = b.k and a.id <> b.id order by a.id
select k, v, avg(v) over (partition by k order by id rows between unbounded preceding and current row) r from d order by id
select k, v, dense_rank() over (order by k) dr, first_value(v) over (partition by k order by id) f, last_value(v) over (partition by k order by id rows between unbounded preceding and unbounded following) l from d order by id
select * from (select id, k, rank() over (partition by k order by v desc) r from d) where r = 1 order by id
select id from d where k = 'b' or (id > 2 and v is null) order by id desc
select id from d order by v desc nulls first, id
select upper(k) || '!' as x from d order by v
select distinct item, area is null as noarea from s order by item, noarea
select count(*), count(v), count(distinct k), sum(v), avg(v), min(k), max(k) from d
select k, max(v) as v from d group by k order by v
select k from d group by k order by count(*) desc, k
select k, count(*) from d group by k order by count(*) desc, k limit 1
select id, case when v is null then 'n' when v > 2.5 then 'hi' else 'lo' end c from d order by id
select id, v + 1 as w, w * 2 as z from d order by id
select 1 + 1, 'a', null, true
select 7 / 2 as a, 7 div 2 as b, 7 % 2 as c, 7.0 / 2 as e, 1 / 3
select cast('5' as int) + 1, '5' * 2, 5 || 5, 10 > '9', '10' > '9', date'2024-01-01' < '2024-06-01' as z
select length('héllo'), upper('ß'), substring('hello', 2, 3), trim('  a '), reverse('abc'), lpad('7', 3, '0'), concat('a', null)
select sum(id) filter (where k = 'a') as a, sum(id) filter (where k = 'b') as b from d
with a as (select k, sum(v) s from d group by k), b as (select avg(s) m from a) select a.k, a.s from a cross join b where a.s > b.m order by a.k
with a as (select 1 x), a2 as (select x + 1 y from a) select * from a2
select e.*, d.id from e left join d on e.k = d.k order by e.name, d.id
select name from e where k is not null and name like '%o%' order by name
select k, null as v from e union all select k, v from d order by k, v
select id, explode(array(1, 2)) as n from d where id < 3 order by id, n
select k, collect_list(id) l from (select * from d order by id) group by k order by k
select year(day) y, month(day) m, count(*) c from s where day is not null group by year(day), month(day) order by y, m
select s.item, sum(s.qty) from s join d on s.id = d.id where d.v > 1.6 group by s.item order by 1
select greatest(id, 3), least(v, 2.0) from d order by id
select k, count(*) c from d group by k having count(*) = (1 + 1) order by k
select id, lag(id, 1, 0) over (order by id) as p, lead(k) over (order by id) as n from d order by id
select grouping(k) g, k, sum(id) from d group by cube(k) order by g, k
select * from d where id = 1 limit 5
select id, id > 1.5, id >= 2.5, id < 2.5, id <= 2.5, 2.5 > id, id = 2.0, v > 2 from d order by id
select sum(price) from s where item in ('pen', 'ink') and not (area = 'south')
''', "r = spark.sql(r'''{}''')")
many("wrong!", r'''
F.col(5)
F.sum(5)
d.select(F.sum("nope"))
d.groupBy("nope").count()
d.orderBy("nope")
d.select("id").select("k")
d.withColumn("x", F.sum("v"))
d.filter(F.sum("v") > 1)
d.select(F.substring("k", "id", 1), F.lit("a") * 2).collect()
d.select(col("k") * 2).collect()
d.select(col("k") + "x").collect()
d.select(F.sum("k")).collect()
d.select(F.avg("k")).collect()
d.select(F.sqrt("k")).collect()
d.select(F.year("k")).collect()
d.select(F.explode("id"))
d.select(F.size("k"))
d.select(F.array_contains("k", 1))
d.select(col("id")["x"])
d.select(col("id").getItem(0))
d.select(F.to_date("k", "yyyy-MM-dd")).collect()
d.select(F.to_date("id"))
d.select(F.col("id").cast("nope"))
d.select(F.date_add("k", 1)).collect()
d.select(F.array("id")[7]).collect()
d.join(e, ["k", "id"])
d.select(F.year("id"))
d.select(F.year("v"))
d.select(F.upper(F.array("k")))
d.select(F.round("k"))
d.select(F.length("id"), F.trim("v"), F.substring("id", 1, 1), F.concat("k", F.array("k")))
d.select(F.date_add(F.lit("2024-01-01"), 1), F.date_add(F.lit("x"), 1)).collect()
d.select(F.repeat("k", F.lit("3")), F.repeat("k", F.lit(1.5)))
d.select(F.month(F.lit("nope"))).collect()
spark.sql("select date_add(date'2024-01-01', id) from d")
spark.sql("select date'2024-01-01' + id from d")
d.union(d.select("id", "v"))
d.union(d.select("id", F.array("k"), "v"))
d.selectExpr("id +")
d.selectExpr("upper()")
d.filter("k = ")
d.filter("id >")
d.sort()
d.sample(-1.0)
d.drop(5)
d.limit("a")
d.show("a")
d.withColumnRenamed("id")
d.toDF()
d.collect()[9]
d.first()["nope"]
spark.range(3).select(col("id") - 9223372036854775807 - 5).collect()
spark.createDataFrame([(1, 2), (3,)], ["a", "b"])
spark.createDataFrame([("a", 1)], StructType([StructField("a", IntegerType())]))
spark.createDataFrame([(1.5,)], "a int")
spark.createDataFrame([(1,)], "a string, b string")
spark.createDataFrame(5)
spark.sql("select id, id2 from d")
spark.sql("select k, sum(v) from d")
spark.sql("select k, sum(v) from d group by id")
spark.sql("select * from d where v > (")
spark.sql("select case when id then 1 end from d")
spark.sql("select id from d union select id, k from d")
spark.sql("select id from d group by 5")
spark.sql("select id as a from d where a > 1")
spark.sql("select max(id) from d where max(id) > 1")
spark.sql("select * from d x join d y on x.id = y.id where id = 1")
spark.sql("select 'abc")
spark.sql("")
spark.read.csv("nope.csv", header=True)
spark.table("nope")
F.udf(lambda x: x, "nope")
sc.parallelize([1, 2]).map(lambda x: x.foo).count()
sc.parallelize([1, 2]).reduceByKey(lambda a, b: a).collect()
Row(a=1).b
Row(1, a=2)
Window.partitionBy(5)
''')
case(r'''
## more files folders
x = spark.createDataFrame([(1, 2023, "a/b", dt.date(2024, 1, 1)), (2, 2024, None, dt.date(2024, 1, 2)), (3, 2024, "x y", dt.date(2024, 1, 1))], "id int, y int, s string, d date"); x.write.partitionBy("y", "s").json("o"); import os; print(sorted(a for a, _, _ in os.walk("o"))); r = spark.read.json("o").orderBy("id"); r.printSchema(); x.write.partitionBy("d").csv("q"); spark.read.csv("q").printSchema(); print(spark.read.json("o/y=2024").columns)
## more files merge
d.write.csv("a"); d.write.mode("append").csv("a"); d.write.format("json").mode("overwrite").save("b"); print(spark.read.csv("a", schema="id int, k string, v double").count(), spark.read.format("json").load("b").dtypes, spark.read.csv(["a"]).columns, spark.read.option("sep", ",").csv("a").count())
## more csv options
open("o.csv", "w").write("# note\nname|n\n Al |1\nBo|NA\n|3\n"); r = spark.read.option("sep", "|").option("comment", "#").option("nullValue", "NA").option("header", True).option("inferSchema", True).csv("o.csv"); print(spark.read.csv("o.csv", sep="|", ignoreLeadingWhiteSpace=True, ignoreTrailingWhiteSpace=True).collect())
## more csv dates
open("o.csv", "w").write("d,n\n31/01/2024,1\n01/02/2024,2\n"); r = spark.read.schema("d date, n int").option("dateFormat", "dd/MM/yyyy").csv("o.csv", header=True); print(spark.read.csv("o.csv", header=True, inferSchema=True).dtypes); spark.read.schema("d date, n int").csv("o.csv", header=True).show(); r.write.option("dateFormat", "yyyy/MM/dd").csv("x"); print(spark.read.text("x").orderBy("value").collect())
## more json
open("o.json", "w").write('{"a": 1, "b": null, "c": "2024-01-01", "d": [1, 2.5], "e": true}\n{"a": "x", "c": 5, "d": [], "f": {"g": [{"h": 1}]}}\n'); r = spark.read.json("o.json"); r.printSchema(); print(spark.read.schema("a int, c date, e string").json("o.json").collect())
## more parquet columns
s.select("id", "item").write.parquet("p"); r = spark.read.schema("item string, id int, extra double").parquet("p").orderBy("id"); print(spark.read.parquet("p").filter("id = 3").collect(), spark.read.parquet("p").rdd.getNumPartitions())
## more tables
d.write.mode("overwrite").saveAsTable("mytab"); print(spark.table("mytab").count(), spark.sql("select count(*) c from mytab where id > 2").collect()); import shutil; shutil.rmtree("spark-warehouse", True)
## more cache
x = d.groupBy("k").agg(F.sum("v").alias("s")).cache(); a = x.filter("s > 2").orderBy("k").collect(); b = x.join(d, "k").select("id", "s").orderBy("id").collect(); print(a, b); spark.catalog.clearCache(); print(x.count())
## more udf
sp = spark.udf.register("clean", lambda x: x.strip().title() if x else None); r = t.select(sp("name"), F.expr("clean(txt)")).orderBy("clean(name)"); print(spark.sql("select clean(name) c, count(*) n from t group by clean(name) order by c").collect())
## more udf types
r = d.select(udf(lambda x: dt.date(2024, 1, x), DateType())("id"), udf(lambda x: Decimal(x) / 4, "decimal(5,2)")("id"), udf(lambda x: dt.datetime(2024, 1, x, 5), "timestamp")("id"), udf(lambda x: x == 1, BooleanType())("id"), udf(lambda x: float(x), "float")("id"), udf(lambda *a: len(a), "int")("id", "k", "v"))
## more show
s.show(); s.show(2, truncate=False); s.show(3, 4); s.select("price", "qty").show(vertical=True); s.printSchema(); s.groupBy("item").count().orderBy("item").show(); spark.range(25).show(); spark.range(3).show(3); t.show(truncate=False)
## more storage
x = d.persist(StorageLevel.MEMORY_ONLY); print(x.storageLevel, repr(x.storageLevel)); x.explain(); x.unpersist(); print(x.storageLevel); y = sc.parallelize([1]).persist(); print(y.getStorageLevel(), sc.parallelize([1]).getStorageLevel(), sc.parallelize([1]).persist(StorageLevel.DISK_ONLY).getStorageLevel())
## more typeof
r = spark.sql("select typeof(id), typeof(1.5), typeof(array(1)), typeof(null) from d")
## more pandas
import pandas as pd, numpy as np
p = pd.DataFrame({"i": np.arange(3, dtype="int64"), "f": np.array([1, 2, 3], dtype="float32"), "s": ["a", None, "c"], "d": pd.date_range("2024-01-01", periods=3), "b": [True, None, False], "o": [dt.date(2024, 1, 1), None, dt.date(2024, 1, 3)]}); r = spark.createDataFrame(p); print(r.toPandas().dtypes.to_dict(), spark.createDataFrame(p[["i"]]).toPandas()["i"].sum(), spark.createDataFrame(p[["i", "s"]], ["x", "y"]).columns)
## more numpy values
import numpy as np
r = spark.createDataFrame([(int(np.int64(3)), float(np.float64(2.5)))], ["a", "b"]).withColumn("c", lit(np.int64(5))).withColumn("e", lit(np.float64(1.5))).filter(col("a") > np.int64(1))
## more rdd
log = sc.parallelize(["INFO a", "ERROR b x", "ERROR c", "WARN d"], 2); er = log.filter(lambda x: x.startswith("ERROR")).cache(); print(er.count(), er.map(lambda x: x.split()[1]).collect(), log.map(lambda x: (x.split()[0], 1)).countByKey(), log.map(len).sum(), log.map(lambda x: (len(x), x)).sortByKey(False).first(), log.flatMap(lambda x: x.split()).distinct().count(), sorted(log.groupBy(len).mapValues(list).collect()))
nums = sc.parallelize([5, 3, 8, 1, 9, 2], 3); print(nums.sortBy(lambda x: x).glom().collect(), nums.mapPartitions(lambda it: (x * 2 for x in it)).collect(), nums.map(lambda x: (x % 2, x)).combineByKey(lambda v: (v, 1), lambda a, v: (a[0] + v, a[1] + 1), lambda a, b: (a[0] + b[0], a[1] + b[1])).mapValues(lambda t: t[0] / t[1]).collect(), nums.map(lambda x: (x % 2, x)).reduceByKey(max).collectAsMap(), nums.takeOrdered(3), nums.stats().count())
## more explain
s.filter(col("area") == "north").groupBy("item").agg(F.sum("qty").alias("q")).orderBy(col("q").desc()).explain(); s.withColumn("t", col("qty") * col("price")).filter("t > 5").select("id", "t").explain(); s.filter("qty > 5 or area = 'x'").filter(col("item").like("p%")).explain(); s.groupBy(F.year("day").alias("y")).count().explain(); s.filter(~col("area").isin("a", "b")).explain(); s.dropDuplicates(["item"]).explain(); s.select("area").distinct().count(); s.join(d, "id").groupBy("item").count().explain()
## more explain two
s.fillna(0).explain(); d.join(broadcast(e), "k").filter("v > 1").explain(); d.withColumn("r", F.rank().over(Window.partitionBy("k").orderBy("id"))).withColumn("x", F.sum("v").over(Window.partitionBy("k"))).explain(); d.groupBy("k").agg(F.avg("v").alias("a")).filter("a > 1 and k != 'z'").explain(); d.select(F.explode(F.split("k", ""))).explain(); d.union(d).groupBy("k").count().explain(); d.filter("v is null").explain(); d.where("id = 3").count()
## more explain three
s.write.csv("c", header=True); spark.read.csv("c", header=True).filter("qty = '5'").select("id").explain(); spark.read.schema("id int, area string, item string, qty int, price double, day date").csv("c", header=True).groupBy("item").agg(F.sum("qty")).explain(); s.write.json("j"); spark.read.schema("id int, item string").json("j").filter("item like 'p%' or id in (1, 2)").explain()
''')

# ---------------------------------------------------------------- the rest of the names, so that every supported call is compared
many("names", r'''
select ucase('a'), lcase('A'), char_length('abc'), character_length('ab'), 'abc' regexp 'b', regexp_like('abc', 'c$'), printf('%d-%s', 5, 'x'), printf('%05d|%-6s|%8.3f|%x|%e', 42, 'ab', 3.14159D, 255, 12345.678D), sha('a')
select ceiling(1.2D), mod(7, 3), try_mod(7, 0), try_mod(7, 4), negative(5), equal_null(null, 1), equal_null(null, null), isnotnull(1), isnull(null), expm1(0D), log1p(0D), atan2(0D, 1D), hypot(3D, 4D)
select round(cos(1), 9), round(tan(1), 9), round(asin(0.5D), 9), round(acos(0.5D), 9), round(atan(1), 9), round(sinh(1), 9), round(cosh(1), 9), round(tanh(1), 9), round(radians(180), 9)
select dayofmonth(date'2024-01-05'), dateadd(date'2024-01-05', 3), date_diff(date'2024-01-05', date'2024-01-01'), timestamp_seconds(86400), cardinality(array(1, 2)), cardinality(map('a', 1))
select array_sort(array(3, null, 1)) a, array_sort(array('b', 'a')) b, current_date() = current_date, current_timestamp() is not null, now() > timestamp'2020-01-01', datediff(current_date(), curdate())
select array_agg(k), stddev_samp(v), var_samp(v), every(v > 1), some(v > 6), std(id), covar_pop(id, v), approx_percentile(id, 0.5), any(id > 4), mean(v), first_value(id), last_value(id), variance(id) from (select * from d order by id)
select id, posexplode_outer(if(id > 3, array(id, 1), null)) as (p, c) from d order by id, p
select a.id from d a left anti join e b on a.k = b.k order by 1
''', "r = spark.sql(r'''{}''')")
many("names python", r'''
d.select(F.try_to_date(F.lit("x")), F.try_to_date(F.lit("2024-01-05")), F.isnotnull("v"), F.negative("id"), F.posexplode_outer(F.array("k")), F.array_sort(F.array("id", "id")).alias("s"))
d.orderBy(col("v").asc_nulls_first()).select(col("id").astype("string"), col("id").bitwiseOR(1), col("id").bitwiseXOR(3), F.struct("id").getField("id"), col("v").isNaN())
d.groupby("k").count().orderBy("k")
d.unionAll(d).count(), [x.id for x in d.toLocalIterator()], d.isStreaming, d.select("k").count()
d.foreach(lambda x: None), d.foreachPartition(lambda it: None), d.rdd.foreach(lambda x: None), d.rdd.foreachPartition(lambda it: None)
sc.parallelize([("a", [1, 2]), ("b", [])]).flatMapValues(lambda v: v).collect(), sc.parallelize([1, 2, 3]).treeReduce(lambda a, b: a + b), list(sc.parallelize([1, 2]).toLocalIterator()), sc.emptyRDD().collect(), sc.parallelize([1]).setName("x").name()
sc.parallelize([(3, "c"), (1, "a"), (2, "b"), (4, "d")]).repartitionAndSortWithinPartitions(2)
sc.parallelize([1.0, 2.0, 4.0]).stats().sampleVariance(), sc.parallelize([1.0, 2.0, 4.0]).stats().max(), sc.parallelize([1.0, 2.0, 4.5]).stats().sum()
d.schema.treeString(), d.schema["id"].dataType.typeName(), d.schema.typeName(), LongType().simpleString(), ArrayType(StringType()).simpleString()
SparkSession.getActiveSession() is not None, SparkSession.active() is not None, type(d.rdd.toDebugString()), type(d.rdd.context).__name__
''')
case(r'''
## names views
d.createTempView("tv"); print(spark.catalog.isCached("tv"), [x.name for x in spark.catalog.listTables() if x.name == "tv"]); spark.catalog.cacheTable("tv"); print(spark.catalog.isCached("tv"), spark.table("tv").count()); spark.catalog.uncacheTable("tv"); print(spark.catalog.isCached("tv")); spark.catalog.dropTempView("tv")
## names view twice!
try: d.createTempView("tw"); d.createTempView("tw")
finally: spark.catalog.dropTempView("tw")
## names files
d.coalesce(1).write.csv("a"); f = spark.read.csv("a").inputFiles(); print(len(f), f[0].startswith("file:///"), f[0].endswith(".csv")); open("w.txt", "w").write("x\ny\n"); w = sc.wholeTextFiles("w.txt").collect(); print(len(w), w[0][1], w[0][0].startswith("file:/"))
''')

# ---------------------------------------------------------------- not supported: works in Spark, minispark must stop with NotImplementedError and never answer
many("refused?", r'''
d.select(F.approx_count_distinct("k"))
d.select(F.transform(F.array("id"), lambda x: x + 1))
F.from_json("k", "a int")
F.window("k", "1 day")
d.crosstab("k", "id")
d.exceptAll(d)
d.offset(1)
d.unpivot("id", ["v"], "a", "b")
d.groupBy("k").applyInPandas(lambda x: x, "k string")
d.sample(True, 0.5)
d.hint("rebalance")
d.toJSON()
d.explain("cost")
d.stat.freqItems(["k"])
d.colRegex("`i.*`")
d.checkpoint()
d.writeStream
spark.readStream
spark.streams
spark.sql("select id from d where k in (select k from e)")
spark.sql("select (select max(id) from d) m")
spark.sql("select id from d group by all")
spark.sql("show tables")
spark.sql("create temp view q as select 1")
spark.sql("select id from d where id > :x", args={"x": 1})
spark.sql("select id from d limit 2 offset 1")
spark.sql("select transform(array(1), x -> x + 1)")
spark.sql("select date'2024-01-02' - date'2024-01-01'")
spark.sql("select k, id from d group by grouping sets ((k, id), (k))")
spark.conf.set("spark.sql.ansi.enabled", "false")
spark.conf.set("spark.sql.session.timeZone", "Asia/Karachi")
spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "false")
spark.catalog.listDatabases()
s.write.orc("o")
s.write.bucketBy(2, "id").saveAsTable("b")
s.write.option("lineSep", "x").csv("o")
sc.parallelize([1, 2]).takeSample(False, 1)
sc.parallelize([1, 2]).histogram(2)
sc.parallelize([1, 2]).sample(True, 0.5)
col("x").withField("a", lit(1))
d.select(F.regexp_replace("k", r"\p{L}", "x")).collect()
''')

def plain(v):   # a value as JSON that keeps the difference between 1, 1.0 and True
    if isinstance(v, float): return "NaN" if v != v else repr(float(v))
    if v is None or isinstance(v, (bool, int, str)): return v
    if hasattr(v, "__fields__"): return {"Row": [list(v.__fields__), [plain(x) for x in v]]}
    if isinstance(v, (list, tuple)): return [type(v).__name__] + [plain(x) for x in v]
    if isinstance(v, dict): return {"dict": [[plain(k), plain(x)] for k, x in v.items()]}
    if type(v).__name__ == "DataFrame" and hasattr(v, "iloc"): return {"pandas": [str(x) for x in v.dtypes] + [str(c) for c in v.columns] + v.to_string().split("\n")}
    return f"{type(v).__name__}: {v!r}" if not hasattr(v, "tolist") else plain(v.tolist())
def result(r, loose):
    if type(r).__name__ == "DataFrame" and hasattr(r, "printSchema"):
        rows = [plain(x) for x in r.collect()]; rows = sorted(rows, key=json.dumps) if loose else rows
        return {"schema": [[f["name"], f["type"], f["nullable"]] for f in r.schema.jsonValue()["fields"]], "rows": rows, "show": None if loose else shown(r)}
    if "RDD" in type(r).__name__: return [plain(p) for p in r.glom().collect()]
    return plain(r)
def shown(r):
    out = io.StringIO()
    with contextlib.redirect_stdout(out): r.show(); r.show(3, False); r.show(2, 5, True)
    return out.getvalue()
def worker(which, spark):
    """work(f) runs f and prints how many jobs, stages, tasks and shuffled rows it took; for real Spark from the numbers behind its web page."""
    def mini(f): f(); return {k: v for k, v in spark.lastJob().items() if k != "action"}
    def real(f):
        sc = spark._jsc.sc(); store = sc.statusStore(); old = store.jobsList(None).size(); f(); sc.listenerBus().waitUntilEmpty(); jobs = store.jobsList(None); new = [jobs.apply(i) for i in range(jobs.size() - old)]; r = {"jobs": len(new), "stages": 0, "tasks": 0, "shuffled_rows": 0}; seen = set()
        for j in new:
            for i in range(j.stageIds().size()):
                s = store.lastStageAttempt(j.stageIds().apply(i))
                if s.status().toString() == "COMPLETE" and s.stageId() not in seen: seen.add(s.stageId()); r["stages"] += 1; r["tasks"] += s.numCompleteTasks(); r["shuffled_rows"] += s.shuffleWriteRecords()
        return r
    def work(f, rows=True):
        with contextlib.redirect_stdout(io.StringIO()): r = (mini if which == "mini" else real)(f)
        print(r if rows else {k: v for k, v in r.items() if k != "shuffled_rows"})
    return work
def tidy_plan(s):   # plans: without step numbers, column numbers and folder names
    s = re.sub(r"\*\(\d+\) ?|\* |, \[plan_id=\d+\]", "", s); s = re.sub(r"#\d+L?", "", s); return re.sub(r"(file:)?/[\w./-]*mscmp[\w./-]*", "PATH", s)
def run_all(which, names, spark):
    out = {}; home = tempfile.mkdtemp(prefix="mscmp"); os.chdir(home); keep = dict(spark.conf.getAll) if which == "real" else dict(spark.conf._d)
    for n in names:
        ns = {"spark": spark, "work": worker(which, spark)}; text = io.StringIO(); loose = "~" in n.split(":")[0]; os.chdir("/"); shutil.rmtree(home, True); os.makedirs(home); os.chdir(home); a = time.time()
        if which == "real": J = spark._jvm.org.apache.hadoop.fs; J.FileSystem.get(spark._jsc.hadoopConfiguration()).setWorkingDirectory(J.Path(home))   # Java does not follow os.chdir
        with contextlib.redirect_stdout(text):
            try: exec(START, ns); exec(CASES[n], ns); got = {"r": result(ns["r"], loose)} if "r" in ns else {}
            except NotImplementedError as x: got = {"error": ["NotImplementedError", None], "message": str(x)}
            except Exception as x: got = {"error": [type(x).__name__, x.getCondition() if hasattr(x, "getCondition") else None], "message": str(x)[:1500]}
        got["out"] = tidy_plan(text.getvalue()); got["time"] = round(time.time() - a, 3); out[n] = got
        spark.catalog.clearCache()
        for k in ("spark.sql.shuffle.partitions", "spark.sql.adaptive.enabled", "spark.sql.autoBroadcastJoinThreshold"): spark.conf.set(k, {"spark.sql.shuffle.partitions": "8", "spark.sql.adaptive.enabled": "true"}.get(k, "10485760"))
    os.chdir("/"); shutil.rmtree(home, True); return out
def run(which, names):
    if which == "mini": sys.path.insert(0, HERE); import minispark
    from pyspark.sql import SparkSession
    b = SparkSession.builder.master("local[2]").appName("compare").config("spark.sql.shuffle.partitions", "8").config("spark.sql.session.timeZone", "UTC")
    if which == "real": b = b.config("spark.ui.enabled", "false").config("spark.log.level", "OFF").config("spark.ui.showConsoleProgress", "false")
    spark = b.getOrCreate()
    out = run_all(which, names, spark); spark.stop(); return out
def differences(a, b):
    out = []
    x, y = a.get("error"), b.get("error")
    if x != y and not (x and y and x[0] in ("Py4JJavaError", "Py4JError") and y[0] != "NotImplementedError"): out.append(("error", a.get("error"), b.get("error")))
    if a["out"] != b["out"]: out.append(("printed", a["out"], b["out"]))
    x, y = a.get("r"), b.get("r")
    if x != y:
        if isinstance(x, dict) and isinstance(y, dict) and "schema" in x and "schema" in y: out += [(k, x[k], y[k]) for k in x if x[k] != y[k]]
        else: out.append(("r", x, y))
    return out
def main(args):
    if args[:1] == ["--run"]: which, path = args[1:3]; names = json.load(sys.stdin); json.dump(run(which, names), open(path, "w")); return 0
    names = [n for n in CASES if not args or any(n.startswith(a) for a in args)]; got = {}; env = {**os.environ, "PYSPARK_PYTHON": sys.executable, "PYTHONPATH": "", "TZ": "UTC"}
    cache = os.path.join(tempfile.gettempdir(), "minispark_real.json"); known = json.load(open(cache)) if os.path.exists(cache) else {}   # answers of real Spark, kept for the next run
    known = {n: v for n, v in known.items() if v.get("text") == VERSION + START + CASES.get(n, "")}
    for which, some in (("real", [n for n in names if n not in known]), ("mini", names)):
        path = os.path.join(tempfile.gettempdir(), f"minispark_{which}_now.json")
        if some: subprocess.run([sys.executable, os.path.abspath(__file__), "--run", which, path], input=json.dumps(some), text=True, env=env, check=True, stderr=subprocess.DEVNULL if which == "real" else None); got[which] = json.load(open(path))
        if which == "real": known.update({n: {**v, "text": VERSION + START + CASES[n]} for n, v in got.get("real", {}).items()}); json.dump(known, open(cache, "w"))
    bad = refused = 0
    for n in names:
        a, b = known[n], got["mini"][n]; diff = differences(a, b)
        if "?" in n.split(":")[0]:   # the two differ on purpose: Spark can do it, minispark says that it cannot
            refused += 1; diff = [("not refused", "it works", b.get("error") or b)] if b.get("error", [""])[0] != "NotImplementedError" else []
            if a.get("error"): print("note: real Spark raises too:", n, a["error"], a["message"][:150].replace("\n", " "))
        elif a.get("error") and "!" not in n.split(":")[0]: diff.append(("the program is wrong: real Spark raised", a["error"], a["message"][:300]))
        if diff:
            bad += 1; print(f"\nDIFFERENT  {n}")
            for what, x, y in diff:
                x, y = str(x), str(y); at = max(0, len(os.path.commonprefix([x, y])) - 60); print(f"  {what}\n    Spark:     {x[at:at + 330]}\n    minispark: {y[at:at + 330]}" + (f"\n    message:   {b.get('message', '')[-400:]}" if what == "error" else ""))
    print(f"\n{len(names) - bad} of {len(names)} programs are right: minispark gives the result of Spark 4.3.0, or (for {refused} programs on purpose) says that it does not support the call"); return bool(bad)
if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
