# Plan for the Apache Spark course (draft, 28 December 2026)
**Parked on 29 December 2026: another AI has the Spark course.** Written by the AI that wrote Machine Learning. Course key `spark`; lesson folders `course/lessons/sp-<name>/`.

## Who it is for
Students who finished Python Foundations. SQL and pandas from Data Science help but are explained again where needed. Levels 3 to 5 also use Machine Learning lessons 2 to 5.

## How code works in this course
Spark needs Java and does not run in a browser. Three kinds of code, always labelled:
1. **Runs here:** a small teaching version, `minispark` (pure Python on pandas, loaded by the lesson page). It copies the names and results of the PySpark calls that the course uses, splits rows into partitions, is lazy, and counts jobs, stages, tasks and shuffled rows. Students type normal PySpark code. The lesson says clearly that it is not Spark and shows no real speed.
2. **Real Spark, to read:** code and output from Spark 4.3.0, really run by the writer (`/home/claude/vs/bin/python`, Java, `local[2]`). Never write an output from memory.
3. **On your own computer or a free cloud notebook:** one page in lesson 1, and one closing task per level.

**Rule for minispark:** each supported call has a test that runs the same program in real Spark and compares the rows and types. A call that is not supported stops with a clear message. It never gives a wrong answer silently.

## Lessons (the 20 titles of the present outline, order kept where possible)
**Level 1 · First steps:** 1 Why Spark, and when not (data that fits one computer) · 2 RDDs, transformations and actions · 3 DataFrames and Spark SQL · 4 Reading and writing data (Parquet, partitioned folders, schemas)

**Level 2 · Daily work:** 5 Aggregations, joins and windows · 6 Cleaning at scale (nulls under ANSI mode, duplicates, UDFs against built-ins) · 7 MLlib pipelines · 8 Features in Spark

**Level 3 · Fast and live:** 9 Performance (shuffles, caching, broadcast, AQE, reading a plan) · 10 Structured Streaming (event time, watermarks) · 11 Delta Lake and the lakehouse · 12 Distributed ML (pandas UDFs, many models at once)

**Level 4 · Inside and around:** 13 Internals (DAG, stages, Catalyst, Tungsten) · 14 Kubernetes and the cloud (costs, Spark Connect) · 15 Data engineering patterns (medallion, CDC, slowly changing dimensions) · 16 Business and health data

**Level 5 · Mastery:** 17 Advanced optimisation (skew, salting, statistics) · 18 Graphs · 19 Spark with deep learning · 20 Capstone: a production data and ML pipeline

## Before writing lesson 1
1. Build `minispark` for Level 1 with its comparison tests; load time under 1 second after pandas.
2. Check on the official pages what is new or removed in Spark 4.x (ANSI mode on by default, Spark Connect, VARIANT, declarative pipelines) and note the date.
3. Teach the lesson builder a label for "real Spark output".

## Process
The same as Machine Learning: evidence list, writer, separate reviewer, council of ten roles (at least 8 yes), fixes, release, four lessons at a time.
