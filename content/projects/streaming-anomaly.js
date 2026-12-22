// Apache Spark project: real-time anomaly detection on IoT sensor streams. See content/PROJECT_SPEC.md.
// PySpark does not run in the browser: each step implements the streaming engine's behaviour in
// plain Python and pandas, and the instructions show the Structured Streaming code for the cluster.

export default {
  id: 'proj-streaming-anomaly',
  course: 'spark',
  title: 'Real-time anomaly detection on factory sensor streams',
  domain: 'manufacturing',
  level: 'Advanced',
  minutes: 150,
  roles: ['Data engineer', 'Streaming engineer', 'ML engineer'],
  skills: [
    'Micro-batch processing and trigger intervals',
    'Event-time tumbling windows with watermarks for late data',
    'Per-key streaming state with bounded memory',
    'Robust rolling z-scores (median and MAD) for anomaly scoring',
    'Alert de-duplication with a cooldown',
    'Evaluating a detector by precision, recall and end-to-end latency',
  ],
  trend: `Factories, energy grids and fleets stream sensor data continuously and want problems flagged in minutes, not in tomorrow's batch report. Spark Structured Streaming, Apache Flink and Kafka Streams are the common engines; the hard parts are the same in all of them: late data, per-device state, and alerts that people trust enough not to mute.`,
  brief: `You are a data engineer at a plant that runs 12 industrial ovens. Each oven reports its temperature every 10 seconds through a gateway that sometimes buffers readings for minutes before forwarding them. Last month a heating element failed and the overheating went unnoticed for two hours, because the nightly report was the only check.

Your stakeholder, Mei Tanaka, the reliability engineering lead, wants a streaming job that:

1. groups readings into **one-minute event-time windows** per oven, tolerating readings that arrive up to two minutes late,
2. scores each window against that oven's own recent history with a **robust z-score**, so one oven's normal is not another's alarm,
3. raises **one alert per incident**, not one per minute, so the on-call engineer is not flooded,
4. is **measured**: what fraction of alerts are real, what fraction of incidents are caught, and how many minutes after an incident starts the alert fires.

The production job will read from Kafka with Spark Structured Streaming. PySpark cannot run in the browser, so you will implement the engine's behaviour yourself in Python: micro-batches, windows, watermarks and state. Each step shows the Structured Streaming code that does the same on a cluster. Building it by hand is the best way to understand what the engine guarantees, and what it does not.`,
  data: `**make_events(3)** in the setup generates one hour (08:00 to 09:00) of readings for ovens D00 to D11, one every 10 seconds: 4,320 rows with **device_id**, **event_time**, **temp_c** and **arrival_time**. Each oven has its own baseline, a slow sinusoidal drift of about 1 degree and Gaussian noise (sd 0.5). Most readings arrive about 3 seconds after they are taken; 5 percent arrive 20 to 90 seconds late and 2 percent 3 to 8 minutes late. **INCIDENTS** lists four planted faults (device, start, end) during which the oven reads 5 degrees hot; one starts in the middle of a minute. The setup also defines **T0** (08:00) and imports deque, numpy and pandas.`,
  steps: [
    { h: 'Step 1: micro-batches on arrival time',
      md: `Structured Streaming processes an unbounded stream as a series of small batch jobs. With a processing-time trigger of one minute, each micro-batch holds whatever arrived during that minute of wall-clock time, regardless of when the readings were taken.

Write **micro_batches(events, trigger=pd.Timedelta('1min'), start=T0)** returning a list of **(batch_end, batch_df)** tuples. Batch i covers arrival times in [start + i x trigger, start + (i + 1) x trigger), and batch_end is the end of that interval. Include every interval up to the one holding the last arrival, even empty ones, and reset each batch's index. Then create **BATCHES = micro_batches(EVENTS)**.

On the cluster:

~~~python
from pyspark.sql import functions as F

events = (spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", "broker:9092")
    .option("subscribe", "oven-readings")
    .load()
    .select(F.from_json(F.col("value").cast("string"), reading_schema).alias("r"))
    .select("r.*"))

query = (scored_windows.writeStream
    .trigger(processingTime="1 minute")
    .option("checkpointLocation", "/checkpoints/oven-anomaly")
    .outputMode("append")
    .toTable("oven_window_scores"))
~~~

**What a senior engineer checks:** that the job has a checkpoint location. The checkpoint stores Kafka offsets and operator state, so a restarted job resumes where it stopped instead of reprocessing or skipping data. Also that the trigger interval is chosen from the latency requirement and the cost of each batch, not left at the default.`,
      setup: `from collections import deque
import numpy as np
import pandas as pd

T0 = pd.Timestamp('2026-05-04 08:00:00')
INCIDENTS = pd.DataFrame({
    'device_id': ['D03', 'D07', 'D07', 'D10'],
    'start': pd.to_datetime(['2026-05-04 08:14:00', '2026-05-04 08:26:00', '2026-05-04 08:47:00', '2026-05-04 08:38:30']),
    'minutes': [3, 2, 3, 4]})
INCIDENTS['end'] = INCIDENTS['start'] + pd.to_timedelta(INCIDENTS['minutes'], unit='min')

def make_events(seed=3):
    rng = np.random.default_rng(seed)
    devices = ['D%02d' % i for i in range(12)]
    t = T0 + pd.to_timedelta(np.arange(0, 3600, 10), unit='s')
    frames = []
    for i, d in enumerate(devices):
        base = 20 + i + np.sin(np.arange(len(t)) / 360 * 2 * np.pi + i) * 1.0
        v = base + rng.normal(0, 0.5, len(t))
        for _, inc in INCIDENTS[INCIDENTS['device_id'] == d].iterrows():
            v[(t >= inc['start']) & (t < inc['end'])] += 5.0
        frames.append(pd.DataFrame({'device_id': d, 'event_time': t, 'temp_c': v.round(2)}))
    ev = pd.concat(frames, ignore_index=True)
    delay = rng.exponential(3.0, len(ev))
    r = rng.random(len(ev))
    delay[r < 0.05] = rng.uniform(20, 90, (r < 0.05).sum())
    delay[r > 0.98] = rng.uniform(180, 480, (r > 0.98).sum())
    ev['arrival_time'] = ev['event_time'] + pd.to_timedelta(delay, unit='s')
    return ev.sort_values('arrival_time').reset_index(drop=True)

EVENTS = make_events(3)
`,
      starter: `def micro_batches(events, trigger=pd.Timedelta('1min'), start=T0):
    return [(start + trigger, events)]

BATCHES = micro_batches(EVENTS)
`,
      tests: `assert len(BATCHES) == 67, len(BATCHES)
assert sum(len(b) for _, b in BATCHES) == len(EVENTS)
assert BATCHES[0][0] == T0 + pd.Timedelta('1min') and BATCHES[-1][0] == T0 + pd.Timedelta('67min')
for end, b in BATCHES:
    assert ((b['arrival_time'] >= end - pd.Timedelta('1min')) & (b['arrival_time'] < end)).all()
    assert list(b.index) == list(range(len(b)))
edge = EVENTS.iloc[:3].copy()
edge['arrival_time'] = [T0, T0 + pd.Timedelta('59s'), T0 + pd.Timedelta('2min')]
eb = micro_batches(edge)
assert [len(b) for _, b in eb] == [2, 0, 1], 'boundaries belong to the next batch and empty batches are kept'
print('All tests passed!')
`,
    },
    { h: 'Step 2: event-time windows and a watermark',
      md: `Windows must follow **event time** (when the oven measured) not arrival time, or a gateway delay would move readings into the wrong minute. But a stream never knows it has seen everything for a minute. A **watermark** answers "how long do we wait?": it trails the largest event time seen by a fixed delay. A window is final once the watermark passes its end; it is then emitted, and its state is freed.

Write a class **WindowAggregator(window=pd.Timedelta('1min'), delay=pd.Timedelta('2min'))** with attributes **state** (dict (device_id, window_start) -> [sum, count]), **watermark** (None at first) and **late** (count of dropped rows), and a method **process(batch)** that:

1. for each row, computes window_start = event_time floored to the window; if a watermark exists and window_start + window <= watermark, the window is already final, so count the row in late and skip it; otherwise add temp_c to that window's state,
2. after the batch, sets watermark to max(old watermark, the batch's largest event_time - delay) (skip this for an empty batch),
3. emits and removes every window with window_start + window <= watermark, as a DataFrame with columns **device_id, window_start, mean, count**, sorted by device_id then window_start (an empty batch still returns these columns).

Like Spark, the watermark only advances between batches, and output is append mode: each window is emitted once, when final.

~~~python
windowed = (events
    .withWatermark("event_time", "2 minutes")
    .groupBy("device_id", F.window("event_time", "1 minute"))
    .agg(F.avg("temp_c").alias("mean"), F.count("*").alias("count")))
~~~

**What a senior engineer checks:** the delay is a trade-off you must state out loud. A longer delay drops fewer late readings but holds every alert back longer and keeps more state in memory. Spark guarantees not to drop data that is less late than the delay; data later than that may be dropped, so count it, as you do here, and alert if the count grows.`,
      starter: `class WindowAggregator:
    def __init__(self, window=pd.Timedelta('1min'), delay=pd.Timedelta('2min')):
        self.window, self.delay = window, delay
        self.state = {}
        self.watermark = None
        self.late = 0

    def process(self, batch):
        return pd.DataFrame(columns=['device_id', 'window_start', 'mean', 'count'])
`,
      tests: `def mk(rows):
    return pd.DataFrame({'device_id': [r[0] for r in rows],
                         'event_time': [pd.Timestamp('2026-05-04 ' + r[1]) for r in rows],
                         'temp_c': [r[2] for r in rows]})
a = WindowAggregator()
out = a.process(mk([('A', '08:00:10', 1.0), ('A', '08:00:50', 3.0), ('A', '08:02:30', 5.0)]))
assert len(out) == 0 and a.watermark == pd.Timestamp('2026-05-04 08:00:30')
out = a.process(mk([('A', '08:03:05', 7.0), ('A', '08:00:40', 104.0)]))
assert a.late == 0, 'a reading within the delay must be kept'
assert len(out) == 1 and out.loc[0, 'window_start'] == pd.Timestamp('2026-05-04 08:00') and out.loc[0, 'count'] == 3
assert abs(out.loc[0, 'mean'] - 36.0) < 1e-9
out = a.process(mk([('A', '08:00:20', 50.0), ('A', '08:05:00', 1.0)]))
assert a.late == 1, 'a reading for a closed window is dropped and counted'
assert out['window_start'].tolist() == [pd.Timestamp('2026-05-04 08:02')] and out.loc[0, 'mean'] == 5.0
empty = a.process(mk([]))
assert list(empty.columns) == ['device_id', 'window_start', 'mean', 'count'] and len(empty) == 0
full = WindowAggregator()
emitted = pd.concat([full.process(b) for _, b in BATCHES], ignore_index=True)
assert emitted['count'].sum() + full.late + sum(c for _, c in full.state.values()) == len(EVENTS), 'every reading is accounted for'
assert full.late > 0 and not emitted.duplicated(['device_id', 'window_start']).any()
print('All tests passed!')
`,
    },
    { h: 'Step 3: a robust rolling z-score per oven',
      md: `Each oven has its own normal temperature, so score every window against **that oven's** recent windows. Use the median and the median absolute deviation (MAD) rather than the mean and standard deviation: a fault inflates the standard deviation and hides itself, while the median and MAD barely move.

For a window mean x and the oven's previous window means h:

z = 0.6745 (x - median(h)) / max(MAD(h), mad_floor), with MAD(h) = median(|h_j - median(h)|)

The constant 0.6745 puts z on the scale of an ordinary z-score for normal data. mad_floor stops a perfectly flat sensor from dividing by zero.

Write a class **RobustScorer(history=30, min_history=10, mad_floor=0.05)** keeping a per-device deque(maxlen=history) of previous window means, with a method **score(windows)** that sorts the windows by window_start then device_id (index reset), computes z for each row from that device's history **before** adding the current mean (z is NaN while the history has fewer than min_history values), then appends the mean. Return the windows with a new column **z**.

On the cluster the scoring runs once per micro-batch, on the windows the aggregation just closed:

~~~python
def score_batch(closed_windows, batch_id):
    pdf = closed_windows.toPandas()        # one minute of closed windows: small
    scored = scorer.score(pdf)             # history loaded from and saved to a state table
    (spark.createDataFrame(scored).write.format("delta")
        .mode("append").saveAsTable("oven_window_scores"))

query = windowed.writeStream.foreachBatch(score_batch).outputMode("append").start()
~~~

**What a senior engineer checks:** where the history lives. In this sketch it is in driver memory and lost on restart; production keeps it in a state table or in Spark's own state store (transformWithStateInPandas in Spark 4). Bounding it with maxlen keeps memory per device constant however long the job runs.`,
      starter: `class RobustScorer:
    def __init__(self, history=30, min_history=10, mad_floor=0.05):
        self.history, self.min_history, self.mad_floor = history, min_history, mad_floor
        self.hist = {}

    def score(self, windows):
        return windows.assign(z=0.0)
`,
      tests: `s = RobustScorer()
means = [10.0, 10.2, 9.9, 10.1, 10.0, 9.8, 10.3, 10.1, 9.9, 10.0, 10.2, 15.0]
w = pd.DataFrame({'device_id': 'A', 'window_start': T0 + pd.to_timedelta(np.arange(12), unit='min'),
                  'mean': means, 'count': 6})
out = s.score(w.iloc[::-1])
assert out['window_start'].is_monotonic_increasing and list(out.index) == list(range(12))
assert out['z'].iloc[:10].isna().all()
h = np.array(means[:10])
med = np.median(h)
mad = np.median(np.abs(h - med))
assert abs(out['z'].iloc[10] - 0.6745 * (10.2 - med) / mad) < 1e-9
h = np.array(means[:11])
med = np.median(h)
assert abs(out['z'].iloc[11] - 0.6745 * (15.0 - med) / max(np.median(np.abs(h - med)), 0.05)) < 1e-9
assert out['z'].iloc[11] > 20
flat = RobustScorer(min_history=3)
fw = pd.DataFrame({'device_id': 'B', 'window_start': T0 + pd.to_timedelta(np.arange(4), unit='min'), 'mean': [5.0, 5.0, 5.0, 5.1], 'count': 6})
assert abs(flat.score(fw)['z'].iloc[3] - 0.6745 * 0.1 / 0.05) < 1e-9, 'mad_floor guards a flat history'
big = pd.DataFrame({'device_id': 'C', 'window_start': T0 + pd.to_timedelta(np.arange(45), unit='min'), 'mean': 1.0, 'count': 6})
s.score(big)
assert len(s.hist['C']) == 30 and len(s.hist['A']) == 12
print('All tests passed!')
`,
    },
    { h: 'Step 4: one alert per incident',
      md: `A fault that lasts four minutes produces four anomalous windows. Paging someone four times teaches them to ignore the pager. Write a class **AlertManager(threshold=4.0, cooldown=pd.Timedelta('5min'))** with a method **process(scored, processed_at)** that walks the rows in order and returns a list of alert dicts {'device_id', 'window_start', 'z', 'emitted_at': processed_at}:

- a row is anomalous if |z| > threshold (NaN is never anomalous; both hot and cold faults count),
- an anomalous row raises an alert only if that device has no previous anomalous window, or its last anomalous window started more than cooldown earlier,
- every anomalous row, alerted or not, updates the device's last anomalous window.

The last rule matters: a fault that keeps going keeps extending its own suppression, so a 20-minute incident still produces one alert, while a new fault after a quiet gap produces a new one.

**What a senior engineer checks:** that de-duplication state is per device (one oven's alert must never suppress another's), and that a resolved incident can be closed explicitly in the paging tool. In production the alert also carries a link to the oven's recent readings, so the engineer can judge it in seconds.`,
      starter: `class AlertManager:
    def __init__(self, threshold=4.0, cooldown=pd.Timedelta('5min')):
        self.threshold, self.cooldown = threshold, cooldown
        self.last_flag = {}

    def process(self, scored, processed_at):
        return []
`,
      tests: `m = AlertManager()
def rows(items):
    return pd.DataFrame({'device_id': [i[0] for i in items],
                         'window_start': [T0 + pd.Timedelta(minutes=i[1]) for i in items],
                         'z': [i[2] for i in items]})
a1 = m.process(rows([('A', 10, 5.0), ('B', 10, np.nan), ('B', 11, 1.0)]), T0 + pd.Timedelta(minutes=14))
assert len(a1) == 1 and a1[0] == {'device_id': 'A', 'window_start': T0 + pd.Timedelta(minutes=10), 'z': 5.0, 'emitted_at': T0 + pd.Timedelta(minutes=14)}, a1
a2 = m.process(rows([('A', 11, 6.0), ('B', 11, -4.5)]), T0 + pd.Timedelta(minutes=15))
assert [x['device_id'] for x in a2] == ['B'], 'A is suppressed, B is independent and cold faults count'
a3 = m.process(rows([('A', 14, 5.0)]), T0 + pd.Timedelta(minutes=18))
assert a3 == [], 'ongoing incident extends the suppression'
a4 = m.process(rows([('A', 20, 4.5)]), T0 + pd.Timedelta(minutes=24))
assert len(a4) == 1 and a4[0]['window_start'] == T0 + pd.Timedelta(minutes=20)
assert m.process(rows([('A', 30, 4.0)]), T0) == [], 'threshold is strict'
print('All tests passed!')
`,
    },
    { h: 'Step 5: run the stream end to end',
      md: `Compose the pieces into the job. Write **score_stream(events, delay=pd.Timedelta('2min'))** that creates one WindowAggregator (with that delay) and one RobustScorer, runs every micro-batch from micro_batches(events) through the aggregator and, when windows are emitted, through the scorer, adding a column **processed_at** (the batch end). Return **(scored, stats)** where scored concatenates all scored windows (index reset) and stats is {'batches', 'late_dropped', 'windows_emitted'}.

Then write **alerts_from(scored, threshold=4.0, cooldown=pd.Timedelta('5min'))** that replays the scored windows through a fresh AlertManager one processed_at group at a time, in time order, and returns a DataFrame with columns **device_id, window_start, z, emitted_at**.

Create **scored, stream_stats = score_stream(EVENTS)** and **alerts = alerts_from(scored)**.

Separating scoring from alerting is a real design choice: scored windows are stored, so you can replay them with a new threshold without rerunning the stream. You will use that in the next step.

**What a senior engineer checks:** an invariant that must hold for every alert. No alert can be emitted before its window has closed and the watermark has passed it, so emitted_at is at least window_start + window + delay. If that ever fails, the job is reading from the future, which in a backtest usually means the replay is leaking data.`,
      starter: `def score_stream(events, delay=pd.Timedelta('2min')):
    return pd.DataFrame(), {}

def alerts_from(scored, threshold=4.0, cooldown=pd.Timedelta('5min')):
    return pd.DataFrame(columns=['device_id', 'window_start', 'z', 'emitted_at'])

scored, stream_stats = score_stream(EVENTS)
alerts = alerts_from(scored)
`,
      tests: `assert stream_stats['batches'] == 67 and stream_stats['late_dropped'] > 0
assert stream_stats['windows_emitted'] == len(scored) and len(scored) > 600
assert scored['z'].isna().sum() == 12 * 10, 'ten warm-up windows per oven'
assert {'device_id', 'window_start', 'mean', 'count', 'z', 'processed_at'} <= set(scored.columns)
assert list(alerts.columns) == ['device_id', 'window_start', 'z', 'emitted_at'] and len(alerts) > 0
assert (alerts['emitted_at'] >= alerts['window_start'] + pd.Timedelta('3min')).all(), 'no alert before its window is final'
for dev, g in alerts.groupby('device_id'):
    assert (g['window_start'].sort_values().diff().dropna() > pd.Timedelta('5min')).all(), dev
for inc in INCIDENTS.itertuples():
    hit = alerts[(alerts['device_id'] == inc.device_id) & (alerts['window_start'] >= inc.start - pd.Timedelta('1min')) & (alerts['window_start'] < inc.end)]
    assert len(hit) == 1, ('each planted incident gets exactly one alert', inc.device_id, inc.start)
print(stream_stats)
print('All tests passed!')
`,
    },
    { h: 'Step 6: precision, recall and latency',
      md: `A detector nobody has measured is a guess. Write **evaluate_alerts(alerts, incidents, window=pd.Timedelta('1min'))** returning a dict with:

- **alerts**: the number of alerts,
- **precision**: the share of alerts that match an incident (same device, window_start at or after the incident start minus one window, and before the incident end); 0.0 if there are no alerts,
- **recall**: the share of incidents with at least one matching alert,
- **false_alerts**: alerts that match no incident,
- **median_latency_s**: over detected incidents, the median of (first matching alert's emitted_at - incident start) in seconds (NaN if none).

The window minus one allows for a fault that starts mid-minute, as the D10 fault does. Then replay the stored scores with three thresholds: **sweep = {t: evaluate_alerts(alerts_from(scored, t), INCIDENTS) for t in (4.0, 5.0, 6.0)}**.

Read the sweep as Mei would. A low threshold catches every fault but most alerts are false, and several cluster just after the ten-window warm-up, when the history is short and the MAD is noisy. A high threshold makes every alert real but misses a fault. Latency is about four minutes whatever the threshold: one minute for the window to close, two for the watermark, up to one for the trigger. Only a shorter delay buys it back, at the cost of more dropped readings; try score_stream(EVENTS, delay=pd.Timedelta('30s')) and compare late_dropped.

**What a senior engineer checks:** that the threshold is chosen from the sweep and the cost of each error (a missed overheating against a needless walk to the oven), written down, and re-evaluated on new labelled incidents, not tuned once and forgotten.`,
      starter: `def evaluate_alerts(alerts, incidents, window=pd.Timedelta('1min')):
    return {'alerts': len(alerts), 'precision': 1.0, 'recall': 1.0, 'false_alerts': 0, 'median_latency_s': 0.0}

sweep = {t: evaluate_alerts(alerts_from(scored, t), INCIDENTS) for t in (4.0, 5.0, 6.0)}
`,
      tests: `inc = pd.DataFrame({'device_id': ['A', 'B'], 'start': [T0 + pd.Timedelta('10min'), T0 + pd.Timedelta('30min')],
                    'end': [T0 + pd.Timedelta('13min'), T0 + pd.Timedelta('32min')]})
al = pd.DataFrame({'device_id': ['A', 'A', 'C'],
                   'window_start': [T0 + pd.Timedelta('9min'), T0 + pd.Timedelta('20min'), T0 + pd.Timedelta('10min')],
                   'z': [5.0, 5.0, 5.0],
                   'emitted_at': [T0 + pd.Timedelta('13min'), T0 + pd.Timedelta('24min'), T0 + pd.Timedelta('14min')]})
r = evaluate_alerts(al, inc)
assert r['alerts'] == 3 and abs(r['precision'] - 1 / 3) < 1e-12 and r['recall'] == 0.5 and r['false_alerts'] == 2, r
assert r['median_latency_s'] == 180.0
assert evaluate_alerts(al.iloc[0:0], inc)['precision'] == 0.0
assert set(sweep) == {4.0, 5.0, 6.0}
p = [sweep[t]['precision'] for t in (4.0, 5.0, 6.0)]
rc = [sweep[t]['recall'] for t in (4.0, 5.0, 6.0)]
assert p[0] < p[1] < p[2] and rc[0] == rc[1] == 1.0 and rc[2] < 1.0, (p, rc)
assert sweep[4.0]['false_alerts'] > sweep[6.0]['false_alerts'] == 0
assert 180 <= sweep[5.0]['median_latency_s'] <= 300
for t, v in sweep.items():
    print(t, v)
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Explains event time, processing time and the watermark with a concrete late reading from the data, and states the delay trade-off with the measured late_dropped counts.',
    'Shows that every reading is accounted for (emitted, dropped late, or still in open state) and that each window is emitted exactly once.',
    'Justifies the robust z-score over a mean and standard deviation, and discusses the warm-up period and the sinusoidal drift as sources of false alerts.',
    'Presents the threshold sweep as a table with precision, recall and latency, recommends a threshold and argues for it from the cost of each kind of error.',
    'Maps each step to the Structured Streaming code that runs it on the cluster, including where state lives and what the checkpoint protects.',
  ],
  stretch: [
    "Remove the drift before scoring (for example score the difference from the oven's median over the last hour, or from its neighbours on the same line) and show the effect on false alerts at threshold 4.",
    'Add a second detector for stuck sensors: a window whose readings have near-zero spread for five minutes in a row.',
    "Make the scorer's history survive a restart by saving it to a sqlite3 table after each batch and reloading it, and prove the restarted run produces the same alerts.",
    'At production scale: run the job on Spark Structured Streaming from Kafka with a checkpoint on cloud storage, keep per-device history in transformWithStateInPandas state with a TTL, and send alerts to the paging tool from foreachBatch with the batch id as an idempotency key.',
  ],
  tools: ['Apache Spark Structured Streaming', 'Apache Kafka', 'Delta Lake', 'Apache Flink', 'Grafana', 'PagerDuty'],
};
