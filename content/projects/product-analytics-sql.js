export default {
  id: 'proj-product-analytics-sql', course: 'ds', title: 'Product analytics with SQL: engagement, funnel, retention and revenue', domain: 'technology',
  level: 'Beginner', minutes: 140,
  roles: ['Product analyst', 'Data analyst', 'Analytics engineer'],
  skills: ['Loading and de-duplicating event logs', 'Daily active users with rolling averages', 'Conversion funnels from event data', 'Weekly cohort retention with window functions', 'ARPU and ARPPU with correct joins', 'Verifying SQL results independently in pandas'],
  trend: `Almost every app and SaaS company logs user events into a warehouse and answers product questions with SQL: how many people are active, where they drop out of the funnel, whether new cohorts stick around, and what each user is worth. SQL remains the most requested skill in analyst job adverts, and interview loops for product and data analyst roles usually include a live SQL round on exactly these metrics.`,
  brief: `You have just joined a meal-planning app as its first product analyst. The app logs every session, the moment a user **activates** (creates their first weekly meal plan) and every **purchase** of a grocery box. Sofia, the head of product, opens the weekly metrics meeting with a dashboard nobody fully trusts: the active-user number jumped when the logging library was upgraded, and two teams quote different conversion rates.

She asks you to rebuild four core metrics from the raw tables, in SQL, so they can go into the warehouse and the dashboard:

1. **Daily active users** (DAU), with a 7-day rolling average.
2. A **signup → activation → purchase funnel**.
3. **Weekly cohort retention**.
4. **Revenue per user** by acquisition channel.

You will use Python's built-in sqlite3 module with an in-memory database, so everything runs in the browser. The SQL you write is standard enough to move to a warehouse such as BigQuery, Snowflake or PostgreSQL with small changes to the date functions. At the end you verify every metric independently with pandas, because a metric that has not been checked by a second method should not go on a dashboard.

*The data are synthetic and all revenue figures are illustrative.*`,
  data: `The step 1 setup defines **make_product_data(n_users=2000, seed=5)**, which returns two DataFrames, **USERS** and **EVENTS**, plus a helper **q(conn, sql)** that runs a query and returns a DataFrame.

- **users**: user_id, signup_date (text, 'YYYY-MM-DD', between 5 January and 1 March 2026), channel (organic, paid_search, social, referral).
- **events**: user_id, event_time (text, 'YYYY-MM-DD HH:MM:SS'), event_type ('session', 'activate' or 'purchase') and revenue (purchases only, otherwise NULL). Data run to 29 March 2026.

Every user has a session on their signup day. About half activate within their first week, depending on channel. Activated users come back more often and some buy boxes. Like real logs, about 1% of event rows are exact duplicates caused by client retries, and users sometimes have two sessions on the same day.`,
  steps: [
    { h: 'Step 1: Load the tables and remove duplicate events', md: `Analysts rarely get clean data. The first job is to load it and check it.

Write:

- **SQL_DUPLICATES**: a query returning one row and one column, duplicate_rows, equal to the number of rows in events minus the number of distinct rows. (A subquery such as SELECT COUNT(*) FROM (SELECT DISTINCT * FROM events) helps.)
- **SQL_CLEAN**: a statement that creates the table **events_clean** containing the distinct rows of events.
- **load_db(users, events)**: open sqlite3.connect(':memory:'), write both DataFrames with DataFrame.to_sql(name, conn, index=False) as tables users and events, execute SQL_CLEAN, and return the connection.

You should find 157 duplicate rows out of 15,890. They come from the app resending events when the network drops. Removing exact duplicates is safe here because two genuine events never share the same user, second and type; in a real system you would de-duplicate on an event_id instead, which is why good tracking plans give every event a unique id.

Senior check: never fix data quietly. Report the duplicate count, decide with the engineers whether the fix belongs in the pipeline, and leave the raw table untouched so the cleaning step can be audited. All later steps read from events_clean.`,
      setup: `import sqlite3
from datetime import datetime, timedelta
import numpy as np, pandas as pd
START, END = datetime(2026, 1, 5), datetime(2026, 3, 30)
def make_product_data(n_users=2000, seed=5):
    rng = np.random.default_rng(seed)
    channels = ['organic', 'paid_search', 'social', 'referral']
    ch = rng.choice(4, size=n_users, p=[0.4, 0.3, 0.2, 0.1])
    signup_day = rng.integers(0, 56, size=n_users)
    activated = rng.random(n_users) < np.array([0.55, 0.40, 0.30, 0.65])[ch]
    users, events = [], []
    fmt = '%Y-%m-%d %H:%M:%S'
    for u in range(n_users):
        s = START + timedelta(days=int(signup_day[u]))
        users.append((u + 1, s.strftime('%Y-%m-%d'), channels[ch[u]]))
        n_days = (END - s).days
        d = np.arange(n_days)
        act = int(rng.integers(0, 7)) if activated[u] else n_days
        p = np.where(d >= act, 0.25, 0.06) * np.exp(-d / 40)
        active = rng.random(n_days) < p
        active[0] = True
        if act < n_days:
            active[act] = True
        secs = rng.integers(8 * 3600, 23 * 3600, size=n_days)
        buy = (rng.random(n_days) < 0.08) & (d >= act) & active
        amount = np.round(rng.lognormal(3.2, 0.5, size=n_days), 2)
        again = rng.random(n_days) < 0.3
        for k in np.flatnonzero(active):
            t = s + timedelta(days=int(k), seconds=int(secs[k]))
            events.append((u + 1, t.strftime(fmt), 'session', None))
            if again[k]:
                events.append((u + 1, (t + timedelta(minutes=30)).strftime(fmt), 'session', None))
            if k == act:
                events.append((u + 1, (t + timedelta(minutes=5)).strftime(fmt), 'activate', None))
            if buy[k]:
                events.append((u + 1, (t + timedelta(minutes=20)).strftime(fmt), 'purchase', float(amount[k])))
    users = pd.DataFrame(users, columns=['user_id', 'signup_date', 'channel'])
    events = pd.DataFrame(events, columns=['user_id', 'event_time', 'event_type', 'revenue'])
    dup = events.sample(frac=0.01, random_state=seed)
    events = pd.concat([events, dup]).sort_values(['event_time', 'user_id'], kind='stable').reset_index(drop=True)
    return users, events
USERS, EVENTS = make_product_data()
def q(conn, sql):
    return pd.read_sql_query(sql, conn)
`,
      starter: `SQL_DUPLICATES = """
-- your query
"""

SQL_CLEAN = """
-- your CREATE TABLE ... AS SELECT statement
"""

def load_db(users, events):
    pass
`,
      tests: `conn = load_db(USERS, EVENTS)
assert q(conn, SQL_DUPLICATES).iloc[0, 0] == 157
assert q(conn, "SELECT COUNT(*) FROM events").iloc[0, 0] == 15890
assert q(conn, "SELECT COUNT(*) FROM events_clean").iloc[0, 0] == 15733 == len(EVENTS.drop_duplicates())
assert q(conn, "SELECT COUNT(*) FROM users").iloc[0, 0] == 2000
assert abs(q(conn, "SELECT SUM(revenue) FROM events_clean").iloc[0, 0] - 15751.22) < 0.01
print('All tests passed!')
`,
    },
    { h: 'Step 2: Daily active users and a rolling average', md: `Define the metric before writing the query. Here a user is **active** on a day if they have at least one session event that day. Write **SQL_DAU** returning columns day, dau and dau_7d, ordered by day:

- day: date(event_time), which SQLite gives as 'YYYY-MM-DD'
- dau: the number of **distinct** users with a session that day
- dau_7d: the average of dau over that day and the six before it, rounded to 2 decimals

Compute the daily counts in a CTE (WITH daily AS (...)), then add the rolling average with a window function: AVG(dau) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW). The window looks at neighbouring rows without collapsing them, which GROUP BY cannot do.

Why DISTINCT? About 30% of active days include a second session, so COUNT(*) counts sessions, not people. That is exactly the kind of bug that makes a dashboard jump after a logging change. Why a 7-day average? Usage in consumer apps often has a weekly rhythm, and the rolling average shows the trend without it.

Senior check: the first six values of dau_7d average fewer than seven days, and this table has a row only for days with at least one active user. On a quiet product, missing days would make the window span more than a week; the fix is to join to a calendar table. Here every day has activity, so you get 84 rows.`,
      starter: `SQL_DAU = """
-- your query
"""
`,
      tests: `conn = load_db(USERS, EVENTS)
d = q(conn, SQL_DAU)
assert list(d.columns) == ['day', 'dau', 'dau_7d']
assert len(d) == 84 and d.day.iloc[0] == '2026-01-05' and d.day.iloc[-1] == '2026-03-29'
assert list(d.dau.iloc[:3]) == [23, 35, 48], list(d.dau.iloc[:3])
assert d.dau.sum() == 10896 and d.dau.max() == 214
assert abs(d.dau_7d.iloc[1] - 29.0) < 1e-9 and abs(d.dau_7d.iloc[6] - d.dau.iloc[:7].mean()) < 0.006
assert abs(d.dau_7d.iloc[-1] - d.dau.iloc[-7:].mean()) < 0.006
print('All tests passed!')
`,
    },
    { h: 'Step 3: The signup to activation to purchase funnel', md: `A funnel counts how many users reach each stage. The details decide whether the numbers mean anything, so fix them first:

- Stage 1, **signups**: users who signed up on or before 28 February 2026.
- Stage 2, **activated_7d**: of those, users whose first activate event is less than 7 days after signup.
- Stage 3, **purchased_30d**: of those signups, users whose first purchase is less than 30 days after signup.

Why the cut-off date? Data end on 29 March. A user who signed up on 25 March has had four days to buy, so including them drags the purchase rate down for reasons that have nothing to do with the product. Restricting to **mature** cohorts, users who have all had the full 30 days, is the standard fix, and forgetting it is one of the most common funnel mistakes.

Write **SQL_FUNNEL** returning one row with columns signups, activated_7d and purchased_30d. A clean structure is two CTEs: one with each user's first activation and first purchase time, using MIN(CASE WHEN event_type = 'activate' THEN event_time END), and one joining users to it with a **LEFT JOIN** so that users with no events at those stages are kept. Then count with SUM of conditions; julianday(a) − julianday(b) gives the gap in days.

Expect 1,949 signups, 953 activated within a week (49%) and 320 buying within 30 days (16%). Senior check: state whether each stage is "of all signups" or "of the previous stage". Two teams quoting different conversion rates are often both right, with different denominators.`,
      starter: `SQL_FUNNEL = """
-- your query
"""
`,
      tests: `conn = load_db(USERS, EVENTS)
f = q(conn, SQL_FUNNEL)
assert list(f.columns) == ['signups', 'activated_7d', 'purchased_30d']
assert len(f) == 1
r = f.iloc[0]
assert r.signups == 1949, r.signups
assert r.activated_7d == 953 and r.purchased_30d == 320, r
assert r.signups > r.activated_7d > r.purchased_30d
print('All tests passed!')
`,
    },
    { h: 'Step 4: Weekly cohort retention with window functions', md: `Retention asks: of the users who joined in a given week, what share came back in each week after? It is the metric product teams watch most closely, because growth without retention is a leaky bucket.

Write **SQL_RETENTION** returning cohort_week, week_number, active_users and retention, ordered by cohort_week then week_number:

- cohort_week: whole weeks from 5 January 2026 to the user's signup date, CAST((julianday(signup_date) − julianday('2026-01-05')) / 7 AS INTEGER), so 0 to 7.
- week_number: whole weeks from the user's signup date to the day of a session event, computed the same way with date(event_time). Week 0 is the first seven days.
- active_users: distinct users of that cohort with a session in that week.
- retention: active_users divided by the cohort's week-0 count, rounded to 4 decimals. Because everyone has a session on signup day, week 0 holds the whole cohort, so you can get the denominator with **FIRST_VALUE(active_users) OVER (PARTITION BY cohort_week ORDER BY week_number)**. Multiply by 1.0 first, or SQLite does integer division.

Keep only rows with cohort_week + week_number ≤ 10. That keeps a cell only when **every** member of the cohort has been observed for the whole of that week. Without the filter the newest cohorts' last weeks look terrible simply because the week has not finished.

You should get 60 rows. Week-1 retention averages about 52% across cohorts and decays to about 15% by week 10. Senior check: read the table both ways. Down a column, are newer cohorts retaining better than older ones? Along a row, is the curve flattening (a loyal core) or heading to zero?`,
      starter: `SQL_RETENTION = """
-- your query
"""
`,
      tests: `conn = load_db(USERS, EVENTS)
r = q(conn, SQL_RETENTION)
assert list(r.columns) == ['cohort_week', 'week_number', 'active_users', 'retention']
assert len(r) == 60, len(r)
assert (r[r.week_number == 0].retention == 1).all()
assert (r.cohort_week + r.week_number <= 10).all() and r.cohort_week.max() == 7
c0 = r[r.cohort_week == 0].set_index('week_number')
assert c0.active_users[0] == 272 and c0.active_users[1] == 147 and abs(c0.retention[1] - 0.5404) < 1e-4
assert (USERS.signup_date < '2026-01-12').sum() == 272
m = r.groupby('week_number').retention.mean()
assert abs(m[1] - 0.521) < 0.002 and m[10] < m[5] < m[1]
print('All tests passed!')
`,
    },
    { h: 'Step 5: Revenue per user by channel', md: `Marketing wants to know which acquisition channels bring valuable users, not just many users. Two standard metrics:

- **ARPU** (average revenue per user) = total revenue / all users in the group, including the many who paid nothing.
- **ARPPU** (average revenue per paying user) = total revenue / users who paid at least once.

ARPU is the one to compare with acquisition cost. ARPPU tells you how much payers spend, and the gap between them is the payer rate.

Write **SQL_ARPU** returning channel, users, payers, revenue, arpu and arppu, ordered by arpu from highest to lowest. Round revenue to 2 decimals and arpu and arppu to 4. Use a CTE that sums revenue per paying user from events_clean, then **LEFT JOIN** it to users and group by channel. COUNT(r.user_id) counts only matched rows, which gives payers. Use COALESCE(SUM(r.revenue), 0) so a channel with no payers would show 0, not NULL.

The LEFT JOIN is the point of this step. With an inner join, non-paying users vanish before you divide, and "ARPU" silently becomes ARPPU, several times too high. It is one of the most common SQL mistakes in analytics and a favourite interview question.

Referral users come out on top at about 12.29 per user, followed by organic at about 9.02, while social users bring about 5.30. Senior check: these are not like-for-like, because users who signed up in March have had less time to spend. Before Sofia compares channels, either restrict to mature cohorts as in step 3 or compare revenue within a fixed number of days of signup.`,
      starter: `SQL_ARPU = """
-- your query
"""
`,
      tests: `conn = load_db(USERS, EVENTS)
a = q(conn, SQL_ARPU)
assert list(a.columns) == ['channel', 'users', 'payers', 'revenue', 'arpu', 'arppu']
assert list(a.channel) == ['referral', 'organic', 'paid_search', 'social'], list(a.channel)
assert a.users.sum() == 2000 and abs(a.revenue.sum() - 15751.22) < 0.05
ref = a.set_index('channel').loc['referral']
assert ref.users == 197 and ref.payers == 62 and abs(ref.arpu - 12.2914) < 1e-4 and abs(ref.arppu - 39.0550) < 1e-4
assert (a.arppu > a.arpu).all()
print('All tests passed!')
`,
    },
    { h: 'Step 6: Verify every metric independently in pandas', md: `A metric that goes on a company dashboard should be computed twice, by two methods, and the results compared. Analytics engineers build these checks into pipelines as data tests. Here you write them in pandas, straight from the raw DataFrames, without touching SQL.

Write:

- **pandas_dau(events)**: drop duplicate rows, keep sessions, and return a Series indexed by day ('YYYY-MM-DD', the first 10 characters of event_time) with the number of distinct users.
- **pandas_funnel(users, events)**: return a dict with 'signups', 'activated_7d' and 'purchased_30d' using the same definitions as step 3. Convert times with pd.to_datetime and measure gaps in days with .dt.total_seconds() / 86400.
- **pandas_arpu(users, events)**: return a Series indexed by channel with revenue per user, filling users who never paid with 0.
- **verify(conn, users, events, sql_dau=None, sql_funnel=None, sql_arpu=None)**: run the given SQL (or your SQL_DAU, SQL_FUNNEL and SQL_ARPU when None) and return {'dau': bool, 'funnel': bool, 'arpu': bool}, each True only if SQL and pandas agree (exactly for counts, within 0.001 for ARPU).

The tests feed verify three classic bugs: COUNT(*) instead of COUNT(DISTINCT user_id) in DAU, an inner join in ARPU, and a funnel without the maturity filter. Your checks must catch each one.

Senior check: agreement between two methods catches coding errors, not definition errors. If both versions use the wrong definition of "active", they will agree and both be wrong. That is why the definitions you wrote at the top of each step belong in the metric's documentation, next to the query.`,
      starter: `def pandas_dau(events):
    pass

def pandas_funnel(users, events):
    pass

def pandas_arpu(users, events):
    pass

def verify(conn, users, events, sql_dau=None, sql_funnel=None, sql_arpu=None):
    pass
`,
      tests: `conn = load_db(USERS, EVENTS)
d = pandas_dau(EVENTS)
assert len(d) == 84 and d.sum() == 10896 and d['2026-01-06'] == 35
assert pandas_funnel(USERS, EVENTS) == {'signups': 1949, 'activated_7d': 953, 'purchased_30d': 320}
a = pandas_arpu(USERS, EVENTS)
assert abs(a['referral'] - 12.2914) < 1e-3 and abs(a['social'] - 5.3032) < 1e-3
assert verify(conn, USERS, EVENTS) == {'dau': True, 'funnel': True, 'arpu': True}
# The broken queries are written out in full, so your own SQL can be phrased any way you like.
bad_dau = """WITH daily AS (SELECT date(event_time) AS day, COUNT(*) AS dau FROM events_clean WHERE event_type = 'session' GROUP BY day)
SELECT day, dau, ROUND(AVG(dau) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS dau_7d FROM daily ORDER BY day"""
bad_arpu = """WITH rev AS (SELECT user_id, SUM(revenue) AS revenue FROM events_clean WHERE event_type = 'purchase' GROUP BY user_id)
SELECT u.channel, COUNT(*) AS users, COUNT(r.user_id) AS payers, ROUND(COALESCE(SUM(r.revenue), 0), 2) AS revenue,
       ROUND(COALESCE(SUM(r.revenue), 0) / COUNT(*), 4) AS arpu, ROUND(SUM(r.revenue) / COUNT(r.user_id), 4) AS arppu
FROM users u JOIN rev r ON r.user_id = u.user_id GROUP BY u.channel ORDER BY arpu DESC"""
assert bool(verify(conn, USERS, EVENTS, sql_dau=bad_dau)['dau']) is False, 'COUNT(*) double-counts users with several sessions a day'
assert bool(verify(conn, USERS, EVENTS, sql_arpu=bad_arpu)['arpu']) is False, 'an inner join drops users who never paid'
no_filter = "SELECT COUNT(*) AS signups, 0 AS activated_7d, 0 AS purchased_30d FROM users"
assert bool(verify(conn, USERS, EVENTS, sql_funnel=no_filter)['funnel']) is False
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Writes down each metric definition (what counts as active, the funnel windows, the cohort rule) before the query.',
    'Reports data quality findings, including duplicates, and leaves the raw table untouched.',
    'Uses COUNT(DISTINCT), LEFT JOINs and maturity filters correctly, and explains what goes wrong without each.',
    'Uses window functions for the rolling average and the retention denominator, and can explain how they differ from GROUP BY.',
    'Verifies every metric with an independent pandas computation and shows that the checks catch known bugs.',
    'Presents the results to a product lead with the caveats that matter (immature cohorts, channel mix, weekly seasonality).',
  ],
  stretch: [
    'Add a calendar table with a recursive CTE (WITH RECURSIVE) and rebuild DAU so days with no activity appear as 0, then compute weekly and monthly active users and the DAU/MAU "stickiness" ratio.',
    'Compute revenue in each user\'s first 30 days by channel (mature cohorts only) and compare the ranking with step 5.',
    'Rewrite SQL_RETENTION for PostgreSQL or BigQuery, replacing julianday with the warehouse\'s date functions (for example DATE_DIFF or date subtraction).',
    'At production scale these queries become dbt models over a warehouse fed by an event pipeline (for example Segment or Snowplow), with dbt tests for uniqueness and not-null keys and a BI tool such as Looker or Metabase on top. Sketch that layout and decide which checks from step 6 become dbt tests.',
  ],
  tools: ['SQLite', 'PostgreSQL', 'BigQuery', 'Snowflake', 'dbt', 'Looker', 'Metabase', 'Snowplow'],
};
