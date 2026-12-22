import { send } from './_lib.js';

// Public RSS/Atom sources. Add a line to add a source; dead feeds are skipped.
const FEEDS = [
  ['MIT News · AI', 'article', 'https://news.mit.edu/rss/topic/artificial-intelligence2'],
  ['Berkeley AI Research (BAIR)', 'article', 'https://bair.berkeley.edu/blog/feed.xml'],
  ['Stanford AI Lab', 'article', 'https://ai.stanford.edu/blog/feed.xml'],
  ['Harvard Data Science Review', 'article', 'https://hdsr.mitpress.mit.edu/rss.xml'],
  ['Databricks · Spark', 'article', 'https://www.databricks.com/feed'],
  ['Towards Data Science', 'article', 'https://towardsdatascience.com/feed'],
  ['Medium · Data Science', 'article', 'https://medium.com/feed/tag/data-science'],
  ['Medium · Machine Learning', 'article', 'https://medium.com/feed/tag/machine-learning'],
  ['Medium · Deep Learning', 'article', 'https://medium.com/feed/tag/deep-learning'],
  ['Medium · MLOps', 'article', 'https://medium.com/feed/tag/mlops'],
  ['Medium · Apache Spark', 'article', 'https://medium.com/feed/tag/apache-spark'],
  ['Medium · Healthcare AI', 'article', 'https://medium.com/feed/tag/healthcare-ai'],
  ['Medium · Data Analysis', 'article', 'https://medium.com/feed/tag/data-analysis'],
  ['arXiv · cs.LG (new papers)', 'paper', 'https://rss.arxiv.org/rss/cs.LG'],
  ['YouTube · Stanford Online', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UCBa5G_ESCn8Yd4vw5U-gIcg'],
  ['YouTube · MIT OpenCourseWare', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UCEBb1b_L6zDS3xTUrIALZOw'],
  ['YouTube · 3Blue1Brown', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UCYO_jab_esuFRV4b17AJtAw'],
  ['YouTube · StatQuest', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UCtYLUTtgS3k1Fg4y5tAhLbw'],
  ['YouTube · Andrej Karpathy', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UCXUPKJO5MZQN11PqgIvyuvQ'],
  // Channels that build real projects end to end. The 4th field keeps only data/ML/AI videos from general channels.
  ['YouTube · freeCodeCamp', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UC8butISFwT-Wl7EV0hUK0BQ', true],
  ['YouTube · DeepLearning.AI', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UCcIXc5mJsHVYTZR1maL5l9w'],
  ['YouTube · Krish Naik', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UCNU_lfiiWBdtULKOw6X0Dig'],
  ['YouTube · codebasics', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UCh9nVJoWXmFb7sLApWGcLPQ'],
  ['YouTube · Alex The Analyst', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UC7cs8q-gJRlGwj4A8OmCmXg'],
  ['YouTube · sentdex', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UCfzlCWGWYyIQ0aLC5w48gBQ', true],
  ['YouTube · Tech With Tim', 'video', 'https://www.youtube.com/feeds/videos.xml?channel_id=UC4JX40jDee_tINbkjycV4Sg', true],
];
// "Build" videos: project walk-throughs, end-to-end builds and deployments, the work employers ask for.
const BUILD = /\b(project|build|building|end[- ]to[- ]end|from scratch|deploy|portfolio|hands[- ]on|crash course|full course|bootcamp|app\b|pipeline|agent)/i;

// Keyword → domain tags, used to match each student's interests.
const DOMAINS = {
  'data-analysis': /\b(analy[sz]|dashboard|sql|pandas|visuali[sz]|eda|bi\b|excel)/i,
  'data-science': /\b(data scien|statistic|regression|feature|dataset|predict)/i,
  'ml-engineering': /\b(mlops|deploy|production|pipeline|serving|monitor|feature store|kubernetes|inference)/i,
  'machine-learning': /\b(machine learning|random forest|xgboost|decision tree|classif|cluster|scikit)/i,
  'deep-learning': /\b(deep learning|neural|transformer|cnn|llm|diffusion|attention|gpt|pytorch)/i,
  'spark': /\b(spark|databricks|delta lake|big data|distributed|lakehouse)/i,
  'medical': /\b(medic|health|clinic|patient|hospital|radiolog|drug|disease|biolog|genom)/i,
  'business': /\b(business|marketing|finance|retail|customer|churn|sales|supply chain|econom)/i,
  'ai': /\b(ai\b|artificial intelligence|agent|rag\b|retrieval|reasoning|composite ai)/i,
};

const pick = (s, tag) => (s.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)</${tag}>`, 'i')) || [])[1] || '';
const NAMED = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', rsquo: '\u2019', lsquo: '\u2018', rdquo: '\u201d', ldquo: '\u201c', mdash: '\u2014', ndash: '\u2013', hellip: '\u2026' };
// Feeds often escape twice (&amp;#x2019;), so decode until nothing changes.
export function decode(t) {
  for (let i = 0; i < 3; i++) {
    const n = t.replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCodePoint(parseInt(h, 16))).replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(+d)).replace(/&([a-z]+);/gi, (m, k) => NAMED[k.toLowerCase()] ?? m);
    if (n === t) break; t = n;
  }
  return t;
}
const clean = (s) => decode(s.replace(/<!\[CDATA\[|\]\]>/g, '').replace(/<(style|script)[\s\S]*?<\/\1>/gi, ' ').replace(/<[^>]+>/g, ' ')).replace(/<(style|script)[\s\S]*?<\/\1>/gi, ' ').replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();

function parse(xml, source, kind, topical) {
  const blocks = xml.match(/<(item|entry)[\s>][\s\S]*?<\/\1>/g) || [];
  return blocks.slice(0, 12).map((b) => {
    const title = clean(pick(b, 'title'));
    const link = clean(pick(b, 'link')) || (b.match(/<link[^>]*href="([^"]+)"/) || [])[1] || '';
    const summary = clean(pick(b, 'description') || pick(b, 'media:description') || pick(b, 'summary') || pick(b, 'content')).slice(0, 400);
    const date = clean(pick(b, 'pubDate') || pick(b, 'published') || pick(b, 'updated') || pick(b, 'dc:date'));
    const vid = (b.match(/<yt:videoId>([^<]+)</) || [])[1];
    const text = `${title} ${summary}`; // not the source name: "Towards Data Science" alone is not a topic
    const tags = Object.keys(DOMAINS).filter((k) => DOMAINS[k].test(text));
    return { title, link, summary, date: Date.parse(date) || 0, source, kind, tags, videoId: vid, build: kind === 'video' && BUILD.test(title) };
  }).filter((x) => x.title && /^https?:/.test(x.link) && (!topical || x.tags.length));
}

const PER_SOURCE = 6, MEDIUM_TOTAL = 12, TTL = 30 * 60000;
let cache = null; // per warm function instance; the CDN caches too (see Cache-Control below)
export default async function handler(req, res) {
  if (cache && Date.now() - cache.at < TTL) { res.setHeader('Cache-Control', 's-maxage=3600, stale-while-revalidate=86400'); return send(res, 200, cache.body); }
  const results = await Promise.allSettled(FEEDS.map(async ([name, kind, url, topical]) => {
    const r = await fetch(url, { headers: { 'User-Agent': 'AlanAcademy/1.0 (RSS reader)' }, signal: AbortSignal.timeout(8000) });
    if (!r.ok) throw new Error(r.status);
    return parse(await r.text(), name, kind, topical);
  }));
  // Newest first, but no single source (or Medium as a whole) may crowd out the universities and channels.
  const seen = new Set(), per = new Map(); let medium = 0;
  const items = results.flatMap((r) => (r.status === 'fulfilled' ? r.value : [])).sort((a, b) => b.date - a.date).filter((x) => {
    const key = x.title.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
    if (seen.has(key) || seen.has(x.link)) return false;
    const n = per.get(x.source) || 0, isMed = /medium|towards data science/i.test(x.source);
    if (n >= PER_SOURCE || (isMed && medium >= MEDIUM_TOTAL)) return false;
    seen.add(key); seen.add(x.link); per.set(x.source, n + 1); if (isMed) medium++;
    return true;
  });
  const sources = FEEDS.map(([name], i) => ({ name, ok: results[i].status === 'fulfilled', count: results[i].value?.length || 0 }));
  cache = { at: Date.now(), body: { items, sources } };
  res.setHeader('Cache-Control', 's-maxage=3600, stale-while-revalidate=86400');
  send(res, 200, { items, sources });
}
