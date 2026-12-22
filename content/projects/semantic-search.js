// Industry project: course 'ai'. Semantic search for a company knowledge base.
export default {
  id: 'proj-semantic-search',
  course: 'ai',
  title: 'Semantic search for a company knowledge base',
  domain: 'technology',
  level: 'Intermediate',
  minutes: 150,
  roles: ['ML engineer', 'Search engineer', 'AI engineer', 'Data scientist'],
  skills: [
    'Sentence-aware chunking with title context',
    'Dense retrieval with embeddings and cosine top-k',
    'BM25 keyword scoring written from the formula',
    'Hybrid score fusion',
    'Offline retrieval evaluation with recall@k and nDCG',
    'Index sizing, int8 quantization and latency budgeting',
  ],
  trend: `Most company AI assistants built today are retrieval systems first: before a language model can answer from internal documents, a search layer has to find the right passages. Teams combine dense embeddings with keyword scoring (hybrid search) because each catches what the other misses, and they judge changes with a labelled query set rather than by trying a few searches by hand.`,
  brief: `**The company.** Halden Systems is a fictional software company with about 800 staff. Its IT and HR knowledge base has 16 short articles, and the service desk still gets the same questions every day because the intranet search only matches exact words. Someone who types "vacation days" never finds the article titled "Annual leave and holidays".

**The stakeholder.** Tomás Reyes runs the service desk. He wants a search box that understands meaning, not only spelling, and he plans to put a chat assistant on top of it next quarter. He has asked you for evidence, not a demo: which approach finds the right article more often, by how much, and what it would cost to run on the full intranet of about a million passages.

**Your deliverable** is a tested retrieval pipeline and a one-page evaluation note:

1. Chunk the articles into passages that keep their title as context.
2. Embed passages and queries and retrieve by cosine similarity.
3. Add BM25 keyword scoring and a hybrid of the two.
4. Measure all three on 20 labelled queries with recall@3 and nDCG@3.
5. Size the index and measure latency at different embedding sizes, with and without int8 quantization.

**An honest stand-in.** A production system would call a neural embedding model. Here everything runs in your browser, so the embeddings come from **latent semantic analysis (LSA)**: TF-IDF followed by a truncated SVD. LSA learns from word co-occurrence in this tiny corpus, so it is far weaker than a modern embedding model, but the pipeline around it (chunking, top-k, fusion, evaluation, sizing) is exactly the one you would ship. Swapping the embedder is a one-class change, and the evaluation in step 4 is how you would prove the swap helped.`,
  data: `The first step's setup defines two objects.

- **KB**: a dict of 16 articles keyed 'KB-01' to 'KB-16'. Each value is a pair (title, body); bodies are 41 to 60 words on the VPN, passwords, laptops, expenses, travel, parental leave, annual leave, multi-factor authentication, printing, new starters, confidential files, phishing, Wi-Fi, software installs, home office equipment and payroll.
- **QUERIES**: 20 pairs (query, grades), where grades maps article ids to a relevance grade: 2 means the article answers the question, 1 means it is partly relevant. Queries are written the way staff type them: some reuse the article's words ("vpn error 809"), others paraphrase ("how many vacation days do I get", "maternity leave entitlement").

All text is written for this project. Nothing is downloaded.`,
  steps: [
    {
      h: 'Step 1: Chunk the articles by sentence',
      md: `Retrieval works on passages: short enough to be specific, and what you will later paste into a model's prompt. Splitting mid-sentence produces fragments that match nothing well, so pack whole sentences.

Write:

- **split_sentences(text)**: split on whitespace that follows ., ! or ? (the regular expression (?<=[.!?])\\s+ does this) and drop empty strings.
- **chunk_sentences(text, max_words=40)**: walk through the sentences and add each to the current chunk; if adding a sentence would take a non-empty chunk past max_words, close the chunk first. A single sentence longer than max_words becomes its own chunk. Return a list of strings.
- **CHUNKS**: a list of dicts, one per chunk, in article order then chunk order, built with **max_words=30**: {'id': 'KB-01#0', 'doc': 'KB-01', 'title': 'Connecting to the VPN', 'text': '...'}.

You should get 39 chunks, two or three per article.

Also write **index_text(chunk)**, which returns the title, a full stop and a space, then the text. Indexing the title with every chunk is a cheap, widely used trick: the second chunk of the VPN article may never say "VPN", but its title does.

**What a reviewer checks.** That no text is lost or duplicated (joining a document's chunks gives back its body), that chunk ids are stable so evaluation labels and logs still point at the same passage after a re-index, and that the size limit is in words or tokens that match the embedding model's limit.`,
      setup: `# Halden Systems internal knowledge base (fictional, written for this project).
KB = {
 'KB-01': ('Connecting to the VPN', 'Install the company VPN client from the self-service portal and sign in with your network account. The VPN is required for finance systems and the internal wiki when you work away from the office. If the client shows error 809, your home router is blocking the tunnel; switch to the backup TCP profile in the client settings and try again.'),
 'KB-02': ('Password reset and account lockout', 'Your network account locks after five failed sign-in attempts and unlocks by itself after thirty minutes. To reset a forgotten password, use the self-service reset page with your registered phone. Passwords expire every 180 days and must be at least fourteen characters long.'),
 'KB-03': ('Laptop replacement', 'Laptops are replaced every four years, or sooner if they fail and repair is uneconomic. Raise a hardware request on the service desk portal; the old device must be returned so the disk can be securely wiped. A broken screen or keyboard is repaired under warranty, and a loan laptop is provided while you wait.'),
 'KB-04': ('Expense claims', 'Submit expense claims within 60 days with an itemised receipt for every item. Hotel stays are reimbursed up to 150 per night in most cities and 220 per night in London, New York and Tokyo. Meals while travelling are covered up to 45 per day. Alcohol is never reimbursed.'),
 'KB-05': ('Business travel booking', 'Book all flights and trains through the travel portal so the company can locate you in an emergency. Economy class is standard; business class is allowed only for flights longer than eight hours with manager approval. Book at least fourteen days ahead where possible, because late bookings cost more.'),
 'KB-06': ('Parental leave', 'Employees with one year of service receive twenty-six weeks of parental leave at full pay, which can be taken in up to three blocks within the first year after birth or adoption. Tell your manager and HR at least eight weeks before the leave starts. Keeping-in-touch days are optional and paid.'),
 'KB-07': ('Annual leave and holidays', 'Full-time staff receive twenty-five days of annual leave plus public holidays. Request holiday in the HR system at least two weeks in advance; your manager approves it there. Up to five unused days can be carried over to the next year, and they must be used by the end of March.'),
 'KB-08': ('Multi-factor authentication', 'All accounts require multi-factor authentication through the authenticator app on your phone. If you get a new phone, re-register the app on the security page before you wipe the old one. If your phone is lost or stolen, call the service desk at once so they can revoke the old device and issue a temporary code.'),
 'KB-09': ('Printing and scanning', 'Printers on every floor use follow-me printing: send the job, then tap your badge at any printer to release it. Jobs that are not released within twenty-four hours are deleted. Scans are emailed to you as PDF files. Colour printing is enabled only for marketing and design teams.'),
 'KB-10': ('New starter accounts', 'Managers request accounts for a new starter through the onboarding form at least five working days before the start date. The new employee receives a laptop, a badge and a temporary password on the first morning, and must enrol in multi-factor authentication before noon.'),
 'KB-11': ('Sharing confidential files', 'Documents labelled confidential must not be sent to personal email addresses or uploaded to public file-sharing sites. To share them with a customer or supplier, use the secure external share link, which expires after fourteen days and records every download. Customer personal data may only be shared under a signed data processing agreement.'),
 'KB-12': ('Reporting phishing', 'If an email asks you to click a link, open an attachment or enter your password and something feels wrong, use the report phishing button in the mail client. Do not forward the message to colleagues. If you already clicked or typed your password, reset it immediately and call the service desk.'),
 'KB-13': ('Office Wi-Fi', 'Staff devices join the corporate wireless network automatically using a certificate. Visitors use the guest network; the reception desk prints a daily guest code. Personal phones should use the guest network too, because the corporate network is for managed devices only.'),
 'KB-14': ('Installing software', 'Staff do not have administrator rights on company laptops. Approved applications can be installed from the software centre without a ticket. For anything else, raise a software request; security reviews new applications within three working days, and open-source tools need a licence check.'),
 'KB-15': ('Home office equipment', 'Staff who work from home at least two days a week can claim a one-off home office allowance of 400 for a monitor, chair or desk. Order through the equipment portal and keep the receipt. Equipment bought with the allowance belongs to you and is not returned when you leave.'),
 'KB-16': ('Payslips and tax', 'Payslips are published in the HR system on the 25th of each month. If your tax code looks wrong, contact the tax authority first and then tell payroll, who will apply the corrected code from the next pay run. Overtime claimed by the 10th is paid in the same month.'),
}

# Labelled queries: (query, {doc_id: grade}) with grade 2 = answers it, 1 = partly relevant.
QUERIES = [
 ('vpn error 809', {'KB-01': 2}),
 ('how do I connect to the wiki from home', {'KB-01': 2}),
 ('locked out after too many wrong passwords', {'KB-02': 2}),
 ('forgot my password', {'KB-02': 2, 'KB-12': 1}),
 ('my laptop screen is cracked', {'KB-03': 2}),
 ('how much can I spend on a hotel in London', {'KB-04': 2, 'KB-05': 1}),
 ('can I fly business class to Singapore', {'KB-05': 2}),
 ('maternity leave entitlement', {'KB-06': 2}),
 ('how many vacation days do I get', {'KB-07': 2}),
 ('carry over unused holiday', {'KB-07': 2}),
 ('I lost my phone with the authenticator app', {'KB-08': 2, 'KB-02': 1}),
 ('where is my print job', {'KB-09': 2}),
 ('set up accounts for someone joining next week', {'KB-10': 2, 'KB-08': 1}),
 ('send a confidential contract to a supplier', {'KB-11': 2}),
 ('suspicious email asking for my password', {'KB-12': 2, 'KB-02': 1}),
 ('guest wifi code for a visitor', {'KB-13': 2}),
 ('install python on my laptop', {'KB-14': 2}),
 ('buy a monitor for working from home', {'KB-15': 2}),
 ('when do I get paid', {'KB-16': 2}),
 ('wrong tax code on payslip', {'KB-16': 2}),
]
`,
      starter: `import re

def split_sentences(text):
    pass

def chunk_sentences(text, max_words=40):
    pass

def index_text(chunk):
    pass

CHUNKS = []
`,
      tests: `s = split_sentences('One two. Three four! Five six? Seven')
assert s == ['One two.', 'Three four!', 'Five six?', 'Seven'], s
assert chunk_sentences('a b c. d e f. g h.', max_words=6) == ['a b c. d e f.', 'g h.']
assert chunk_sentences('a b c d e f g h.', max_words=3) == ['a b c d e f g h.']
assert len(CHUNKS) == 39, len(CHUNKS)
assert CHUNKS[0]['id'] == 'KB-01#0' and CHUNKS[0]['doc'] == 'KB-01' and CHUNKS[0]['title'] == 'Connecting to the VPN'
for d, (title, body) in KB.items():
    parts = [c['text'] for c in CHUNKS if c['doc'] == d]
    assert ' '.join(parts) == body, d
    assert all(len(p.split()) <= 30 or len(split_sentences(p)) == 1 for p in parts)
assert len({c['id'] for c in CHUNKS}) == 39
assert index_text(CHUNKS[1]).startswith('Connecting to the VPN. ')
print('All tests passed!')
`,
    },
    {
      h: 'Step 2: Embed and retrieve by cosine similarity',
      md: `An embedding maps text to a vector so that texts with similar meaning land close together. Closeness is measured with **cosine similarity**, cos(a, b) = a · b / (‖a‖ ‖b‖). If every vector is scaled to length 1 first, cosine is just the dot product, so scoring a query against every passage is one matrix-vector product.

Write the stand-in embedder and the search primitives (you rely on CHUNKS and index_text from step 1):

- **class LSAEmbedder(dim=16, seed=0)** holding a TfidfVectorizer(stop_words='english', sublinear_tf=True) and a TruncatedSVD(n_components=dim, algorithm='arpack', random_state=seed). **fit(texts)** fits both on the passage texts and returns self. **encode(texts)** returns the SVD projection of the TF-IDF vectors, L2-normalised row by row, as float32.
- **top_k(E, q, k)**: scores s = E @ q and returns (indices, scores) of the k highest, best first. Use np.argpartition to find the k largest without sorting everything, then sort only those k. This is what a brute-force vector search does.
- **rank_docs(chunk_scores, k=5)**: a document's score is the maximum of its chunks' scores; return the k best document ids, best first, breaking ties by id.
- Module-level **EMB** (fitted on index_text of every chunk), **E** (the encoded chunks) and **dense_scores(query)**, which returns E @ (the encoded query).

The SVD squeezes the vocabulary into 16 directions; words used in similar contexts get similar directions.

**What a reviewer checks.** That the embedder is fitted on the corpus only, never on queries; that vectors are normalised once at index time; that query and passage go through the same encoder; and that top-k handles k larger than the corpus.`,
      starter: `import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

class LSAEmbedder:
    def __init__(self, dim=16, seed=0):
        pass
    def fit(self, texts):
        pass
    def encode(self, texts):
        pass

def top_k(E, q, k):
    pass

def rank_docs(chunk_scores, k=5):
    pass

def dense_scores(query):
    pass
`,
      tests: `import numpy as np
assert E.shape == (39, 16) and E.dtype == np.float32
assert np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-5)
rng = np.random.default_rng(1)
M = rng.normal(size=(50, 4)); q = rng.normal(size=4)
idx, sc = top_k(M, q, 5)
assert list(idx) == list(np.argsort(-(M @ q))[:5]) and np.allclose(sc, np.sort(M @ q)[::-1][:5])
assert len(top_k(M, q, 80)[0]) == 50
s = dense_scores('vpn error 809')
assert s.shape == (39,) and rank_docs(s, 1) == ['KB-01']
assert rank_docs(np.array([0.1] * 39), 2) == ['KB-01', 'KB-02']
assert 'KB-07' in rank_docs(dense_scores('how many vacation days do I get'), 3)
assert 'KB-06' in rank_docs(dense_scores('maternity leave entitlement'), 2)
print('All tests passed!')
`,
    },
    {
      h: 'Step 3: BM25 and hybrid scoring',
      md: `Dense retrieval is good at meaning and bad at exact tokens such as error codes, product names and ticket numbers, because rare words carry little weight in the compressed space. Keyword search has the opposite profile. **BM25** is the standard keyword scorer behind Lucene-based engines. For a query with terms t and a passage d:

score(q, d) = Σₜ IDF(t) · f(t, d) · (k₁ + 1) / (f(t, d) + k₁ · (1 − b + b · |d| / avgdl))

- f(t, d) is how often t occurs in d; the fraction saturates, so the tenth repetition adds little.
- |d| is the passage length in tokens and avgdl the average length; b = 0.75 controls how much long passages are penalised.
- k₁ = 1.5 controls saturation.
- IDF(t) = ln((N − n(t) + 0.5) / (n(t) + 0.5) + 1), where N is the number of passages and n(t) the number containing t. Rare terms count more; the + 1 keeps it positive.

Write:

- **tokenize(text)**: lowercase, take runs of [a-z0-9], drop words in a module-level STOP set. Use STOP = {'a','an','the','and','or','of','to','in','on','for','is','are','i','my','me','do','how','can','with','at','be','it','by','from','your','you','what','when','where','after','too','many','much','get','someone'}.
- **class BM25(texts, k1=1.5, b=0.75)** with **scores(query)** returning a numpy array with one score per text. Count each distinct query term once.
- **BM**, built on index_text of every chunk.
- **minmax(x)**: rescale to [0, 1]; return zeros if all values are equal.
- **hybrid_scores(query, alpha=0.5)**: alpha · minmax(dense) + (1 − alpha) · minmax(BM25).

BM25 scores are unbounded and cosines lie in [−1, 1], so you cannot add them raw; min-max scaling per query puts them on one scale. Reciprocal rank fusion, which combines ranks instead of scores, is a common alternative (see the stretch goals).

Compare on "how many vacation days do I get": BM25 alone misses the annual leave article because no word matches, while the hybrid keeps it at the top.

**What a reviewer checks.** The tokenizer is identical at index and query time; IDF is computed once, not per query; and alpha is chosen on labelled queries, not by eye.`,
      starter: `import math
from collections import Counter

STOP = set()

def tokenize(text):
    pass

class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        pass
    def scores(self, query):
        pass

def minmax(x):
    pass

def hybrid_scores(query, alpha=0.5):
    pass
`,
      tests: `import numpy as np
assert tokenize('How do I reset MY password, error 809?') == ['reset', 'password', 'error', '809']
b = BM25(['red apple red', 'green apple', 'blue sky'])
assert np.allclose(b.scores('red apple'), [1.69978691, 0.50229395, 0.0], atol=1e-6), b.scores('red apple')
assert np.allclose(b.scores('apple apple red'), b.scores('red apple'))
assert np.allclose(b.scores('purple'), 0)
assert BM.scores('vpn').shape == (39,)
assert rank_docs(BM.scores('vpn error 809'), 1) == ['KB-01']
assert 'KB-07' not in rank_docs(BM.scores('how many vacation days do I get'), 3)
assert rank_docs(hybrid_scores('how many vacation days do I get'), 1) == ['KB-07']
assert np.allclose(minmax([2, 4, 6]), [0, 0.5, 1]) and np.allclose(minmax([3, 3]), [0, 0])
q = 'lost phone'
assert np.allclose(hybrid_scores(q, 1.0), minmax(dense_scores(q)))
assert np.allclose(hybrid_scores(q, 0.0), minmax(BM.scores(q)))
print('All tests passed!')
`,
    },
    {
      h: 'Step 4: Evaluate with recall@k and nDCG',
      md: `Trying five searches by hand tells you nothing reliable. Teams keep a labelled query set and re-run it after every change to chunking, embedder or fusion. Two metrics cover most needs:

- **recall@k**: the share of relevant articles (grade above 0) that appear in the top k. It answers: did the passage the model needs make it into the prompt?
- **nDCG@k**: rewards putting the most relevant results first. With grades g at ranks i = 1, 2, ..., the discounted cumulative gain is DCG = Σ (2^g − 1) / log₂(i + 1). Divide by the DCG of the ideal order (all grades sorted, best first, cut at k) to get a number between 0 and 1.

Worked example: grades {A: 2, B: 1}, ranking [B, C, A]. DCG = 1/log₂2 + 0 + 3/log₂4 = 1 + 1.5 = 2.5. The ideal order [A, B] gives 3/1 + 1/log₂3 = 3.631. nDCG = 2.5 / 3.631 = 0.689.

Write **recall_at_k(ranked, grades, k)**, **ndcg_at_k(ranked, grades, k)** (0.0 if there is nothing relevant) and **evaluate(score_fn, k=3, queries=None)**, which ranks documents with rank_docs(score_fn(query), k) for every query (QUERIES by default) and returns {'recall': mean recall@k, 'ndcg': mean nDCG@k} as floats.

You should find nDCG@3 of about 0.87 for BM25, 0.89 for dense and 0.91 for the hybrid. Recall@3 is 0.85, 0.925 and 0.90. Report both: the hybrid orders results better but drops one relevant article that dense alone found. No method finds the software article for "install python on my laptop"; look at why.

**What a reviewer checks.** With 20 queries, one query moves recall by 0.05, so these gaps are suggestive, not proof. A senior engineer would ask for more labelled queries (a few hundred, sampled from real search logs), per-query diffs to see which queries changed, and a fixed query set that is never used to tune alpha or the dimension.`,
      starter: `def recall_at_k(ranked, grades, k):
    pass

def ndcg_at_k(ranked, grades, k):
    pass

def evaluate(score_fn, k=3, queries=None):
    pass
`,
      tests: `import math
g = {'A': 2, 'B': 1}
assert recall_at_k(['B', 'C', 'A'], g, 3) == 1.0 and recall_at_k(['B', 'C', 'A'], g, 2) == 0.5
assert abs(ndcg_at_k(['B', 'C', 'A'], g, 3) - 2.5 / (3 + 1 / math.log2(3))) < 1e-9
assert ndcg_at_k(['A', 'B'], g, 2) == 1.0 and ndcg_at_k(['X'], {}, 1) == 0.0
bm, de, hy = evaluate(BM.scores), evaluate(dense_scores), evaluate(hybrid_scores)
assert abs(bm['ndcg'] - 0.8656) < 0.02 and abs(bm['recall'] - 0.85) < 1e-9, bm
assert de['ndcg'] > bm['ndcg'] and de['recall'] > bm['recall'], (de, bm)
assert hy['ndcg'] > de['ndcg'] > 0.85, (hy, de)
assert evaluate(BM.scores, k=5)['recall'] >= bm['recall']
one = evaluate(dense_scores, queries=[QUERIES[0]])
assert one == {'recall': 1.0, 'ndcg': 1.0}
print('All tests passed!')
`,
    },
    {
      h: 'Step 5: Size, quantize and time the index',
      md: `Tomás's real question is cost. A brute-force vector index holds N × d numbers. At float32 that is 4 bytes each, so one million passages at d = 768 (a common size for neural embedding models) needs 768 × 4 = 3,072 MB before any overhead. Two levers reduce it: a smaller dimension, and **int8 scalar quantization**, which stores each number in one byte.

Quantization per dimension j: scale_j = max |E[:, j]| / 127, code = round(E / scale) as int8, and the approximate vector is code × scale. The error per number is at most scale_j / 2.

Write (you rely on LSAEmbedder, index_text, top_k and evaluate):

- **index_bytes(n_vectors, dim, dtype=np.float32)**: n × dim × itemsize, as an int.
- **quantize_int8(E)** returning (codes, scale), with a scale of 1.0 for any all-zero column, and **dequantize(codes, scale)**.
- **ms_per_query(dim, n=20000, n_queries=20, seed=0)**: build a random normalised float32 matrix of n × dim and n_queries random unit queries with np.random.default_rng(seed), time top_k(M, q, 10) for each with time.perf_counter, and return the mean milliseconds per query.
- **tradeoff(dims=(8, 16, 32))**: for each dim fit a fresh LSAEmbedder on the chunk texts and return a DataFrame with columns dim, ndcg, ndcg_int8 (the same evaluation using dequantized vectors), recall, mb_per_million_f32, mb_per_million_int8 and ms_per_query_20k.

You should see nDCG rise from 8 to 16 dimensions and barely move at 32, and int8 change nothing here. Then call ms_per_query(384): brute force over 20,000 vectors is still a few milliseconds, but it grows linearly with N, which is why million-scale systems use approximate indexes.

**What a reviewer checks.** Timing on a laptop is a rough guide, so report the hardware and repeat runs. Memory, latency and quality are judged together on the labelled set: a reviewer would reject "int8 is free" unless nDCG on held-out queries confirms it for the real embedder.`,
      starter: `import time
import pandas as pd

def index_bytes(n_vectors, dim, dtype=np.float32):
    pass

def quantize_int8(E):
    pass

def dequantize(codes, scale):
    pass

def ms_per_query(dim, n=20000, n_queries=20, seed=0):
    pass

def tradeoff(dims=(8, 16, 32)):
    pass
`,
      tests: `import numpy as np
assert index_bytes(1_000_000, 768) == 3_072_000_000
assert index_bytes(10, 4, np.int8) == 40
codes, scale = quantize_int8(E)
assert codes.dtype == np.int8 and codes.shape == E.shape and np.abs(codes).max() == 127
assert np.all(np.abs(dequantize(codes, scale) - E) <= scale / 2 + 1e-6)
z = np.zeros((3, 2), dtype=np.float32); z[:, 0] = [1, -2, 0.5]
c2, s2 = quantize_int8(z)
assert s2[1] == 1.0 and np.all(c2[:, 1] == 0)
df = tradeoff()
assert list(df['dim']) == [8, 16, 32]
assert set(df.columns) >= {'dim', 'ndcg', 'ndcg_int8', 'recall', 'mb_per_million_f32', 'mb_per_million_int8', 'ms_per_query_20k'}
assert np.allclose(df['mb_per_million_f32'], [32, 64, 128]) and np.allclose(df['mb_per_million_int8'], [8, 16, 32])
assert df.loc[1, 'ndcg'] > df.loc[0, 'ndcg']
assert np.all(np.abs(df['ndcg'] - df['ndcg_int8']) < 0.03)
assert (df['ms_per_query_20k'] > 0).all() and ms_per_query(384, n=2000) > 0
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'States the retrieval question, the labelled query set and the metrics before showing any results.',
    'Explains the LSA stand-in honestly: what it captures (co-occurrence), what it misses, and how a neural embedder would be swapped in behind the same encode() interface.',
    'Compares BM25, dense and hybrid on recall@3 and nDCG@3, shows per-query wins and losses, and says plainly that 20 queries cannot separate small differences.',
    'Gives a sizing estimate for a million passages in MB for float32 and int8, with a latency measurement and its hardware caveat.',
    'Recommends a next step with a reason: for example, hybrid retrieval with a neural embedder, re-evaluated on a few hundred logged queries.',
  ],
  stretch: [
    'Replace min-max fusion with reciprocal rank fusion, score = Σ 1 / (60 + rank), and compare nDCG@3. Explain why rank fusion needs no score scaling.',
    'Hold out half the queries, tune alpha and the SVD dimension on the other half only, and report the held-out numbers.',
    'Production version: embed passages with a sentence-embedding model, store them in pgvector or FAISS with an approximate index (HNSW or IVF), run BM25 in Elasticsearch or OpenSearch, and re-run this exact evaluation in CI whenever the index is rebuilt.',
    'Add a cross-encoder re-ranker on the top 20 hybrid results and measure whether nDCG@3 justifies the extra latency.',
  ],
  tools: ['FAISS', 'pgvector', 'Elasticsearch', 'OpenSearch', 'scikit-learn', 'sentence-transformers'],
};
