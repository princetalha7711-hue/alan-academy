// Paper map + "think like a researcher" data + official university courses.
// Every link here is a real paper or an official course page. Keep it that way: when adding an
// entry, check the arXiv ID and the follow-up relationship before committing.
import { LIBRARY } from './library.js';

// Three reading tiers, from the 5 library levels. Gentle papers are always Beginner.
export const TIERS = [
  { id: 'beginner', title: 'Beginner', blurb: 'Short, friendly papers and introductions. No prior research reading needed.' },
  { id: 'intermediate', title: 'Intermediate', blurb: 'The landmark papers every practitioner should know. Read a beginner paper on the topic first.' },
  { id: 'advanced', title: 'Advanced', blurb: 'Frontier and theory-heavy papers. Best after the intermediate papers they build on.' },
];
export const tierOf = (b) => (b.gentle || b.level <= 1 ? 'beginner' : b.level <= 3 ? 'intermediate' : 'advanced');

// FIRST[x] = papers to read before x (the ideas x builds on, or a gentle introduction to them).
const FIRST = {
  '1706.03762': ['1409.0473', '1512.03385', '1607.06450', '1301.3781'],
  '1810.04805': ['1706.03762'], '1907.11692': ['1810.04805'],
  '2001.08361': ['1706.03762'], '2005.14165': ['1706.03762', '2001.08361'], '2203.15556': ['2001.08361'],
  '2106.09685': ['2005.14165'], '2305.14314': ['2106.09685'],
  '2203.02155': ['2005.14165'], '2305.18290': ['2203.02155'],
  '2201.11903': ['2005.14165'], '2203.11171': ['2201.11903'], '2205.11916': ['2201.11903'],
  '2210.03629': ['2201.11903'], '2302.04761': ['2005.14165'], '2303.11366': ['2210.03629'],
  '2005.11401': ['1810.04805'], '2312.10997': ['2005.11401'], '2307.03172': ['2005.11401'],
  '1508.04025': ['1409.0473'], '1310.4546': ['1301.3781'], '1607.06520': ['1301.3781'],
  '1512.03385': ['1511.08458', '1603.07285', '1502.03167'], '1603.05027': ['1512.03385'],
  '1805.11604': ['1502.03167'], '1607.06450': ['1502.03167'],
  '1412.6980': ['1609.04747'], '1904.09237': ['1412.6980'], '1711.05101': ['1412.6980'],
  '1207.0580': ['1801.05894'], '1506.02142': ['1207.0580'], '1803.08375': ['1801.05894'],
  '1406.2661': ['1801.05894'], '1511.06434': ['1406.2661'], '1701.07875': ['1406.2661'],
  '1312.6114': ['1801.05894'], '1711.00937': ['1312.6114'],
  '1603.02754': ['1206.4656'], '1706.09516': ['1603.02754'],
  '1602.04938': ['1606.03490'], '1705.07874': ['1602.04938'], '1911.02508': ['1602.04938', '1705.07874'],
  '1702.08608': ['1606.03490'],
  '1711.05225': ['1810.05401', '1511.08458'], '1901.07031': ['1711.05225'],
  '1802.03426': ['1404.1100'], '1312.5602': ['1811.12560'],
  '2205.02302': ['2011.09926'], '1810.03993': ['1803.09010'],
};
const SIMILAR = [
  ['1810.03993', '1803.09010'], ['2011.09926', '2205.02302'], ['1602.04938', '1705.07874'], ['1606.03490', '1702.08608'],
  ['1511.08458', '1603.07285'], ['1801.05894', '2106.11342'], ['1406.2661', '1312.6114'], ['1502.03167', '1607.06450'],
  ['1412.6980', '1609.04747'], ['1603.02754', '1706.09516'], ['2201.11903', '2210.03629'], ['2005.11401', '2312.10997'],
  ['1810.04805', '2005.14165'], ['2203.02155', '2305.18290'], ['1711.05225', '1810.05401'], ['1404.1100', '1802.03426'],
  ['2007.03606', '1206.4656'], ['2001.08361', '2203.15556'], ['1301.3781', '1310.4546'], ['1207.0580', '1506.02142'],
  ['2203.11171', '2205.11916'], ['1904.09237', '1711.05101'], ['1511.06434', '1701.07875'],
];

// Questions real researchers asked after reading a paper, and the paper where they answered it.
// page = after which page the reader is asked "what question could you ask here?"
export const RESEARCH_Q = {
  '1412.6980': [
    { page: 4, q: "Adam's convergence argument assumes things go well. Is there a simple problem where Adam actually fails to converge?", paper: '1904.09237', how: 'They noticed that the moving average quickly forgets rare but large gradients, and built a tiny convex problem where that makes Adam go the wrong way.' },
    { page: 6, q: 'With Adam, is adding an L2 penalty to the loss really the same thing as weight decay?', paper: '1711.05101', how: 'They wrote out the update rules side by side and saw that Adam rescales the L2 gradient, so the two are only equal for plain SGD.' },
  ],
  '1502.03167': [
    { page: 4, q: 'Is reducing "internal covariate shift" really the reason BatchNorm works?', paper: '1805.11604', how: 'They added noise after BatchNorm on purpose to bring the shift back. Training still improved, so the stated reason could not be the whole story.' },
    { page: 6, q: 'BatchNorm depends on the batch. What if we normalise over the features of each single example instead?', paper: '1607.06450', how: 'BatchNorm is awkward for recurrent networks and small batches, so they moved the statistics from the batch to the layer.' },
  ],
  '1512.03385': [{ page: 4, q: 'Does it matter what sits on the shortcut path and what happens after the addition?', paper: '1603.05027', how: 'The same authors tried many shortcut variants and found a pure identity path, with activations moved before the weights, trains even deeper networks.' }],
  '1406.2661': [
    { page: 3, q: 'GAN training is unstable. Can a convolutional design make it reliable, and do the learned features mean anything?', paper: '1511.06434', how: 'They searched for architecture rules that stopped training from collapsing, then looked at what the discriminator had learned.' },
    { page: 5, q: 'The original loss can give vanishing gradients. Is there a better way to measure how far apart two distributions are?', paper: '1701.07875', how: 'They compared distance measures and showed the Wasserstein distance still gives a useful signal when the two distributions do not overlap.' },
  ],
  '1207.0580': [{ page: 3, q: 'If dropout is like averaging many networks, can it also tell us how uncertain the model is?', paper: '1506.02142', how: 'They showed dropout training approximates a Bayesian model, so running dropout at test time gives an uncertainty estimate.' }],
  '1301.3781': [
    { page: 4, q: 'Can the skip-gram model train faster and handle phrases like "New York" that mean more than their words?', paper: '1310.4546', how: 'The same team replaced the expensive softmax with negative sampling and added a simple phrase detector.' },
    { page: 6, q: 'If vectors learn "king − man + woman = queen", do they also learn human stereotypes from the text?', paper: '1607.06520', how: 'They ran the same analogy trick on jobs and found biased answers, then measured the bias direction and tried to remove it.' },
  ],
  '1409.0473': [
    { page: 4, q: 'Are there simpler ways to compute attention, for example only over a window of the input?', paper: '1508.04025', how: 'They compared global attention over every word with local attention over a window, and several scoring functions.' },
    { page: 6, q: 'If attention is doing the important work, do we need the recurrent network at all?', paper: '1706.03762', how: 'The Transformer authors removed recurrence entirely and built the whole model from attention and feed-forward layers.' },
  ],
  '1706.03762': [
    { page: 4, q: 'What if we pre-train only the encoder on huge unlabeled text, then fine-tune it for each task?', paper: '1810.04805', how: 'BERT used a masked-word objective so the encoder could look both left and right, then fine-tuned on each benchmark.' },
    { page: 8, q: 'How does quality change as we scale model size, data and compute?', paper: '2001.08361', how: 'They trained many Transformer sizes and found the loss follows simple power laws.' },
  ],
  '1810.04805': [{ page: 5, q: 'Was BERT undertrained? What if we train longer, on more data, without the next-sentence task?', paper: '1907.11692', how: 'They re-ran BERT pre-training carefully, changing one choice at a time, and beat it with the same architecture.' }],
  '2001.08361': [{ page: 5, q: 'With a fixed compute budget, should we make the model bigger or give it more data?', paper: '2203.15556', how: 'They trained over 400 models and found size and data should grow together, so many big models had too little data.' }],
  '2005.14165': [
    { page: 6, q: 'The model continues text well. Can we make it follow the instructions people actually give it?', paper: '2203.02155', how: 'They collected human demonstrations and rankings, then fine-tuned with reinforcement learning from human feedback.' },
    { page: 10, q: 'Can examples that show the working steps make the model reason better?', paper: '2201.11903', how: 'They put worked, step-by-step answers in the prompt and saw large gains on maths and logic tasks.' },
  ],
  '2106.09685': [{ page: 4, q: 'Can we fine-tune even bigger models on one GPU by compressing the frozen weights?', paper: '2305.14314', how: 'They kept the base model in 4-bit precision and trained LoRA adapters on top, with a few tricks to keep quality.' }],
  '2203.02155': [{ page: 6, q: 'Do we really need a separate reward model and an RL loop to learn from preferences?', paper: '2305.18290', how: 'They derived a loss that trains directly on preferred vs rejected answers, with no reward model.' }],
  '2201.11903': [
    { page: 4, q: 'Instead of one reasoning chain, what if we sample many and take the most common answer?', paper: '2203.11171', how: 'They noticed different chains often reach the same right answer by different routes, so they voted.' },
    { page: 6, q: 'Do we even need worked examples? Would "Let\'s think step by step" alone work?', paper: '2205.11916', how: 'They tried a single trigger phrase with no examples and still saw large gains.' },
  ],
  '2210.03629': [
    { page: 4, q: 'Can a model learn by itself when calling a tool would help?', paper: '2302.04761', how: 'They let the model insert API calls into text and kept only the calls that made its next words easier to predict.' },
    { page: 6, q: 'When an agent fails a task, can it learn from writing down what went wrong?', paper: '2303.11366', how: 'They had the agent write a short reflection after each failure and read it on the next attempt.' },
  ],
  '2005.11401': [{ page: 5, q: 'Does it matter where in a long prompt the retrieved passage is placed?', paper: '2307.03172', how: 'They moved the passage with the answer from the start to the middle to the end and measured accuracy at each position.' }],
  '1312.6114': [{ page: 4, q: 'VAE samples are often blurry. Would a discrete latent code work better?', paper: '1711.00937', how: 'They replaced the continuous latent with the nearest entry in a learned codebook.' }],
  '1603.02754': [{ page: 3, q: 'How should boosting use categorical features without leaking the target into the training data?', paper: '1706.09516', how: 'They showed common target-encoding tricks leak information and used an ordering scheme so each row only sees earlier rows.' }],
  '1602.04938': [{ page: 4, q: 'Different explanation methods give different answers. Can they be unified with guarantees?', paper: '1705.07874', how: 'They showed LIME and several others are special cases of Shapley values from game theory.' }],
  '1705.07874': [{ page: 4, q: 'Could someone build a biased model whose LIME and SHAP explanations look innocent?', paper: '1911.02508', how: 'They noticed both methods test the model on made-up inputs that look unlike real data, so a model can behave differently on them.' }],
  '1606.03490': [{ page: 4, q: 'If "interpretable" means many things, how should we test whether an explanation is actually good?', paper: '1702.08608', how: 'They proposed three levels of evaluation, from real users on real tasks down to proxy tasks.' }],
  '1711.05225': [{ page: 3, q: 'Labels mined from radiology reports are uncertain. How should a model be trained and tested with that uncertainty?', paper: '1901.07031', how: 'The same group built a larger dataset that marks uncertain labels and compared ways of handling them.' }],
  '1404.1100': [{ page: 4, q: 'PCA only finds straight-line structure. How can we see curved structure in high-dimensional data?', paper: '1802.03426', how: 'They built a graph of each point\'s nearest neighbours and laid it out in 2D so the neighbourhoods are kept.' }],
  '1803.09010': [{ page: 3, q: 'Datasets now get a datasheet. What about the trained models built on them?', paper: '1810.03993', how: 'They proposed a short "model card" reporting where a model works, where it fails and for whom.' }],
};

const byId = Object.fromEntries(LIBRARY.map((b) => [b.arxiv, b]));
export const paperById = (id) => byId[id];

// Recommendation graph for one paper: read first, read next (built on it), similar ideas.
export function paperMap(id) {
  const has = (x) => byId[x] && x !== id;
  const first = (FIRST[id] || []).filter(has);
  const next = Object.keys(FIRST).filter((x) => FIRST[x].includes(id) && has(x) && byId[x].year >= (byId[id]?.year || 0));
  (RESEARCH_Q[id] || []).forEach((r) => { if (has(r.paper) && !next.includes(r.paper)) next.push(r.paper); });
  const similar = SIMILAR.filter((p) => p.includes(id)).map((p) => p[0] === id ? p[1] : p[0]).filter((x) => has(x) && !first.includes(x) && !next.includes(x));
  return { first, next, similar, questions: RESEARCH_Q[id] || [] };
}

// Official, free university courses. Verified Dec 2026; links go to the course's own site.
export const UNIVERSITY = [
  { uni: 'MIT', code: '6.S191', title: 'Introduction to Deep Learning', course: 'dl', tier: 'beginner', url: 'https://introtodeeplearning.com', has: 'Lectures, slides and software labs, open-sourced every year', why: 'A fast, friendly bootcamp: the best first university course on deep learning.' },
  { uni: 'Harvard', code: 'CS50 AI', title: "CS50's Introduction to Artificial Intelligence with Python", course: 'ai', tier: 'beginner', url: 'https://cs50.harvard.edu/ai', has: 'Seven weeks of lectures, notes and projects, free via OpenCourseWare', why: 'Search, knowledge, uncertainty, optimisation, learning, neural networks and language, each with a Python project.' },
  { uni: 'MIT', code: '18.06SC', title: 'Linear Algebra (Gilbert Strang)', course: 'ds', tier: 'beginner', url: 'https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011', has: 'Full lecture videos, problem-solving videos, notes and exams', why: 'The maths under PCA, regression and every neural network, taught by its most famous teacher.' },
  { uni: 'Caltech', code: 'CS 156', title: 'Learning From Data', course: 'ml', tier: 'intermediate', url: 'https://work.caltech.edu/telecourse', has: '18 recorded lectures, homework sets and a final exam', why: 'Why learning is possible at all: overfitting, generalisation and the bias-variance trade-off, explained from first principles.' },
  { uni: 'Stanford', code: 'CS229', title: 'Machine Learning', course: 'ml', tier: 'intermediate', url: 'https://cs229.stanford.edu/syllabus-summer2019.html', has: 'Lecture videos on YouTube and the class notes (PDF)', why: "Stanford's core ML course: supervised and unsupervised learning, learning theory and reinforcement learning." },
  { uni: 'MIT', code: '18.065', title: 'Matrix Methods in Data Analysis, Signal Processing, and Machine Learning', course: 'ml', tier: 'intermediate', url: 'https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/', has: 'Lecture videos, readings and problem sets', why: 'Linear algebra applied to ML and deep learning: SVD, low rank, optimisation.' },
  { uni: 'UC Berkeley', code: 'Data 100', title: 'Principles and Techniques of Data Science', course: 'ds', tier: 'intermediate', url: 'https://ds100.org', has: 'Course notes, lecture playlists, labs and a free online textbook', why: 'The full data science cycle: question, cleaning, EDA, visualisation, inference and prediction.' },
  { uni: 'UC Berkeley', code: 'CS188', title: 'Introduction to Artificial Intelligence', course: 'ai', tier: 'intermediate', url: 'https://inst.eecs.berkeley.edu/~cs188/', has: 'Slides, notes, a free textbook and the famous Pac-Man projects', why: 'Search, games, probability, decision making and reinforcement learning, built hands-on.' },
  { uni: 'Stanford', code: 'CS231n', title: 'Deep Learning for Computer Vision', course: 'dl', tier: 'intermediate', url: 'https://cs231n.stanford.edu', has: 'Course notes, assignments and lecture slides', why: 'Build, train and debug your own networks for images, from scratch in numpy.' },
  { uni: 'Carnegie Mellon', code: '11-785', title: 'Introduction to Deep Learning', course: 'dl', tier: 'intermediate', url: 'https://deeplearning.cs.cmu.edu', has: 'All lectures and recitations on YouTube, slides and homework', why: 'From perceptrons to attention and sequence models, with heavy PyTorch practice.' },
  { uni: 'Stanford', code: 'CS329S', title: 'Machine Learning Systems Design', course: 'mle', tier: 'intermediate', url: 'https://stanford-cs329s.github.io', has: 'Lecture notes and slides', why: 'Designing, deploying and maintaining real ML systems: the course behind the book Designing Machine Learning Systems.' },
  { uni: 'Stanford', code: 'CS224N', title: 'Natural Language Processing with Deep Learning', course: 'ai', tier: 'advanced', url: 'https://web.stanford.edu/class/cs224n/', has: 'Slides, notes, assignments and recorded lectures from past years', why: 'Word vectors to Transformers and LLMs, taught by the group behind many of the papers.' },
];
