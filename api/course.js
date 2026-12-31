// New-course (Python / Apache Spark / ML Engineering / Data Science / Artificial Intelligence / Machine Learning) question banks.
//
// Answer keys live only inside AES-256-GCM encrypted rows in Supabase
// `generated_lessons` (lesson_id `bank:<bankId>`), written by
// tools/upload_banks.py. That table is readable by any signed-in student,
// hence the encryption; the key exists only in the COURSE_BANK_KEY env var
// (base64, 32 bytes) and the local gitignored .course-bank-key file.
//
// POST {action:'start', bank, count?} -> shuffled questions (a shuffled
//   sample of `count` when given), no answers/explanations
// POST {action:'submit', sitting, answers:{qid: optionText}}
//                               -> server-side score + explanations
// A sitting token binds bank + served question order + user + expiry (2h)
// with an HMAC, so a client cannot forge or replay someone else's sitting.
//
// Local testing only (never set these in production):
//   COURSE_BANK_FILE=<path to bank-rows.json>  read encrypted rows from disk
//   COURSE_BANK_TEST_UID=<id>                  bypass getUser as this user
import crypto from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { getUser, send, readJson, service } from './_lib.js';

const BANK_RE = /^(python|spark|mle|ds|ai|ml):(?:m\d+:t\d+:(?:test|review)|m\d+:module|s\d+:section|placement:part[1-4])$/;
const PASS_PCT = 80;
const SITTING_TTL_S = 2 * 60 * 60;

function bankKey() {
  const key = Buffer.from(process.env.COURSE_BANK_KEY || '', 'base64');
  return key.length === 32 ? key : null;
}

function titleFor(bank) {
  const [course, a, b, c] = bank.split(':');
  const name = { python: 'Python', mle: 'ML Engineering', ds: 'Data Science', ai: 'Artificial Intelligence', ml: 'Machine Learning' }[course] || 'Apache Spark';
  if (a === 'placement') return `${name} placement test, part ${b.replace('part', '')}`;
  if (b === 'module') return `${name} module ${a.slice(1)} test`;
  if (b === 'section') return `${name} section ${a.slice(1)} test`;
  return `${name} module ${a.slice(1)}, topic ${b.slice(1)} ${c}`;
}

async function fetchBankRow(bank) {
  if (process.env.COURSE_BANK_FILE) {
    const rows = JSON.parse(await readFile(process.env.COURSE_BANK_FILE, 'utf8'));
    const row = rows.find((r) => r.lesson_id === `bank:${bank}`);
    return row ? row.body : null;
  }
  const r = await service(
    `/rest/v1/generated_lessons?lesson_id=eq.${encodeURIComponent(`bank:${bank}`)}&select=body`);
  if (!r.ok) throw new Error(`bank fetch failed: HTTP ${r.status}`);
  const rows = await r.json();
  return rows.length ? rows[0].body : null;
}

function decryptBank(key, body) {
  if (!body || body.v !== 1) throw new Error('unsupported bank body');
  const decipher = crypto.createDecipheriv('aes-256-gcm', key, Buffer.from(body.iv, 'base64'));
  decipher.setAuthTag(Buffer.from(body.tag, 'base64'));
  const plain = Buffer.concat([
    decipher.update(Buffer.from(body.cipher, 'base64')), decipher.final()]);
  return JSON.parse(plain.toString('utf8'));
}

async function loadQuestions(key, bank) {
  const body = await fetchBankRow(bank);
  if (!body) return null;
  return decryptBank(key, body);
}

function shuffle(arr) {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) {
    const j = crypto.randomInt(i + 1);
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function signSitting(key, payload) {
  const data = Buffer.from(JSON.stringify(payload)).toString('base64url');
  const sig = crypto.createHmac('sha256', key).update(data).digest('hex');
  return `${data}.${sig}`;
}

function verifySitting(key, sitting) {
  if (typeof sitting !== 'string') return null;
  const dot = sitting.lastIndexOf('.');
  if (dot <= 0) return null;
  const data = sitting.slice(0, dot);
  const sig = Buffer.from(sitting.slice(dot + 1), 'utf8');
  const expected = Buffer.from(
    crypto.createHmac('sha256', key).update(data).digest('hex'), 'utf8');
  if (sig.length !== expected.length || !crypto.timingSafeEqual(sig, expected)) return null;
  try {
    const payload = JSON.parse(Buffer.from(data, 'base64url').toString('utf8'));
    if (!BANK_RE.test(payload.bank || '') || !Array.isArray(payload.qids)) return null;
    if (!(payload.exp > Math.floor(Date.now() / 1000))) return null;
    return payload;
  } catch { return null; }
}

async function recordAttempt(userId, bank, score, total) {
  // Best effort only; skipped in local file/test mode so tests never write.
  if (process.env.COURSE_BANK_FILE || process.env.COURSE_BANK_TEST_UID) return;
  try {
    await service('/rest/v1/quiz_attempts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Prefer: 'return=minimal' },
      body: JSON.stringify({
        user_id: userId, ref: `nc:${bank}`, kind: 'nc-quiz',
        score, total, details: {},
      }),
    });
  } catch { /* scoring response must not fail because recording did */ }
}

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method !== 'POST') return send(res, 405, { error: 'POST only' });

  // COURSE_BANK_TEST_UID bypasses auth for local tests. Never set it in prod.
  const user = process.env.COURSE_BANK_TEST_UID
    ? { id: process.env.COURSE_BANK_TEST_UID }
    : await getUser(req);
  if (!user) return send(res, 401, { error: 'sign in required' });

  const key = bankKey();
  if (!key) return send(res, 500, { error: 'course banks not configured' });

  const body = await readJson(req);
  if (!body || typeof body !== 'object') return send(res, 400, { error: 'bad JSON' });

  try {
    if (body.action === 'start') {
      const bank = body.bank;
      if (!BANK_RE.test(bank || '')) return send(res, 400, { error: 'unknown bank' });
      const questions = await loadQuestions(key, bank);
      if (!questions) return send(res, 404, { error: 'bank not found' });
      // optional sitting size (DL-style tests ask 10/20/30 from a bigger bank);
      // sampling happens after the shuffle, on the server, every sitting
      let count = questions.length;
      if (body.count !== undefined) {
        if (!Number.isInteger(body.count) || body.count < 1 || body.count > 100)
          return send(res, 400, { error: 'bad count' });
        count = Math.min(body.count, questions.length);
      }
      const served = shuffle(questions).slice(0, count);
      const sitting = signSitting(key, {
        bank,
        qids: served.map((q) => q.id),
        exp: Math.floor(Date.now() / 1000) + SITTING_TTL_S,
        uid: user.id,
      });
      return send(res, 200, {
        sitting,
        bank,
        course: bank.split(':')[0],
        title: titleFor(bank),
        pass_pct: PASS_PCT,
        total: served.length,
        // Deliberately no answer / explanation / why_others_are_wrong / source.
        // image is a basename; the frontend maps it to /preview/<course>/img/<image>.
        questions: served.map((q) => ({
          id: q.id,
          question: q.question,
          options: shuffle(q.options),
          image: q.image || null,
        })),
      });
    }

    if (body.action === 'submit') {
      const payload = verifySitting(key, body.sitting);
      if (!payload) return send(res, 400, { error: 'invalid or expired sitting' });
      if (payload.uid !== user.id) return send(res, 403, { error: 'sitting belongs to another user' });
      const answers = (body.answers && typeof body.answers === 'object') ? body.answers : {};
      const questions = await loadQuestions(key, payload.bank);
      if (!questions) return send(res, 404, { error: 'bank not found' });
      const byId = new Map(questions.map((q) => [q.id, q]));
      let score = 0;
      const results = [];
      for (const qid of payload.qids) {
        const q = byId.get(qid);
        if (!q) return send(res, 400, { error: 'sitting does not match bank' });
        const correct = answers[qid] === q.answer;
        if (correct) score++;
        results.push({
          id: q.id,
          correct,
          correct_answer: q.answer,
          explanation: q.explanation,
          why_others_are_wrong: q.why_others_are_wrong,
        });
      }
      const total = payload.qids.length;
      const pct = total ? Math.round((score / total) * 1000) / 10 : 0;
      const passed = total > 0 && (score / total) * 100 >= PASS_PCT;
      await recordAttempt(user.id, payload.bank, score, total);
      return send(res, 200, { bank: payload.bank, score, total, pct, passed, results });
    }

    return send(res, 400, { error: 'unknown action' });
  } catch (e) {
    console.error('course api:', e.message);
    return send(res, 500, { error: 'course bank unavailable' });
  }
}
