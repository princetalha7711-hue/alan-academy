import { getUser, send, readJson, SB_URL, SB_KEY, SB_SERVICE, service } from './_lib.js';

// Downloads an arXiv PDF once into the shared 'library' bucket so every student
// reads it inside the app. arXiv ids only (not an open proxy); only the server can write there.
export default async function handler(req, res) {
  try {
    if (req.method !== 'POST') return send(res, 405, { error: 'POST only' });
    const user = await getUser(req);
    if (!user) return send(res, 401, { error: 'Please sign in again.' });
    const body = await readJson(req);
    const arxiv = body?.arxiv;
    if (!/^\d{4}\.\d{4,5}$/.test(arxiv || '')) return send(res, 400, { error: 'Bad arXiv id' });

    const used = await fetch(`${SB_URL}/rest/v1/rpc/bump_usage`, { method: 'POST', headers: { apikey: SB_KEY, Authorization: `Bearer ${user.token}`, 'Content-Type': 'application/json' }, body: JSON.stringify({ p_kind: 'import' }) }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
    if (typeof used !== 'number') return send(res, 503, { error: 'Could not check your usage just now. Please try again.' });
    if (used > +(process.env.ALAN_HOURLY_LIMIT || 60)) return send(res, 429, { error: 'Too many papers opened this hour. Please try again later.' });
    const path = `arxiv/${arxiv}.pdf`;
    const exists = await fetch(`${SB_URL}/storage/v1/object/info/library/${path}`, { headers: { apikey: SB_KEY, Authorization: `Bearer ${user.token}` } });
    if (exists.ok) return send(res, 200, { path, cached: true });
    if (!SB_SERVICE) return send(res, 503, { error: 'Library downloads are not set up yet: the admin must add SUPABASE_SERVICE_ROLE_KEY in Vercel.' });

    const pdf = await fetch(`https://arxiv.org/pdf/${arxiv}`, { headers: { 'User-Agent': 'AlanAcademy/1.0 (education app)' }, redirect: 'follow', signal: AbortSignal.timeout(40000) });
    if (!pdf.ok || !(pdf.headers.get('content-type') || '').includes('pdf')) return send(res, 502, { error: `arXiv did not return a PDF (${pdf.status})` });
    if (+pdf.headers.get('content-length') > 50 * 1048576) return send(res, 413, { error: 'This PDF is larger than 50 MB.' });
    const bytes = Buffer.from(await pdf.arrayBuffer());

    const up = await service(`/storage/v1/object/library/${path}`, { method: 'POST', headers: { 'Content-Type': 'application/pdf', 'x-upsert': 'false' }, body: bytes, signal: AbortSignal.timeout(15000) });
    if (!up.ok && up.status !== 409) {
      const t = await up.text();
      if (!/Duplicate|already exists/i.test(t)) return send(res, 502, { error: `Storage upload failed: ${t.slice(0, 200)}` });
    }
    return send(res, 200, { path, cached: false, bytes: bytes.length });
  } catch (e) {
    return send(res, 502, { error: e.name === 'TimeoutError' ? 'arXiv took too long, please try again.' : 'Could not prepare this document.' });
  }
}
