import { getUser, send, readJson, SB_URL, SB_KEY, SB_SERVICE, service } from './_lib.js';

// An admin sets a temporary password for a student who forgot theirs (there is no email to reset by).
export default async function handler(req, res) {
  if (req.method !== 'POST') return send(res, 405, { error: 'POST only' });
  const user = await getUser(req);
  if (!user) return send(res, 401, { error: 'Please sign in again.' });
  if (!SB_SERVICE) return send(res, 503, { error: 'Password reset needs SUPABASE_SERVICE_ROLE_KEY in Vercel.' });
  const me = await fetch(`${SB_URL}/rest/v1/profiles?id=eq.${user.id}&select=role`, { headers: { apikey: SB_KEY, Authorization: `Bearer ${user.token}` } }).then((r) => r.json()).catch(() => []);
  if (me?.[0]?.role !== 'admin') return send(res, 403, { error: 'Only a school admin can reset passwords.' });
  const body = await readJson(req);
  const id = String(body?.userId || ''), password = String(body?.password || '');
  if (!/^[0-9a-f-]{36}$/.test(id)) return send(res, 400, { error: 'Bad student id.' });
  if (password.length < 8 || password.length > 72) return send(res, 400, { error: 'The temporary password must be 8 to 72 characters.' });
  const r = await service(`/auth/v1/admin/users/${id}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ password }) });
  if (!r.ok) return send(res, 502, { error: 'Could not reset the password. Please try again.' });
  return send(res, 200, { ok: true });
}
