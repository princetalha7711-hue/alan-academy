// Shared server helpers. No dependencies: Node 18+ fetch only.
const SB_URL = process.env.SUPABASE_URL;
const SB_KEY = process.env.SUPABASE_ANON_KEY;

// Returns the signed-in user or null. Every API route requires a real session,
// so the free LLM quota can't be drained by strangers.
export async function getUser(req) {
  const token = (req.headers.authorization || '').replace(/^Bearer /, '');
  if (!token || !SB_URL) return null;
  const r = await fetch(`${SB_URL}/auth/v1/user`, { headers: { apikey: SB_KEY, Authorization: `Bearer ${token}` } });
  if (!r.ok) return null;
  return { ...(await r.json()), token };
}

export function send(res, status, body) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json');
  res.end(JSON.stringify(body));
}

export async function readJson(req) {
  if (req.body && typeof req.body === 'object') return req.body;
  let raw = '';
  for await (const c of req) raw += c;
  try { return raw ? JSON.parse(raw) : {}; } catch { return null; }
}

// Server-only writes to shared content (lessons, library). Never sent to browsers.
export const SB_SERVICE = process.env.SUPABASE_SERVICE_ROLE_KEY;
// New-style sb_secret_ keys go in the apikey header only; legacy service_role JWTs also go in Authorization.
export const service = (path, init = {}) => fetch(`${SB_URL}${path}`, { ...init, headers: { apikey: SB_SERVICE, ...(SB_SERVICE?.startsWith('sb_') ? {} : { Authorization: `Bearer ${SB_SERVICE}` }), ...(init.headers || {}) } });

export { SB_URL, SB_KEY };
