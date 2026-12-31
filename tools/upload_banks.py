#!/usr/bin/env python3
"""Encrypt the new Python / Apache Spark / ML Engineering / Data Science / Artificial Intelligence / Machine Learning question banks and
upsert them into Supabase `generated_lessons` as rows `bank:<bankId>`.

Why encrypted: the repo is public and `generated_lessons` is readable by any
signed-in student (gen_read policy), so answer keys must never sit there (or
in git, or in the client) in plaintext. Each bank is AES-256-GCM encrypted
with a random 32-byte key kept only in `.course-bank-key` (gitignored,
chmod 600) locally and in the Vercel env var COURSE_BANK_KEY in production.
api/course.js is the only reader: it decrypts server-side, serves shuffled
questions without answers, and scores submissions server-side.

Bank ids:
  <course>:m<module>:t<topic>:test|review   e.g. python:m1:t1:test
  <course>:m<module>:module                 e.g. spark:m3:module
  <course>:s<section>:section               e.g. python:s2:section
  <course>:placement:part<1-4>              20 questions each

Usage:
  python3 tools/upload_banks.py [--dry-run] [--course COURSE ...]
                                [--source-root DIR]
                                [--key-file FILE] [--rows-file FILE]

Without --course, all courses (python, spark, mle, ds, ai, ml) are
collected/uploaded, as before for python/spark. Repeat --course (e.g.
--course ai) to upload only the named course(s); read-back verification
still expects every course's banks in Supabase, so a
single-course run is for adding/refreshing one course alongside the others.
(With ml added: 594 rows, 23,760 questions in total.)

Idempotent: re-running re-encrypts (fresh IVs) and upserts the same lesson
ids. The key file is created once and reused; deleting it orphans every
uploaded bank, so back it up somewhere private. WARNING: if the key file
does not exist at the given path a NEW key is generated, orphaning every
previously uploaded bank -- always point --key-file at the existing key
when running from a tree that does not contain it.

Crypto: uses the `cryptography` package if installed, otherwise shells out
to Node's built-in crypto (key and plaintext go over stdin, never argv).
Upload uses the local Supabase helper (override with SUPABASE_HELPER_DIR).
"""
import argparse
import base64
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COURSES = {"python": "python", "spark": "apache-spark",
           "mle": "ml-engineering", "ds": "data-science",
           "ai": "ai", "ml": "ml"}  # course id -> source dir
EXPECTED = {"python": 3980, "spark": 3860, "mle": 3980, "ds": 3980, "ai": 3980, "ml": 3980}
EXPECTED_BANKS_PER_COURSE = 99  # 80 topic + 10 module + 5 section + 4 placement
REQUIRED_FIELDS = ("id", "topic", "type", "difficulty", "question", "options",
                   "answer", "explanation", "why_others_are_wrong", "source")


# ---------------------------------------------------------------- key handling
def load_or_create_key(key_file: Path) -> bytes:
    if key_file.exists():
        key = base64.b64decode(key_file.read_text().strip())
        if len(key) != 32:
            sys.exit(f"{key_file} does not hold a base64 32-byte key; refusing to continue")
    else:
        key = secrets.token_bytes(32)
        # O_EXCL so two racing runs cannot silently pick different keys.
        fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(base64.b64encode(key).decode() + "\n")
        print(f"generated new bank key at {key_file} (set it as Vercel env COURSE_BANK_KEY)")
    os.chmod(key_file, 0o600)
    return key


# ------------------------------------------------------------------- crypto
_NODE_CRYPTO = r"""
const crypto = require('crypto');
let raw = '';
process.stdin.on('data', c => raw += c).on('end', () => {
  const { key_b64, ops } = JSON.parse(raw);
  const key = Buffer.from(key_b64, 'base64');
  const out = ops.map(op => {
    if (op.op === 'encrypt') {
      const iv = crypto.randomBytes(12);
      const c = crypto.createCipheriv('aes-256-gcm', key, iv);
      const cipher = Buffer.concat([c.update(Buffer.from(op.plaintext_b64, 'base64')), c.final()]);
      return { iv: iv.toString('base64'), tag: c.getAuthTag().toString('base64'),
               cipher: cipher.toString('base64') };
    }
    const d = crypto.createDecipheriv('aes-256-gcm', key, Buffer.from(op.iv, 'base64'));
    d.setAuthTag(Buffer.from(op.tag, 'base64'));
    const plain = Buffer.concat([d.update(Buffer.from(op.cipher, 'base64')), d.final()]);
    return { plaintext_b64: plain.toString('base64') };
  });
  process.stdout.write(JSON.stringify(out));
});
"""


def crypto_ops(key: bytes, ops: list) -> list:
    """Run a batch of AES-256-GCM encrypt/decrypt ops. ops items are dicts
    with plaintext bytes (encrypt) or iv/tag/cipher base64 (decrypt)."""
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        payload = {"key_b64": base64.b64encode(key).decode(), "ops": []}
        for op in ops:
            if op["op"] == "encrypt":
                payload["ops"].append({"op": "encrypt",
                                        "plaintext_b64": base64.b64encode(op["plaintext"]).decode()})
            else:
                payload["ops"].append({k: op[k] for k in ("op", "iv", "tag", "cipher")})
        r = subprocess.run(["node", "-e", _NODE_CRYPTO], input=json.dumps(payload),
                           capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            sys.exit(f"node crypto helper failed: {r.stderr.strip()[:500]}")
        results = json.loads(r.stdout)
        for res in results:
            if "plaintext_b64" in res:
                res["plaintext"] = base64.b64decode(res.pop("plaintext_b64"))
        return results
    aes = AESGCM(key)
    out = []
    for op in ops:
        if op["op"] == "encrypt":
            iv = secrets.token_bytes(12)
            sealed = aes.encrypt(iv, op["plaintext"], None)  # ciphertext || tag
            out.append({"iv": base64.b64encode(iv).decode(),
                        "tag": base64.b64encode(sealed[-16:]).decode(),
                        "cipher": base64.b64encode(sealed[:-16]).decode()})
        else:
            sealed = base64.b64decode(op["cipher"]) + base64.b64decode(op["tag"])
            out.append({"plaintext": aes.decrypt(base64.b64decode(op["iv"]), sealed, None)})
    return out


# ------------------------------------------------------------------ grouping
def load_questions(path: Path) -> list:
    data = json.loads(path.read_text())
    qs = data["questions"] if isinstance(data, dict) else data
    if not isinstance(qs, list):
        sys.exit(f"{path}: expected a list of questions")
    return qs


def normalize(q: dict, where: str) -> dict:
    for field in REQUIRED_FIELDS:
        if field not in q:
            sys.exit(f"{where}: question {q.get('id')} missing field {field}")
    if len(q["options"]) != 4 or q["answer"] not in q["options"]:
        sys.exit(f"{where}: question {q['id']} must have 4 options including the answer")
    q = dict(q)
    if q.get("image"):
        # Frontend maps the basename to /preview/<course>/img/<basename>.
        q["image"] = os.path.basename(q["image"])
    return q


def placement_parts(course: str, qs: list) -> dict:
    """Split the 80 placement questions into 4 parts of 20. Python and MLE
    ids carry the module (-m1- .. -m4-); Spark ids are sequential, so fall back to
    order chunks of 20 (its topics cycle module by module in order)."""
    parts = {1: [], 2: [], 3: [], 4: []}
    for q in qs:
        m = re.search(r"-m([1-4])-", q["id"])
        if not m:
            parts = None
            break
        parts[int(m.group(1))].append(q)
    if parts is None or any(len(v) != 20 for v in parts.values()):
        if len(qs) != 80:
            sys.exit(f"{course} placement: expected 80 questions, got {len(qs)}")
        parts = {i + 1: qs[i * 20:(i + 1) * 20] for i in range(4)}
    return {f"{course}:placement:part{i}": parts[i] for i in range(1, 5)}


def collect_banks(source_root: Path, selected=None) -> dict:
    """Return {bank_id: [questions]} for the selected courses (default: all),
    fully validated."""
    banks = {}
    for course, dirname in COURSES.items():
        if selected is not None and course not in selected:
            continue
        root = source_root / dirname
        if not root.is_dir():
            sys.exit(f"source dir not found: {root}")
        found = 0
        for path in sorted(root.rglob("*.json")):
            if path.name == "plan.json":
                continue
            if "fix-work" in path.relative_to(root).parts:
                continue  # scratch copies from council fixes, not banks (ml)
            rel = path.relative_to(root)
            qs = [normalize(q, str(rel)) for q in load_questions(path)]
            found += len(qs)
            if path.name == "placement-test.json":
                banks.update(placement_parts(course, qs))
                continue
            sec = re.fullmatch(r"section-(\d+)", rel.parts[0]) if len(rel.parts) > 1 else None
            mod = re.fullmatch(r"module-(\d+)", rel.parts[1]) if len(rel.parts) > 2 else None
            topic = re.fullmatch(r"topic-(\d+)-(test|review)\.json", path.name)
            if topic and mod:
                bank = f"{course}:m{mod.group(1)}:t{topic.group(1)}:{topic.group(2)}"
            elif path.name == "module-test.json" and mod:
                bank = f"{course}:m{mod.group(1)}:module"
            elif path.name == "section-test.json" and sec and len(rel.parts) == 2:
                bank = f"{course}:s{sec.group(1)}:section"
            else:
                sys.exit(f"unrecognized question file layout: {course}/{rel}")
            if bank in banks:
                sys.exit(f"duplicate bank id {bank} (from {rel})")
            banks[bank] = qs
        if found != EXPECTED[course]:
            sys.exit(f"{course}: expected {EXPECTED[course]} questions, found {found}")
        n_banks = sum(1 for b in banks if b.startswith(course + ":"))
        if n_banks != EXPECTED_BANKS_PER_COURSE:
            sys.exit(f"{course}: expected {EXPECTED_BANKS_PER_COURSE} banks, found {n_banks}")
    for bank, qs in banks.items():
        ids = [q["id"] for q in qs]
        if len(set(ids)) != len(ids):
            sys.exit(f"{bank}: duplicate question ids inside one bank")
        if not qs:
            sys.exit(f"{bank}: empty bank")
    return banks


# ------------------------------------------------------------------- supabase
def supabase_call():
    helper_dir = os.environ.get(
        "SUPABASE_HELPER_DIR",
        str(Path.home() / "workspace/custom-connectors/custom.supabase/bin"))
    sys.path.insert(0, helper_dir)
    try:
        from supabase import call
    except ImportError:
        sys.exit(f"Supabase helper not found in {helper_dir} (set SUPABASE_HELPER_DIR)")
    return call


def upload(call, rows: list) -> None:
    for i in range(0, len(rows), 20):
        batch = rows[i:i + 20]
        status, text = call(
            "POST", "/rest/v1/generated_lessons?on_conflict=lesson_id", batch,
            extra_headers={"Prefer": "resolution=merge-duplicates,return=minimal"})
        if status not in (200, 201, 204):
            sys.exit(f"upsert failed at batch {i // 20}: HTTP {status}: {text[:500]}")
        print(f"upserted {min(i + 20, len(rows))}/{len(rows)} rows")


def verify(call, key: bytes, banks: dict) -> None:
    rows, offset = [], 0
    while True:
        status, text = call(
            "GET", "/rest/v1/generated_lessons?lesson_id=like.bank:*"
                   f"&select=lesson_id,body&order=lesson_id.asc&limit=50&offset={offset}")
        if status != 200:
            sys.exit(f"verify read failed: HTTP {status}: {text[:500]}")
        page = json.loads(text)
        rows.extend(page)
        if len(page) < 50:
            break
        offset += 50
    # All courses' banks must be present even on a single-course upload:
    # 99 banks x 6 courses = 594 rows, 23,760 questions in total.
    expected_rows = EXPECTED_BANKS_PER_COURSE * len(COURSES)
    if len(rows) != expected_rows:
        sys.exit(f"verify: expected {expected_rows} bank rows, read back {len(rows)}")
    totals = {c: 0 for c in COURSES}
    for row in rows:
        body = row["body"]
        if row["lesson_id"] != "bank:" + body["bank"] or body.get("v") != 1 \
                or body.get("course") not in COURSES:
            sys.exit(f"verify: malformed row {row['lesson_id']}")
        # Banks collected in this run are checked against their source;
        # other courses' rows are checked via the per-course totals below.
        if body["bank"] in banks and body["count"] != len(banks[body["bank"]]):
            sys.exit(f"verify: {body['bank']} count {body['count']} != source "
                     f"{len(banks[body['bank']])}")
        totals[body["course"]] += body["count"]
    if totals != EXPECTED:
        sys.exit(f"verify: per-course totals {totals} != expected {EXPECTED}")
    # Decrypt every bank collected in this run end to end and compare the
    # full question list with the source (for a --bank run this is exactly
    # the changed banks; ids alone would not prove option order).
    by_bank = {r["body"]["bank"]: r["body"] for r in rows}
    for bank_id in sorted(banks):
        body = by_bank.get(bank_id)
        if body is None:
            sys.exit(f"verify: bank {bank_id} missing from read-back")
        plain = crypto_ops(key, [{"op": "decrypt", "iv": body["iv"],
                                  "tag": body["tag"],
                                  "cipher": body["cipher"]}])[0]["plaintext"]
        if json.loads(plain) != banks[bank_id]:
            sys.exit(f"verify: decrypted bank {bank_id} does not match source")
    print(f"verified: {len(rows)} rows, totals {totals} "
          f"(sum {sum(totals.values())}), {len(banks)} collected bank(s) "
          "decrypt and match source")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", default=str(Path.home() / "workspace/courses"))
    ap.add_argument("--key-file", default=str(REPO / ".course-bank-key"))
    ap.add_argument("--rows-file", default=str(REPO / "bank-rows.json"))
    ap.add_argument("--dry-run", action="store_true",
                    help="encrypt and write the rows file, but do not upload")
    ap.add_argument("--course", action="append", choices=sorted(COURSES),
                    metavar="COURSE",
                    help="upload only this course (repeatable); default: all "
                         "courses. Verification still expects all courses' "
                         "banks (594 rows) in Supabase")
    ap.add_argument("--bank", action="append", metavar="BANK_ID",
                    help="upload only this bank id, e.g. python:m10:t2:test "
                         "(repeatable). The whole course is still collected "
                         "and validated first; verification still expects "
                         "all 594 rows in Supabase")
    ap.add_argument("--require-existing-key", action="store_true",
                    help="refuse to run if --key-file does not exist, "
                         "instead of generating a new key (which would "
                         "orphan every previously uploaded bank)")
    args = ap.parse_args()

    if args.require_existing_key and not Path(args.key_file).exists():
        sys.exit(f"key file not found: {args.key_file}; refusing to "
                 "generate a new key (it would orphan existing banks)")
    key = load_or_create_key(Path(args.key_file))
    banks = collect_banks(Path(args.source_root),
                          set(args.course) if args.course else None)
    if args.bank:
        missing = [b for b in args.bank if b not in banks]
        if missing:
            sys.exit(f"unknown bank id(s): {', '.join(missing)}")
        banks = {b: banks[b] for b in args.bank}
    print(f"collected {len(banks)} banks, "
          f"{sum(len(qs) for qs in banks.values())} questions")

    bank_ids = sorted(banks)
    sealed = crypto_ops(key, [
        {"op": "encrypt",
         "plaintext": json.dumps(banks[b], ensure_ascii=False).encode()}
        for b in bank_ids])
    rows = [{"lesson_id": f"bank:{b}",
             "body": {"v": 1, "course": b.split(":")[0], "bank": b,
                      "count": len(banks[b]), **s}}
            for b, s in zip(bank_ids, sealed)]

    Path(args.rows_file).write_text(json.dumps(rows))
    print(f"wrote {len(rows)} encrypted rows to {args.rows_file} (gitignored)")

    if args.dry_run:
        # Decrypt one row end to end and compare ids with the source, so a
        # dry run proves the key + encryption round-trip without uploading.
        for probe in rows:
            probe_id = probe["body"]["bank"]
            plain = crypto_ops(key, [{"op": "decrypt",
                                      "iv": probe["body"]["iv"],
                                      "tag": probe["body"]["tag"],
                                      "cipher": probe["body"]["cipher"]}])[0]["plaintext"]
            if json.loads(plain) != banks[probe_id]:
                sys.exit(f"dry run: decrypted bank {probe_id} does not "
                         "match source")
        print(f"dry run: {len(rows)} bank(s) decrypt and match source; "
              "skipping upload and read-back verification")
        return
    call = supabase_call()
    upload(call, rows)
    verify(call, key, banks)


if __name__ == "__main__":
    main()
