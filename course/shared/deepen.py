"""Insert extra teaching pages into a lesson, just before each topic's practice (the 'drill | sub' page).

Usage: python3 shared/deepen.py lessons/<slug> additions/<slug>.md
The additions file has blocks:   @@ sub   (pages for that topic, separated by ---)
                                 @@ mistakes / @@ summary   (lines added to the end of those sections)
Running it twice is safe: a marker comment records that the file was deepened.
"""
import re, sys
lesson, add = sys.argv[1], sys.argv[2]
path = f"{lesson}/content.md"; s = open(path).read()
if "<!-- deepened -->" in s: sys.exit(f"{path} already deepened")
blocks = re.split(r"^@@ +(\S+)\s*$", open(add).read(), flags=re.M)[1:]
for sub, text in zip(blocks[::2], blocks[1::2]):
    text = text.strip("\n")
    if sub in ("mistakes", "summary"):
        m = re.search(rf"^=== {sub} \|.*?(?=^=== )", s, flags=re.M | re.S)
        assert m, f"no {sub} section"
        s = s[:m.end()].rstrip("\n") + "\n" + text + "\n\n" + s[m.end():]
        continue
    key = f"\n---\ndrill | {sub}\n"
    assert s.count(key) == 1, f"no single drill for {sub}"
    s = s.replace(key, "\n---\n" + text + "\n" + key)
open(path, "w").write(s.rstrip("\n") + "\n<!-- deepened -->\n")
print(path, len(s.split()), "words")
