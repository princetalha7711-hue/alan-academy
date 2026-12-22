# Decision Council: how to rebuild the Alan Academy front end

**Decision.** Option A: keep the no-build vanilla JS + CSS app and redesign it on a real design system.
Option B: migrate to Next.js + Tailwind + shadcn, built on Vercel from GitHub.

**Context.** The workspace cannot run `npm install`, so B can only be built and tested on Vercel. A can be tested here with Playwright. The backend (Supabase, Vercel functions) and the content data files stay either way. The owner wants a first-class editorial UI (refs: Laniwai, Mindora, Relay) and a Coursera-like structure. The owner's lean: none stated. Unknown: whether a future team will prefer React.

## Step 1: Advisers

**THE CONTRARIAN.** B fails first, and quietly. Every build is blind: if a Tailwind class, a server/client component boundary or a hydration detail is wrong, the first signal is a red Vercel build log or a blank screen on the owner's phone. The loop becomes guess, push, wait, read the log, repeat, and the owner watches broken previews. The redesign then lands half-done, in a framework nobody here can run. A's failure is different: hand-rolled CSS can drift into inconsistency, and "vanilla" can look amateur if the design system is improvised. The early warning sign for A is screens that each look a little different. For B, it is the second failed build in a row.

**THE FIRST-PRINCIPLES THINKER.** Assumptions:
1. "Premium look requires React/Tailwind." *False*: the look is typography, spacing, colour, imagery and motion. All of it is CSS.
2. "Next.js gives better performance or SEO." *Plausible but irrelevant*: the app sits behind a login, and SEO matters only for a landing page.
3. "We can test what we ship." *Verified* for A, *untested* for B.
4. "A future team will want React." *Untested.*

Starting from zero with these constraints, I would pick whatever I can verify. The quality gap comes from the design system, not the framework.

**THE EXPANSIONIST.** The upside is a public, crawlable landing page and course catalogue that markets the academy, separate from the app. Option C: keep the app no-build, but structure it like a component library (tokens, a primitives file, one module per screen). Add a static marketing page in the same repo. Once GitHub exists, a later migration to Astro or Next becomes a contained project, not a rewrite. This captures most of B's long-term upside at none of its present risk.

**THE OUTSIDER.** Why does the tool choice matter to a student? They see colours, type and whether things work. Can you show the owner a picture before building everything? It looks strange to pick a framework you can't run on the machine you work on. It would be like a chef choosing an oven they can't turn on.

**THE EXECUTOR.** Today:
1. Write the design tokens: colour, type, spacing and radius.
2. Build three key screens (landing, dashboard, lesson) and screenshot them at phone and desktop width.
3. Send the screenshots to the owner before converting the rest.

The cheapest test is the owner's reaction to those three screenshots, which takes a day, not two weeks. If he rejects the look, nothing else has been built yet.

## Step 2: Anonymous peer review (responses shuffled A–E)

- **Contrarian:** ranks the First-principles response (A), then the Executor's, the Expansionist's and the Outsider's. Strongest point: "quality is the design system, not the framework." Blind spot: none of the others priced the risk of the hand-written CSS drifting. Changes view: no.
- **First-principles:** ranks the Contrarian's (C), then the Executor's, the Expansionist's and the Outsider's. Strongest point: blind builds. Blind spot: the Expansionist assumes a later migration stays cheap, which is untested. Changes view: adds "lint the CSS against the tokens".
- **Expansionist:** ranks the Executor's, then the First-principles, Contrarian's and Outsider's. Strongest point: show screenshots before scaling. Changes view: the marketing page can come later.
- **Outsider:** ranks the Executor's, then the Contrarian's, First-principles and Expansionist's. Strongest point: show before building. Blind spot: technical voices ignore what the owner sees first.
- **Executor:** ranks the Contrarian's, then the First-principles, Expansionist's and Outsider's. Strongest point: blind B builds would stall the screenshot loop. Changes view: no.

## Step 3: Chairman

- **THE CALL:** Option A+C. Keep the no-build architecture and rebuild it on a strict token-based design system and component structure, with screenshots shown to the owner after three screens.
- **CONFIDENCE:** High. One thing would change it: if package installs become possible here, a Next.js migration becomes testable and worth reconsidering.
- **WHY:**
  1. Premium quality comes from design decisions, all of which are CSS.
  2. Only A can be verified before it ships.
  3. A component structure keeps a later framework migration contained.
- **BIGGEST RISK:** Inconsistent hand-written CSS. Guard against it with tokens only (no raw hex in components), a shared primitives file, and Playwright screenshot review at 390 px and 1440 px.
- **WHERE THE COUNCIL SPLIT:** The Expansionist wanted a public marketing site now; the Executor wanted proof first. I sided with the Executor: proof comes first, and the landing page is included only as the signed-out screen.
- **WHERE I MIGHT BE FOOLING MYSELF:** "Vanilla can look first-class" rests on design skill, not on evidence yet. The screenshots are that evidence.
- **NEXT STEPS:**
  1. Today: write the tokens and type scale (under an hour).
  2. Then: build the landing, dashboard and lesson screens.
  3. Screenshot them and send to the owner.
  4. After his yes: convert all screens, while parallel writers produce the content.
- **KILL CRITERIA:** The owner rejects two design rounds, or the CSS passes 3,000 lines with duplicated patterns. Either means: stop and reconsider a component framework.
