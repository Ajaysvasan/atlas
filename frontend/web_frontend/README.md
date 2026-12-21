# Atlas web frontend

The web app for Atlas, built with React and Tailwind CSS. Users create an account, upload
private documents, ask questions, and come back to earlier conversations. It talks only to
the Java REST API ([`backend/atlas`](../../backend/atlas/README.md)), never to the Python
pipeline directly.

[← Project README](../../README.md) · [Java API](../../backend/atlas/README.md) ·
[Python pipeline](../../backend/app/README.md) · [REST API reference](../../backend/BACKEND.md#rest-api)

## Stack

React 19, React Router 8, Tailwind CSS 4 (through `@tailwindcss/vite`), TypeScript, and Vite.
Motion uses GSAP (ScrollTrigger, SplitText) and Lenis. Tests use Vitest, jsdom and Testing
Library. There is no state library: conversations live in a small external store read with
`useSyncExternalStore`.

## Setup

Requires Node.js 20.19+ or 22.12+.

```bash
npm install
cp .env.example .env
```

| Variable | Default | Purpose |
|---|---|---|
| `VITE_API_BASE_URL` | `http://localhost:8080` | Where the Java API listens. Restart `npm run dev` after changing it. |

The API's CORS list must include this app's address. The default
(`http://localhost:5173`, `http://localhost:3000`) covers `npm run dev`. Set
`ATLAS_ALLOWED_ORIGINS` on the Java side for anything else.

## Scripts

```bash
npm run dev         # dev server on http://localhost:5173
npm run build       # type check, then a production build into dist/
npm run preview     # serve the production build
npm test            # Vitest, once
npm run typecheck   # TypeScript only
```

For working pages, the Java API and the Python pipeline must both be running; see
[Running](../../README.md#running) in the project README. Without them, the landing page
still works and the app reports the API as unreachable.

## Pages

| Route | Page |
|---|---|
| `/` | Landing page: what Atlas does and how it works |
| `/signin`, `/signup` | Sign in and registration. Validation matches the API's rules. |
| `/workspace` | Ask a question to start a new conversation. The history rail lists past conversations from the server. |
| `/workspace/:conversationId` | Continue a conversation. Its earlier questions and answers load from the server. |
| `/documents` | Upload documents (PDF, DOCX, PPTX, XLSX, TXT, MD, HTML, JSON, CSV), with progress and per-file results |
| `/coding` | Coding: choose a model (local download, or an API key), pick or create a workspace, and start a coding conversation |
| `/coding/:conversationId` | Continue a coding conversation. Turns run asynchronously with live progress. The inspector holds proposed changes as diffs (Apply, Discard, Undo, labelled "not executed"), the file tree, search, consent and workspace actions. |
| anything else | Not found |

`/workspace`, `/documents` and `/coding` require sign-in. The Coding page is loaded as its own chunk on first visit. The header shows whether the API is reachable.

## How it talks to the API

All calls go through [`src/lib/api.ts`](src/lib/api.ts):

- **Endpoints:** `/register`, `/login`, `/query`, `/ingest`, `/conversations`,
  `/conversations/{id}/exchanges` and `/actuator/health`.
- **Headers:** every request sends an `X-Request-Id` (`web-<uuid>`).
- **Errors:** they come back as `ApiError`, carrying the server's `code`, field errors and
  `Retry-After`.
- **Uploads:** they use `XMLHttpRequest` so progress can be shown.
- **Queries:** they take seconds on a GPU but minutes on a CPU, so the composer shows elapsed
  time and allows cancelling.

Auth and history are handled like this:

- **Session:** [`src/lib/auth.tsx`](src/lib/auth.tsx) keeps the JWT in `sessionStorage`. It
  survives a reload but not closing the tab. The app signs out on expiry or on any 401 from
  an authenticated call.
- **History:** [`src/lib/conversations.ts`](src/lib/conversations.ts) reads conversation
  history from the server, paged with "Load more".
- **Cached answer details:** each answer's status, timing, retry count and warnings aren't
  stored on the server, so they're cached per user in `localStorage`.

Coding works like this:

- **Client and store:** it has its own client, [`src/lib/coding.ts`](src/lib/coding.ts) (the
  `/coding/**` routes, including PUT and DELETE), and its own store,
  [`src/lib/codingStore.ts`](src/lib/codingStore.ts). Both are separate from the thinking
  conversations. The server holds all coding state, and the browser persists none of it.
- **API keys:** a key is typed into a password field and sent once, in the body of
  `PUT /coding/providers/{p}/credential`. The field is cleared straight away. A key is never
  stored in `localStorage` or `sessionStorage`, and never put in a URL. The server never sends
  it back.
- **Turns:** a turn is submitted with a client request id, kept for retries so a retry can't
  start a second run, along with the workspace revision and model version it was written
  against. Its events are then polled by sequence, with back-off (600 ms rising to 2.5 s),
  until the run ends.
- **Consent:** a hosted provider needs this workspace's consent before Send is enabled.
- **Anthropic fallback:** when the chosen Anthropic model has the server-side refusal fallback,
  Settings says so.

## Layout

```text
src/
  main.tsx, router.tsx        entry and routes
  lib/                        api client, auth, conversation store, coding client + store, motion helpers, formatting
  components/                 header and menu, app shell, voyage route, sea chart, answer renderer, ...
  components/coding/          Coding setup + model switcher, inspector (diff review, files, search, workspace)
  pages/                      Landing, Auth, Workspace, Documents, Coding, NotFound
  styles/index.css            design tokens and Tailwind theme
test/                         Vitest suites (api client, conversation store, routing, components, coding client/store/page)
```

## Design

The look is an original high-seas adventure: a shonen poster set on a sea chart. It borrows
no franchise's names, logo, characters or artwork.

- **Colours:** night-sea navy (`#0B1626`), parchment ink (`#EFE3C8`), one vermilion accent
  (`#E0442E`), and brass (`#C9A04A`) on less than 5% of any page. Small vermilion text uses
  `--accent-ink` (`#F0533A`), because the accent alone measures 4.35:1 on the navy and
  WCAG AA needs 4.5:1.
- **Fonts:** Anton for headings, in capitals (the `.display` class); Zen Kaku Gothic New for
  body text, questions and answers; JetBrains Mono for labels. Grain over the page reads as
  chart paper.
- **The voyage route** ([`Meridian.tsx`](src/components/Meridian.tsx)) is the recurring element:
  a dashed vermilion line with diamond port markers. It runs down the landing page (one port
  per section), the edge of the sign-in panel and the conversation log (one port per question),
  and a ship's marker sails down it while a query runs.
- **The hero** ([`SeaChart.tsx`](src/components/SeaChart.tsx)) is an SVG chart drawn in code:
  seeded islands with depth contours, rhumb lines from a compass rose, soundings, and the route
  through six ports, one per pipeline stage. To use your own key art, put a 2560×1440 image in
  `public/` and set `HERO_ART` in [`Landing.tsx`](src/pages/Landing.tsx); the chart then sits
  over it, dimmed.
- **Section labels** carry a light nautical voice, in English and Japanese: *The voyage / 航海*,
  *Ports of call / 寄港地*, *Own waters / 領海*, *Set sail / 出航*, *Ship's log / 航海日誌*,
  *Cargo / 積荷*. Buttons, form labels, errors and navigation stay plain.

All colours come from the tokens in [`src/styles/index.css`](src/styles/index.css). Animation
runs only when the system allows motion (`prefers-reduced-motion`): the route draws itself in,
headings reveal line by line, and the chart drifts slightly on scroll. Otherwise everything is
shown complete and still.
