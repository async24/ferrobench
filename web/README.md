# ferrobench.dev

The leaderboard: a Cloudflare Worker (`src/`), a D1 database (`migrations/`)
and a static frontend without dependencies (`public/`) that copies the look
of `ferrobench-gui`.

```sh
npm install
npm test         # report verification
npm run dev      # local site with a local database
npm run deploy   # needs `npx wrangler login`
```

## Signing keys

Release builds sign reports with the repository secret
`FERROBENCH_SIGNING_KEY` (see `../src/submit.rs`). The matching public key is
in `PUBLIC_KEYS` in `wrangler.jsonc`, under its first 8 hex digits. To
replace a key, change the secret, publish a release and add the new public
key. Remove the old one to stop accepting its reports.

## Moderation

```sh
npx wrangler d1 execute ferrobench --remote --command "UPDATE runs SET hidden = 1 WHERE id = '...'"
```

Hidden runs disappear from the site and cannot be submitted again.

## New workload version

Update `src/reference.json` and the version in `public/index.html`
(`cargo test` checks both). The board then shows only the new version's runs.
