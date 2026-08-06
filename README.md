# Form / Preference

A detachable rhinoplasty outcome tournament for anonymous pairwise preference voting. The demo is a React/Vite application backed by local fictional fixtures and browser persistence; the tournament core is framework-agnostic TypeScript designed to move into the main hackathon repository later.

## Run locally

```powershell
npm install
npm run dev
```

Validation:

```powershell
npm test
npm run build
```

## Integration boundary

The other application remains authoritative for surgeons, cases, and image storage. This module consumes only the small external `Surgeon` and `SurgeryCase` contracts, then adapts them behind `SurgeonCaseProvider`.

Replace two adapters during the final merge:

1. Replace the local `SurgeonCaseProvider` with an adapter over the host application's data.
2. Replace the browser repository with production tournament persistence.

Matchmaking, Elo ratings, surgeon-score aggregation, the voting UI, and the reusable `SurgeonCommunityScore` component stay unchanged.

See [the integration spec](./docs/TOURNAMENT_INTEGRATION_SPEC.md) and [adapter merge guide](./docs/ADAPTER_MERGE_GUIDE.md) for the exact contracts and endpoint plan.

## Demo-data note

The images under `public/fixtures` are generated fictional portraits used only to exercise the tournament. The separate scraper and downloaded rhinoplasty dataset are not imported, modified, or published by this demo.

## Safety language

The public score is an aesthetic-preference signal. It is not medical advice and must never be described as a measure of clinical quality, safety, complication risk, or suitability for a procedure.
