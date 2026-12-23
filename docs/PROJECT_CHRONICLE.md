# Project Chronicle — Maquette (Residential Property Valuation)

> **Last updated:** 2026-12-24 · **Status:** version 2.0.0, with the redesigned page, demo video and new README, in [pull request 1](https://github.com/gautamhardik/residential-property-valuation/pull/1) live since 2026-12-24 as Maquette (`2ce48f8` on `main`) · **Headline result:** holdout median error 8.7%, R² 0.907; unseen ZIPs 10.5% (version 1: 15.8%)
> **Upstream:** https://github.com/gautamhardik/residential-property-valuation, cloned at `1ec607d`

## 0. Briefing (read this first)
- **Name:** the app is called **Maquette**, tagline "Every price, to scale." The repository and the web address keep their old names.
- **Task:** estimate King County, WA sale prices (May 2014 – May 2015) with a range and an explanation, as a web page and API.
- **Where we are:** version 1 was audited and rebuilt as 2.0.0, with a redesigned page: a light full-screen configurator around a 3D scale model of the home. It is merged to `main` and live at https://propertyvaluationbyhardik.vercel.app. That address does not follow new releases by itself (§11).
- **What the system is:** our validation, features, training and two serving stacks (Python, Node) around the XGBoost library; our page and 3D scene on the three.js library.
- **Main strategic fact:** version 1's live model got a different `zip_freq` from the one it was evaluated with, and relied on ZIP price averages that fail in new areas.
- **Next decision (owner):** add the public address to the Vercel project's domains; choose a licence; decide where the 140 MB archive should live.
- **Do not break:** §8 rules 1–3 and 6.

## 1. Project Overview
| Item | Value |
| :--- | :--- |
| Goal | Dated price estimates with honest uncertainty; a demonstration, not an appraisal |
| Success metric | Holdout R² ≥ 0.90, median error ≤ 9%, 90% interval covering 88–93% (`GATES` in `valuation/training.py`) |
| Constraints | Vercel runs Node without Python, so the model is implemented twice |

## 2. Current State & Next Steps
1. **[P1]** Add `propertyvaluationbyhardik.vercel.app` to the Vercel project's domains, so that later releases move it. *Done when:* a new release changes the public site without a manual step.
2. **[P1]** Check the redesigned page on a real phone, in Firefox and Safari, and with a screen reader (§11).
3. **[P1]** Choose a licence and confirm the data may be redistributed.
4. **[P2]** Move the large files in `research/` to a release or Git LFS.
5. **[P2]** More waterfront sales, or a separate waterfront model.

## 3. Methodology — How the System Works Now
| Stage | What it does | Origin | File |
| :--- | :--- | :--- | :--- |
| Contract | Fields, ranges, labels | ours | `shared/schema.json` |
| Validation | Strict types, ranges, cross-field and ZIP checks | ours | `valuation/schema.py`, `node/schema.js` |
| Features | 22 per-home features, no lookups fitted to prices | ours | `valuation/features.py`, `node/scorer.js` |
| Model | Log price, price-weighted, monotonic constraints | XGBoost | `valuation/training.py` |
| Interval | Cross-validated errors by price band; separate waterfront group; wider set when location is filled from the ZIP | ours (split conformal method) | `valuation/training.py` |
| Explanation | TreeSHAP on log price | XGBoost; Node port of its algorithm | `valuation/model.py`, `node/treeshap.js` |
| Serving | FastAPI; Vercel functions | ours | `valuation/server.py`, `api/`, `node/http.js` |
| Page | Full-window 3D model with floating panels: a four-step form (place, size, quality, extras), the price set in large serif type, an explanation drawer, an "About the model" dialog; light paper-coloured studio background with a faint grid | ours (fonts from Google Fonts) | `public/index.html`, `public/styles.css`, `public/app.js` |
| 3D model | Procedural scale model (plinth, framed windows, contour-layer hills, soft table shadow) built from the form; the camera keeps it in the area no panel covers (see `README.md`, "The page"); decoration only, never sent to the API | scene code ours; rendering by three.js r184 (MIT), vendored unmodified | `public/scene.js`, `public/vendor/` |

## 4. Inputs
| Input | Location | Size | Notes |
| :--- | :--- | :--- | :--- |
| Training sales | `data/train.csv.gz` | 16,110 rows | `split` keeps version 1's 80/20 split; one 33-bedroom error is dropped in code |
| Unlabelled homes | `data/test.csv.gz` | 5,404 rows | Used only for fixtures |

## 5. Outputs & Artifacts
| Artifact | Location | Status |
| :--- | :--- | :--- |
| Model, metadata | `models/` (checksums in `metadata.json`) | current, not deployed |
| Evaluation | `reports/evaluation.json` | current |
| Golden cases | `tests/fixtures/golden.json` | current |
| Audit, model card | `docs/AUDIT.md`, `docs/MODEL_CARD.md` | current |
| README figures | `docs/images/`: `demo.webp` (cut from the demo video), `seasons.webp`, `architecture.svg`, `accuracy.svg` (drawn by `docs/make_chart.py`, which `make train` runs) | current; `docs/screenshot.jpg` was removed, nothing used it |
| Demo video | `docs/demo.mp4` (67 s, branded opening and closing, captions, narration, music) | current, second redesign. Voice: synthetic, Chatterbox Turbo by Resemble AI (MIT), stock voice. Music: original, synthesised for this video |
| three.js r184 | `public/vendor/three.module.min.js` (364,998 bytes), `three.core.min.js` (384,222 bytes), `three.LICENSE.txt` | from the npm package `three@0.184.0`, byte-identical (`cmp`); `.gitattributes` marks the folder `-text` |
| Version 1 and imagery research | `research/` | frozen archive |

## 6. Results Ledger
Version 1 rows for the same folds come from a one-off script; the rest from `reports/evaluation.json` at the time.
| ID | What changed | Result | Verdict |
| :--- | :--- | :--- | :--- |
| B0 | Version 1 as evaluated, holdout | RMSE 102,066 · R² 0.923 (published: 103,803 / 0.9205, other library version) | baseline |
| B1 | Version 1 as served, holdout | RMSE 102,613 · R² 0.922 · median error 8.5% | baseline |
| B2 | Version 1 as served, unseen ZIPs | RMSE 163,178 · median error 15.8% | main weakness |
| E1 | No ZIP encoding, log price, constraints | Unseen ZIPs: median error 10.1% | adopted |
| E2 | E1 with deep trees (depth 7), unweighted | Holdout R² 0.917, waterfront bias −329K | rejected: waterfront |
| E3 | Price weights, 22 features, constraints that hold for real edits | Holdout R² 0.907, 8.7%; unseen ZIPs 10.5%; waterfront bias −247K | **2.0.0** |
| U1 | Page redesign with a live 3D home (no model or API change) | 75 Python and 8 Node tests pass, linter clean (local run, 2026-12-23); desktop 1360 px and phone 375 px layouts checked in a browser, no console errors | on `redesign`; replaced by the second redesign |

An earlier entry gave 103,970 and 104,969 for B0 and B1. Those runs kept the 33-bedroom row and used the original loading code.

## 7. Evaluation — What to Trust
- **Unseen ZIPs** is the best guide to new areas. **Later sales** shows the model lags a rising market.
- **Holdout:** version 1 was selected on it, and version 2's results on it were seen during development. Slightly optimistic.
- Waterfront figures rest on 21 holdout homes.

## 8. Rules & Invariants
| # | Rule | Why |
| :--- | :--- | :--- |
| 1 | A feature may depend only on the home being scored | Version 1's skew (`docs/AUDIT.md`, item 1) |
| 2 | After changing model, features or validation: retrain, then `python -m tests.make_golden` | Keeps Python and Node equal |
| 3 | Choose models on `dev` rows only | Version 1 chose on the holdout |
| 4 | No feature that falls as the home grows | Breaks "a larger home never gets a lower estimate" |
| 5 | Test constraints by editing raw inputs, not one matrix column | The column test passed while the promise was broken |
| 6 | No inline scripts, import maps or `style=""` attributes; libraries live in `public/vendor/`, not on a CDN | The content security policy is `default-src 'self'`; styles set from script (`element.style`) are allowed |
| 7 | The form and the estimate must work without the 3D scene | WebGL can be missing; `scene.js` only listens to the form and to two events from `app.js` (`home:change`, `home:estimate`) |

## 9. Dead Ends
| Approach | Result | Rule |
| :--- | :--- | :--- |
| Out-of-fold ZIP target encoding | Still 16% median error on unseen ZIPs | Do not encode ZIP prices |
| Adding sale quarter for seasonality | No change on later sales | One year cannot separate season from trend |
| Gamma or Tweedie loss for waterfront | No improvement | Price weights and shallower trees helped instead |
| Satellite imagery (version 1) | Did not beat tabular data | See `research/reports/` |
| three.js 0.187 and 0.188 from npm | Their `build/` folders have no minified files | Use 0.184.0, the newest with `three.module.min.js`, or add a build step |
| Price panel laid over the 3D model on phones | It covered the home (seen at 375 px) | Under 980 px the panel sits below the canvas; the camera reads the panel's size |
| First redesign: dark navy and purple theme, bright low-poly house, sparks, page laid out as stats, form and result boxes | Owner: looks like a dashboard, the house looks childlike, the background colour is not good | Muted materials and smooth shapes; one centrepiece with floating panels; light neutral background; no toy effects |
| Basement as a solid box under the lawn | Never visible: the lawn and house hide it | Draw it as an outline without depth testing |

## 10. Lessons (strategic)
- Test the path users hit. Version 1's evaluation was sound for a model nobody was served.
- Look at segments before headlines. Holdout R² hid a large waterfront error.
- A second reviewer found faults that the author's own tests were shaped to miss.

## 11. Known Issues & Uncertainties
- **The public address is set by hand.** `propertyvaluationbyhardik.vercel.app` points at the build `propertyvaluationbyhardik-p7tw4kjyk-hahardik` (`2ce48f8`). After a release, move it with `vercel alias set <new build address> propertyvaluationbyhardik.vercel.app`, or fix it for good with §2, item 1. To go back to version 1: the same command with `propertyvaluationbyhardik-jz55fj3rc-hahardik.vercel.app`.
- Redesign, smoothness: 61 frames per second over 2 s in a headless browser at 1360 × 850 on the development PC (2026-12-24). Slower computers and phones are not measured.
- Redesign, not verified: Firefox, Safari, a real phone, and a real screen reader. Reduced motion, no WebGL, window widths from 320 to 2560 px, printing, and the Python server in a browser were checked on 2026-12-24.
- The page now downloads about 750 KB of three.js (about 187 KB with gzip, measured with `gzip -9`).
- "Copy summary" reported "Copy failed" in the test pane, which gave the click no clipboard permission. Not seen with a real click before the redesign; not rechecked.
- Four Vercel projects build this repository on every push. `propertyvaluationbyhardik` is the public one; the other three look like leftovers.
- Waterfront homes are under-predicted.
- The rate limit is per process.
- No licence file; redistribution terms of the data are unconfirmed.
- An empty body gets 422 on Vercel and 400 from the Python service (seen on the preview). Harmless.

## 12. Environment & How to Run
`uv sync`, then `uv run uvicorn valuation.server:app` or `npm run dev`. Checks: `make check`. Training: `make train` (about a minute), `make tune` (several minutes).

On Windows, background processes can be throttled heavily (seen here as 10–20× slower). That is the operating system, not the code.

## 13. Session Log (newest first)
### S-2026-12-24d — GitHub page
- **Changes:** the owner replaced the README's animated preview with the uploaded demo video (`ec78e48`). On GitHub, the repository description, website and topics now describe Maquette (they described the satellite imagery work). The merged branches `maquette`, `redesign` and `version-2` were deleted, and the images in pull requests 1 and 11 now load from `main`.
- **Next:** §2. Dependabot pull requests 2 to 10 are open and not reviewed.

### S-2026-12-24c — Branding: Maquette
- **Intent:** give the app a name and carry the brand through the app, the README and the demo video.
- **Decision (owner):** the name Maquette, chosen from Maquette, Model Home and Eavesight. Web searches found no property app called Maquette; a 2021 video game has the name. No trademark check was made.
- **Brand:** the mark is an M made of two gabled roofs on a plinth with one lit window; green `#1f4d3a`, orange `#e08a3c`; Fraunces for the name.
- **Changes:** on branch `maquette`: `~` `public/index.html` (name, tagline, title, link-preview tags, About text), `public/styles.css`, `public/app.js`, `public/scene.js` (nameplate on the plinth), `public/favicon.svg`, `valuation/server.py` (API title), `node/dev-server.js`, both server tests, `README.md`, `docs/images/seasons.webp`; `+` `public/og.jpg`, `docs/images/banner.webp`.
- **Results:** 16 browser checks pass on the Node server; layouts checked from 320 to 1360 px; 75 Python tests and the 5 Node API tests pass, and `ruff` is clean. `docs/demo.mp4` was recorded again: 66.7 s, 1920 × 1080, 60 fps, 15.9 MB, −16.0 LUFS, peak −1.8 dBFS. It opens and closes on the logo, with two new spoken lines in the same synthetic voice; a transcription matches the script except for one small word. The preview in the README was cut again from it.
- **Problem:** free memory fell to 0.7 GB while three render parts and the voice model ran at once, next to a voice job of another project. Both were stopped. Rule: one render or one voice job at a time.
- **Release:** approved by the owner; merged as `2ce48f8` ([pull request 11](https://github.com/gautamhardik/residential-property-valuation/pull/11)), all 7 CI jobs pass on `main`, and the public address was moved to the new build. The live site passes the 16 browser checks and shows the new name. The first two `vercel alias set` runs hung and changed nothing; the third worked.
- **Next:** §2.

### S-2026-12-24b — Merge to main
- **Intent:** merge pull request 1 and make version 2 public.
- **Results:** merged as `b524b9d`; all 7 CI jobs pass on `main`. The production build answers correctly (page, 3D scene, metadata, README example price, 422 for a bad value, data files not served).
- **Problem:** the public address still served version 1 after the merge, because it had been attached by hand to a build of 2026-08-16.
- **Fix:** with the owner's approval, it was pointed at the new build (`vercel alias set`). The public site then passed the 16 browser checks, returned the README example price, and rejected a bad value with 422.
- **Next:** §2, item 1. The merge also led Dependabot to open pull requests 2 to 10; none reviewed.

### S-2026-12-24 — Final audit and new README
- **Intent:** one last complete audit, then a clear and attractive README.
- **Audit:** all suites, linters and the lock file; a second reviewer read the redesign; browser tests of extreme homes, seven window sizes, reduced motion and no WebGL; Docker image built and the page tested inside it.
- **Found and fixed (12):** invalid number fields did not turn red; "Estimate price" was cut off in narrow panels; no visible focus on the 3D model, which could also be focused without WebGL; the price was not announced to screen readers; error messages might not be; shaders were recompiled on every edit; the form could be focused behind the explanation, and Escape did not close it; grey text was below 4.5:1 contrast in places; an edit while an answer was arriving could show a false error; printing cut off the result; the static drawing sat behind the explanation when there was no WebGL; a local tool folder was named in this file.
- **Changes:** `~` `public/app.js`, `public/scene.js`, `public/index.html`, `public/styles.css`, `README.md` (rewritten), `Makefile`; `+` `docs/images/`, `docs/make_chart.py`; `-` `docs/screenshot.jpg`.
- **Results:** 75 Python and 8 Node tests pass; `ruff` clean; 16 browser checks pass on the Node server and on the container, no page errors. README links checked; it was rendered in an approximation of GitHub's light and dark layouts, not on GitHub.
- **Notes:** the README's CI badge shows `main`, which reads "failing" until version 2 is merged. The live link opens version 1 until then. The demo video was recorded before these fixes; the visible differences are slightly darker grey text and button spacing.
- **Commit:** all of the redesign work, the video and this README were committed on `redesign` and pushed (`a064ece`). The first push was cut off by a connection reset; it worked over HTTP/1.1.
- **Preview:** on the Vercel build of `a064ece` the 16 browser checks pass with no page errors, the README example returns the same price, and source, model and video files are not served. GitHub renders the README with all its images.
- **Pull request:** `version-2` was fast-forwarded to `redesign`; the title and description of pull request 1 now cover the page as well.
- **Next:** §2.

### S-2026-12-23e — Narration and music for the demo video
- **Intent:** add subtle background music and a human-sounding narration.
- **Changes:** `~` `docs/demo.mp4` (sound added; the picture stream was copied, not re-encoded).
- **Method:** six lines voiced on this computer with Chatterbox Turbo (`chatterbox-tts` 0.1.7), three takes each; the stock voice, not a copy of a real person's recording supplied by us. The library marks its audio with an inaudible watermark. Music: a soft piano and pad piece in D major, written and synthesised in Python for this video. Scripts are in a temporary folder, not in the repository.
- **Results:** 61.2 s, 13.7 MB, H.264 and AAC stereo; −16.1 LUFS, peak −1.9 dBFS; music about 12 dB below the voice while it speaks (measured). A transcription of the finished file matches the script except for one small word. The owner listened to it and approved the sound (2026-12-24).
- **Next:** §2. Nothing is committed.

### S-2026-12-23d — Demo video
- **Intent:** record a demo video of the redesigned app.
- **Changes:** `~` `public/styles.css`: empty error labels are hidden, because they pushed a field about 6 px out of line after an edit.
- **Method:** a script drives a separate headless Chromium against the local dev server, steps the page clock frame by frame and pipes the frames to ffmpeg. The cursor and captions are added for the recording and are not part of the app. The script is in a temporary folder, not in the repository.
- **Results:** `docs/demo.mp4`, 61.2 s, 1920 × 1080, 60 fps, H.264, 12.1 MB, no sound (`ffprobe`). No page errors during the recording; frames checked every 4 s and no frozen parts except the still accuracy dialog. Prices shown come from the running app. Not linked from `README.md`.
- **Next:** §2. Nothing is committed. The video was not played back in a media player.

### S-2026-12-23c — Second redesign after owner feedback
- **Intent:** the owner found the first redesign dashboard-like, the house childlike and the background colour poor.
- **Changes:** `~` `public/scene.js` (scale-model style, panel-aware camera), `public/index.html`, `public/styles.css`, `public/app.js` (steps, explanation drawer, about dialog), `README.md`, `docs/screenshot.jpg`. `+` a local preview settings file in the parent folder, outside the repository, to start the dev server on port 3000.
- **Results:** Node API tests 5 of 5 and `tests/test_server.py` 16 of 16 pass; the full suites were not rerun (only files in `public/` changed since the last full run). Browser, with animations switched off for the captures: 1360, 885 and 375 px layouts render, estimates work, no console errors, no sideways scroll on the phone size. Chart colours `#2a8a6a` and `#cf5f30`: no failed checks on the light surface, one colour-blind warning that the labelled groups and signed values cover.
- **Problems:** at 885 px the explanation and the form together squeezed the model and clipped the price; the explanation now takes the form's place under 1180 px and the price scales to its column. See §11 for what could not be seen.
- **Next:** owner looks at it in a visible window; then §2. Nothing is committed. The dev server is left running at the owner's request.

### S-2026-12-23b — Page redesign with a live 3D home
- **Intent:** redesign the page with animation, effects and 3D, using three.js.
- **Changes:** `+` `public/scene.js`, `public/vendor/` (three.js r184 and its licence); `~` `public/index.html`, `public/styles.css`, `public/app.js`, `node/dev-server.js` (serves sub-folders of `public/`), `valuation/server.py` (JavaScript content type, gzip), `node/api.test.js`, `tests/test_server.py`, `.gitattributes`, `README.md`, `docs/screenshot.jpg`.
- **Borrowed:** three.js r184, downloaded from npm (`three@0.184.0`) and copied unchanged. Everything else in `public/` is this project's.
- **Results:** 75 Python and 8 Node tests pass; `ruff check` and `ruff format --check` clean (local). In a browser on the Node dev server, which sends the production security headers: page and 3D model render, no console errors, no sideways scroll at 375 px; steppers, sliders, switch, examples, validation errors, drag-to-turn and the estimate all work. Chart colours `#18a89a` and `#e86c35` pass a colour-blind separation check on the dark surface.
- **Problems:** the price panel covered the model on phones, and the basement could not be seen (§9). The browser pane's screenshots were cropped for a while; reopening the pane fixed it.
- **Decisions:** vendor three.js instead of a CDN (rule 6); write a small drag-to-turn control instead of the library's add-on, which needs an import map; keep the scene separate from the form logic (rule 7).
- **Later the same day:** app started with the Node dev server on port 3000; page, 3D model and an estimate work there, no console errors, 60 frames per second (§11).
- **Next:** §2. Nothing is committed or pushed.

### S-2026-12-23 — Audit and rebuild as 2.0.0
- **Intent:** clone, audit, fix everything found, repeat until clean.
- **Changes:** `+` `valuation/`, `node/`, `shared/`, `data/`, `models/`, `tests/`, `public/app.js`, `public/styles.css`, `pyproject.toml`, `uv.lock`, docs; `~` `api/`, `public/index.html`, `Dockerfile`, `vercel.json`, CI, `Makefile`, `README.md`; original tree moved to `research/`; `-` old app, its tests and scripts that depended on it.
- **Results:** 75 Python and 8 Node tests pass. Container and page checked by hand. Scoring takes about 13 ms per home in Node.
- **Final check:** the files git would commit (without `research/`) were exported to an empty folder; all 83 tests and the linter pass there. `docs/screenshot.jpg` was then current with the final page.
- **Review loop:** a second, independent review found ten further defects in the rebuild, including rules 4 and 5 above and example coordinates that stayed in the form. Nine were fixed; the tenth only affects the order of errors for unknown numeric field names.
- **Decisions:** keep both serving stacks; drop ZIP prices as a feature; accept about 0.2 points of median error for the size guarantee.
- **Pull request:** commit `44da2be` pushed to `version-2`; pull request 1 opened. All 7 CI jobs passed (Python 3.11 and 3.13 on Linux and Windows, Node 20 and 24, Docker).
- **Preview:** API, error codes, security headers and page checked on the `propertyvaluationbyhardik` preview; prices match local ones; source and data files are not served. Requests took 0.5–0.8 s from India.
- **Next:** §2.

## 14. Glossary
| Term | Meaning |
| :--- | :--- |
| Skew | A model receiving different inputs live from those it was tested on |
| Coverage | The share of true prices that fall inside the stated range |
| Unseen ZIPs | Cross-validation in which whole ZIP codes are held out |
