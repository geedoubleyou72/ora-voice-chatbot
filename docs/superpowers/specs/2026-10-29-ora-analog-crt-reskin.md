# ORA Visual Reskin — Analog Instrument (Approach B)

Date: 2026-10-29
Approved by: Grant
Direction: Full reskin — war-worn chassis + CRT phosphor centerpiece + glass overlays

## Goals
- Replace Point Saturn as default stage with a **CRT tube face / phosphor sphere**
- Full UI reskin: every pane and control feels bolted, dialed, weathered (survived a war)
- Keep **human warmth**: amber phosphor glow, soft persistence — not cold neon
- Glass overlays on top of metal grit so transcripts/settings stay readable

## Non-goals
- No 3D engine rewrite; stay canvas 2D like existing orb forms
- Do not break Tune appearance API (forms registry, color/level knobs still work)
- Do not remove Saturn/Orb/Singularity — keep them selectable; CRT becomes default

## Stage — CRT tube (`static/orb/crt.js`)
- Oval phosphor sphere in dark glass bezel; vignette; faint scanlines
- Idle: soft amber-green phosphor hum + slow drift
- Listening: bloom toward mic; gentle surface ripple
- Thinking: soft horizontal sweep / noise grain
- Speaking: voice-reactive scope-like glow bands under glass; phosphor persistence
- Modes: at least `sync` / `scope` (voice bands)
- Colors: bg, phosphor, glow, bezel, scan (Tune-editable)
- Register in stage form picker; set appearance default form to `crt` in settings when shipping

## Shell & chrome
- Surfaces: soot black / oxidized metal textures via CSS gradients + noise overlays (no huge image deps if avoidable; SVG/CSS noise OK)
- Rivets, corner wear, scratched paint on topbar, transport, dock frames
- Glass overlays: translucent warm-smoky panels over grit for transcript, dock, cards
- Controls: recessed bezels, brass/oxidized edges; buttons feel mechanical
- Transport: tape-deck strip; VU-style meters if existing meter hooks allow; Listen/Stop look physical
- Accent: aged amber phosphor + dull brass

## Tokens (`static/css/tokens.css` + runtime Appearance)
- Palette: soot, brass, amber phosphor, dull olive scars
- Glass tint: warm-smoky over metal
- Labels: stamped/stencil feel (letter-spacing, small-caps where appropriate); keep Inter Tight / Plex for readability
- Motion: persistence + slight jitter; avoid snappy spring bounce on chrome

## Files likely touched
- `static/orb/crt.js` (new)
- `static/orb/stage.js` — register form
- `static/js/stage.js` / appearance wiring
- `static/css/tokens.css`, `shell.css`, `talk.css`, `dock.css`, `panes.css`, `base.css`
- `settings.json` `_appearance` default form → crt + weathered palette
- Optional: `design/docs` note

## Success
- Open ORA UI: CRT centerpiece reacts to listen/think/speak
- Chrome looks war-worn with glass overlays; all panes match language
- Saturn still available in Appearance
- No console errors; Listen/Send still work

## Out of scope this pass
- Silence-when-not-needed behavior (separate pending task)
- New fonts download (use existing stack with CSS styling)
