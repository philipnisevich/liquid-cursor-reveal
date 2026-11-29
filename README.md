# liquid cursor reveal

A recreation of the hero effect on [landonorris.com](https://landonorris.com/)
(built by OFF+BRAND): the pointer drives a real GPU fluid simulation, the
fluid's density field is hard-thresholded into a mask, and the mask tears the
base portrait open to reveal a second layer underneath. The fluid dissipates,
so the reveal closes back up.

**Live demo:** served from this repo via GitHub Pages.

## How it works

- three.js WebGL2 app, half-float ping-pong render targets.
- Navier-Stokes solver: BFECC advection, vorticity confinement, divergence,
  Jacobi pressure solve, pressure-gradient subtraction. Pointer movement
  injects velocity and dye into the field.
- The composite shader samples the dye texture and computes
  `mask = step(threshold, dye)`. The fluid's soft blobby field plus the hard
  threshold is what makes the wet liquid edge.
- Inside the mask, the reveal layer's UVs are distorted by the fluid velocity
  for a refraction feel.
- The reveal heals because the dye field decays every frame
  (`densityDissipation`).

Tunables live in `CONFIG` at the top of `main.js`.

## Running

It's a static site. Any static file server works:

```sh
npx serve .
# or
python3 -m http.server
```

Then open the page and move your cursor.

## Files

- `index.html` — page shell + import map
- `main.js` — fluid sim + composite shader
- `three.module.min.js` — not vendored; three.js r160 (MIT) loads from the
  jsdelivr CDN via the import map in `index.html`
- `images.js` — the two layers embedded as base64 data URIs (AI-generated placeholders,
  not assets from the original site)

## Credit

Effect inspired by landonorris.com (site by OFF+BRAND). This is an original
reimplementation written from scratch: no code or assets from the original
site are used. The fluid solver follows the classic GPU "stable fluids"
approach (Jos Stam) as popularized by Pavel Dobryakov's WebGL fluid
simulation.

## License

MIT (see LICENSE). three.js is MIT, copyright its authors.
