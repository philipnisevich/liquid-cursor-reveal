# liquid cursor reveal

A recreation of the hero effect on [landonorris.com](https://landonorris.com/)
(built by OFF+BRAND): the pointer drives a real GPU fluid simulation, the
fluid's density field is thresholded into a mask, and the mask tears the
base portrait open to reveal a second layer underneath. The fluid dissipates,
so the reveal closes back up.

Motion and edge tuning follow [noth.in](https://www.noth.in/): no vorticity
confinement, a thin brush, slow dissipation, and a clean smoothstep mask with
no artificial edge noise. The torn-liquid edge comes from the fluid itself.

**Live demo:** https://philipnisevich.github.io/liquid-cursor-reveal/

## How it works

- three.js WebGL2 app, half-float ping-pong render targets.
- Navier-Stokes solver: semi-Lagrangian advection, divergence, Jacobi
  pressure solve, pressure-gradient subtraction. Vorticity confinement is
  off (`curl: 0`), so the flow stays calm instead of swirling. Pointer
  movement injects velocity and dye into the field.
- The composite shader amplifies the dye (`revealSize`) and cuts it with a
  near-hard `smoothstep`. The ragged liquid edge is the fluid's own
  silhouette; there is no noise in the mask.
- The reveal heals slowly because the dye field decays every frame
  (`densityDissipation: 0.988`), so a stroke lingers like a puddle.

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

Effect inspired by landonorris.com (site by OFF+BRAND), with motion tuning
inspired by noth.in. This is an original reimplementation written from
scratch: no code or assets from either site are used. The fluid solver
follows the classic GPU "stable fluids" approach (Jos Stam) as popularized
by Pavel Dobryakov's WebGL fluid simulation.

## License

MIT (see LICENSE). three.js is MIT, copyright its authors.
