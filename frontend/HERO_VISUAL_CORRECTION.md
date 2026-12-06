# Focused hero correction — 2026-12-02

> Superseded on 2026-12-06: the slice-stack hero described here was replaced
> by a brain surface reconstructed from the patient's MRI. See
> `BRAIN_SURFACE_MESH.md`. This record is kept as history.

The surrounding landing typography, brand, palette, content and layout are preserved. Changes are scoped to the hero renderer, its minimal controls, presentation textures, static fallback and verification tools. Backend, workstations, models, training and original medical files are unchanged.

## Direction and visual iteration

The kit's original `hero-volume.png`, README, CODEX_PROMPT and native WebGL implementation were inspected. The artwork establishes thin glass sheets, emerald edges, green reflections, open gaps and a restrained shadow. It remains conceptual artwork and is not displayed as patient evidence.

Five iterations were captured in `artifacts/hero-correction/iteration-*.png`. The first still looked like an opaque disc stack. Subsequent iterations lowered the view angle, widened the supporting sheets, reduced the number of displayed representative slices from seven to five, adjusted transparency and intensity transfer, refined edge highlights and increased separation. The final views are `chrome-{1920,1440,1280,390}.png`, with independent maximum-separation/zoom captures.

## Medical data and presentation styling

`tools/export_hero_textures.py` verifies the same original MRI and prediction hashes as the existing medical provenance. It reads the authorized frozen-validation BRATS_004 pair without changing either file. The displayed axial voxel indices are 85, 88, 94, 100 and 103. The other two source textures remain available, but are not displayed in this composition.

All sheets share one native field-of-view crop and retain physical in-plane proportions. The 1024×1024 RGBA files use bilinear display interpolation from native voxels; they do not increase medical resolution or invent anatomical detail. No sharpening, generative imagery, inferred tumor shapes, resampling of the original masks or inference is used. Their separate `public/visual-kit/real/hero/provenance.json` records source hashes, indices, crop, interpolation and output hashes. Existing measured PNGs and their manifest remain unchanged.

The renderer uses a decorative sage intensity transfer and optical-density transparency. Genuine predicted-region colors retain their exact source support, with color saturation used for visual distinction. Glass, lighting, soft shadow and exploded spacing are explicitly identified as artistic presentation in the visible caption. The displayed spacing is neither physical scale nor proportional slice distance. Original grayscale and measured views remain available elsewhere unchanged.

## Rendering and motion

- Zero-thickness rounded glass sheets; MRI and glass are composited in a single fragment pass so no coplanar geometry can fight for depth.
- Correct premultiplied-alpha upload, premultiplied mipmaps, trilinear minification, linear magnification and capped anisotropic filtering. Low-intensity edges fade into the sheet rather than becoming black outlines.
- Parallel nonintersecting sheets render back-to-front. Supporting edges use restrained emerald/white reflections and a soft floor shadow.
- Orthographic framing is fitted to the entire allowed separation, tilt, yaw and zoom envelope. Changing separation does not move the camera.
- Initial 1.65-second eased separation; approximately 20-second yaw oscillation with a 4.3-degree amplitude, without spinning or translation. Manual yaw and pitch are constrained. Input pauses idle motion for five seconds, then blends it back over 2.2 seconds.
- Rendering is limited to approximately 30 fps, with DPR capped at two and suspension offscreen/in hidden documents. Resources, observers and listeners are released on unmount.
- Reduced-motion and unavailable-WebGL modes retain a genuine screenshot fallback; context restoration recreates the renderer.

## Verification

Installed Chrome 158.0.8127.37 was opened in a visible window. The live website was captured at CSS widths 1920, 1440 and 1280, plus 390 mobile, using a 2× render buffer and CSS-size screenshots. Default and maximum-separation/zoom screenshots were visually inspected. All corners remain inside the canvas at the tested extremes. The original headline, navigation and surrounding layout remain intact.

`tools/verify-hero.mjs` reproduces the Chrome captures, asserts framing and page overflow, records browser/HTTP errors and refreshes the genuine static fallback. Evidence is in `artifacts/hero-correction/chrome-verification.json`. SwiftShader was used for verification, so no hardware-GPU performance claim is made.

Strict type checking, ESLint, 13 unit regressions and the production build pass. Four focused browser scenarios pass: opening/idle/input/framing; drag/keyboard/separation/reset/reveal; context loss/restoration; and missing-WebGL/reduced-motion/actual CPU anatomy fallback. Existing full-workflow verification is preserved in `FRONTEND_VERIFICATION.md`; no additional research experiment or model evaluation is claimed for this presentation-only correction.

The final lazy hero bundle is approximately 10.77 kB (4.87 kB gzip). Existing lazy medical-library size advisories remain unchanged.
