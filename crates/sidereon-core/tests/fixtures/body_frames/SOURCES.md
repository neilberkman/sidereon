# Body-Frame Test Fixtures and Provenance

All kernels referenced here come from NASA/JPL's Navigation and Ancillary
Information Facility (NAIF) public generic kernel archive
(`https://naif.jpl.nasa.gov/pub/naif/generic_kernels/`).

## NAIF Terms of Use

Per NAIF's published SPICE rules (`https://naif.jpl.nasa.gov/naif/rules.html`,
JPL Clearance CL#05-2438):

- Unmodified NAIF kernels may be downloaded and redistributed freely, including
  for commercial use, with no fees or licensing required.
- Modified or excerpted kernels must use a distinct file name and replace the
  original producer attribution with the entity that created the excerpt, while
  acknowledging NAIF/JPL as the source of the underlying data.
- Kernels are provided "as-is" by Caltech/JPL under NASA contract without
  warranty.

## Upstream Source Kernels (Full Files — Not Committed When Large)

| Kernel | Source URL | Creation Date | SHA-256 | Committed? |
| --- | --- | --- | --- | --- |
| `pck00011.tpc` | `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc` | 2022-12-27 | `3dff7b1dbeceaa01f25467767d3fa25816051c85d162d1edf04acb310ee28bb1` | Excerpted (`pck00011_excerpt.tpc`) |

## Committed Excerpts and Reference Vectors

| File | Derived From | SHA-256 | Generator |
| --- | --- | --- | --- |
| `pck00011_excerpt.tpc` | `pck00011.tpc` (8 bodies + barycenter phase tables for systems 1, 3, 4, 5) | `5dd28a0bae96b9894acf13b46bbcdbc47f7435a4a096de8b8333d8365b4f53f3` | `fixtures-generators/generate_body_frames_iau.py` |
| `iau_pck00011_cspice.json` | CSPICE N0067 `tisbod`/`xf2rav`/`bodeul` on `pck00011.tpc` (`-O2 -ffp-contract=off -fno-fast-math`, `libm 0.2.16`) | `e2f0bbc1407e4812faddc543a5102aa400eb0c8ca393f767e22320969564a769` | `fixtures-generators/generate_body_frames_iau.py` |
