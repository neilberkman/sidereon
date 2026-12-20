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
| `moon_pa_de440_200625.bpc` | `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/moon_pa_de440_200625.bpc` | 2021-06-25 | `60cd55aa401ea2ea97360636f567554bfe4e37bb829f901b4460a455dfaf783f` | Excerpted (`moon_pa_de440_excerpt.bpc`; full file ~12 MB not committed) |
| `moon_pa_de421_1900-2050.bpc` | `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/moon_pa_de421_1900-2050.bpc` | 2008-03-17 | `656f90616403d75a75f0cd6c8830fc5b44f8cb4facb5ccb8915e752b397520cf` | Excerpted (`moon_pa_de421_excerpt.bpc`; full file ~1.7 MB not committed) |
| `moon_080317.tf` | `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/fk/satellites/moon_080317.tf` | 2008-03-21 | `78732477b96f9863e7b0d65bcee3c22b8707ca5ed0db56d1173319cb2e8c7993` | Named reference (DE421 PA/ME Euler angles embedded in `moon.rs`) |
| `moon_de440_250416.tf` | `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/fk/satellites/moon_de440_250416.tf` | 2025-04-16 | `a47c71e9c9f33796bdafb2c9d69a7ee447b6016ecad80f71cd6f3e479f9cf768` | Named reference (DE440 PA/ME Euler angles embedded in `moon.rs`) |
| `earth_latest_high_prec.bpc` | `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/earth_latest_high_prec.bpc` | 2026-12-18 | `279c1c67656c43f8d9cbf79f7a14798ed29983f0d00e2e922be2fe5501bb10f7` | Excerpted (`earth_itrf93_excerpt.bpc`; full file ~5 MB not committed) |
| `de440s.bsp` | `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp` | 2020-06-25 | `c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2` | Excerpted (`moon_mars_de440s_excerpt.bsp`; full file ~31 MB not committed) |

## Committed Excerpts and Reference Vectors

| File | Derived From | SHA-256 | Generator |
| --- | --- | --- | --- |
| `pck00011_excerpt.tpc` | `pck00011.tpc` (8 bodies + barycenter phase tables for systems 1, 3, 4, 5) | `5dd28a0bae96b9894acf13b46bbcdbc47f7435a4a096de8b8333d8365b4f53f3` | `fixtures-generators/generate_body_frames_iau.py` |
| `iau_pck00011_cspice.json` | CSPICE N0067 `tisbod`/`xf2rav`/`bodeul` on `pck00011.tpc` (`-O2 -ffp-contract=off -fno-fast-math`, `libm 0.2.16`) | `e2f0bbc1407e4812faddc543a5102aa400eb0c8ca393f767e22320969564a769` | `fixtures-generators/generate_body_frames_iau.py` |
| `moon_pa_de440_excerpt.bpc` | `moon_pa_de440_200625.bpc` (verbatim Type 2 records covering 2022-09-30, 2023-10..2024-02, and the segment-0/1 boundary at ET 13447252800) | `686eb45adc4f0a3b7b9b5db7d64bdb3bb5f4d3b30c7572f6a6719128135500f7` | `fixtures-generators/generate_body_frames_pck.py` |
| `earth_itrf93_excerpt.bpc` | `earth_latest_high_prec.bpc` (verbatim Type 2 records in `ECLIPJ2000` around ET 755000000.5) | `617c1d74e27ef784c01d937082017a0d55363da450e91a6e641b2ae94a2a011e` | `fixtures-generators/generate_body_frames_pck.py` |
| `synthetic_type3.bpc` | Synthetic Type 3 PCK written by CSPICE `pck03b`/`pck03a`/`pck03e` | `f40efadff350f5ddfee3e66f33952d92aa710a5e5b39bc12138f40b7f46b767a` | `fixtures-generators/generate_body_frames_pck.py` |
| `synthetic_type20.bpc` | Synthetic Type 20 PCK written by CSPICE `pckw20` | `945a357509ee768f28e2beb493215cf2094bca0bf0d9639e266579a3071f8553` | `fixtures-generators/generate_body_frames_pck.py` |
| `pck_binary_cspice.json` | CSPICE N0067 `sxform`/`pckmat`/`xf2rav` on full `moon_pa_de440_200625.bpc`, `moon_de440_250416.tf`, `earth_latest_high_prec.bpc`, and synthetic Type 3/20 kernels | `566c8f70f4404deebc3aa0ceb43a4e29356683e62bd46ada2175fd881a5e6a9e` | `fixtures-generators/generate_body_frames_cspice.sh` (`generate_body_frames_pck.py`) |
| `moon_pa_de421_excerpt.bpc` | `moon_pa_de421_1900-2050.bpc` (verbatim Type 2 records around ET 717768000 and ET 755000000.5) | `f80e14042101b8fabd40d3e5e9a540e604ff86d4f6b5e7e9b244967a0cb5dc57` | `fixtures-generators/generate_body_frames_moon.py` |
| `moon_pa_me_cspice.json` | CSPICE N0067 `pxform`/`sxform`/`xf2rav` on full DE421 and DE440 lunar PCK and FK kernels | `02577dac469ca5308ba75f239e485cd2ce620fc385adf0ac5ea8db2aabb60290` | `fixtures-generators/generate_body_frames_moon.py` |
| `moon_mars_de440s_excerpt.bsp` | `de440s.bsp` (verbatim Type 2 records for bodies 3, 4, 10, 301, 399 covering ET 754800000..755200000) | `e403b11cb2c2cd30fddee99ee614474d108c6d78d7a962bab3cb6e3d403c0421` | `fixtures-generators/generate_body_frames_surface.py` |
| `surface_cspice.json` | CSPICE N0067 `latrec`/`reclat`/`srfrec`/`pgrrec`/`recpgr`/`nearpt`/`surfnm`/`surfpt`/`edpnt`/`subpnt`/`ilumin`/`azlcpo` on full `de440s.bsp`, `pck00011.tpc`, `moon_pa_de440_200625.bpc`, and `moon_de440_250416.tf`, plus 50-digit `mpmath` triaxial planetographic references | `a1b40f391317034bd1b1b919a367dac8b407add70eba515afc09991bfce77c4c` | `fixtures-generators/generate_body_frames_cspice.sh` (`generate_body_frames_surface.py`) |
