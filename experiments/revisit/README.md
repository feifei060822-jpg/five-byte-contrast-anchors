# Short-revisit optical co-registration

The receiver estimates a sampling map from a current RGB tile into an earlier optical acquisition. Each 512 × 512 tile gets a 589-byte application frame (0.018 bits per native pixel). This experiment uses real pairs from two separately selected cohorts. It evaluates native tie agreement and the effect of applying two known shallow affine fields to the **actual earlier acquisition**. The main repository's same-acquisition controls form a separate experiment.

| Cohort | Selected windows | Windows with ≥8 full-resolution reference ties | Independent groups contributing to native geometry | Anchor minus identical-frame control, native residual in pixels (95% interval) |
|---|---:|---:|---:|---:|
| Maxar Open Data regions | 17 from 5 catalog events | 9 | 3 events | −0.180 [−0.573, +0.029] |
| Sentinel-2A | 9 from 9 sites | 9 | 9 sites | −0.074 [−0.162, +0.005] |

The Maxar acquisitions were 3–19 days apart. The event names identify catalog regions. Some selected acquisitions precede the named disaster. The Sentinel-2A pairs share the relative orbit and grid, with observed gaps of 10 or 20 days. The Maxar angle is the provider's tile off-nadir angle. The Sentinel-2A angle is the maximum of the three granule-mean visible-band viewing zeniths.

## Verify the submitted results offline

Run the commands from the **repository root**. The aggregate verification uses Python and NumPy; the study used NumPy 2.1.3.

~~~sh
python experiments/revisit/verify.py
python experiments/revisit/verify.py --json-out outputs/revisit_summary.json
~~~

The program reads all 546 scene–condition–method rows, checks byte counts and shared-frame digests, recomputes the event/site means and reconstructs the percentile intervals using 10,000 paired resamples with seed 30871. For each window, the two injected fields are averaged first. Windows are averaged within event or site, then each contributing event or site receives equal weight. The program checks all seven receiver means and the six paired anchor-minus-comparator differences for all three endpoints against the stored values. Use `--cohort maxar` or `--cohort sentinel2a` for one cohort.

| Endpoint | Calculation and support |
|---|---|
| `native` | Mean distance between the estimated archive sample and a full-resolution reference match on the released date pair. Requires at least eight reciprocal, geometrically filtered ties in that window. |
| `injected` | Apply field 3 or 4 to the actual earlier image and carry its native reference ties through the same affine. The residual is measured against these transformed tie endpoints. Uses exactly the eligible native windows. |
| `response` | Compare the injected estimate with the same method's own native estimate transformed by the injection, on a 10 × 10 interior grid. All 17 Maxar windows and all 9 Sentinel-2A windows contribute. This measures equivariance in image coordinates. |

All distances are in native-grid pixels. Negative paired differences favor the anchor receiver. In the Maxar injected tie comparison the same-frame difference was **+0.125 px** [ +0.050, +0.256 ]. The native estimate and the response to an additional warp answer different questions.

## Retrieve the measured source windows

Use the root requirements for the receiver. Rasterio and certifi support remote Cloud Optimized GeoTIFF window reads. The fetcher was tested with Rasterio 1.5.2.

~~~sh
python -m pip install -r requirements.txt
python -m pip install rasterio==1.5.2 certifi
python experiments/revisit/fetch_windows.py --cohort maxar --scene Earthquake-Myanmar-March-2025_10240_15360 --data-root inputs/revisit
python experiments/revisit/fetch_windows.py --cohort sentinel2a --scene Davis --data-root inputs/revisit
~~~

Replace the scene selection with `--all` to fetch a complete cohort. `--check-only` in place of `--data-root inputs/revisit` verifies the remote pixels in memory. The program reads the exact cataloged visual asset, checks its CRS, grid and window support, and computes SHA-256 over the row-major RGB bytes. Sentinel-2A additionally checks the 20 m scene-class window. The original PNG-file digest is supplied for byte-identical encoders. The raw RGB digest permits independent verification across PNG libraries.

The Maxar Open Data Program provides the visual assets under CC BY-NC 4.0. Attribute the Maxar Open Data Program and consult the provider's terms when using or distributing the imagery. Sentinel-2A visual inputs are Copernicus Sentinel data (2024) provided via the Earth Search Level-2A collection. Derived imagery should carry the applicable Copernicus attribution. This directory distributes the authors' numeric measurements, code and source locators. The providers supply the imagery separately under their respective terms. [Maxar data and license](https://registry.opendata.aws/maxar-open-data/) · [Copernicus Sentinel data licence](https://cds.climate.copernicus.eu/licences/ec-sentinel) · [Earth Search collection documentation](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md)

## Recompute the geometry from pixels

~~~sh
python experiments/revisit/replay.py --cohort sentinel2a --scene Davis --data-root inputs/revisit --mode recorded-maps
python experiments/revisit/replay.py --cohort sentinel2a --scene Davis --data-root inputs/revisit --mode fit --json-out outputs/davis_fit.json
~~~

Both modes re-encode the two application frames with the published encoder and contrast bank, verify both serialized frame hashes and extract the independent full-resolution ties from the original RGB pair. `recorded-maps` reconstructs every measured sampling map from its saved translation and 3 × 2 affine coefficient array and verifies the resulting two pixel endpoints. This mode checks the published geometric measurements at the exact delivered maps.

`fit` reruns every receiver, including preview candidates, candidate selection and gated L-BFGS-B refinement, and reports differences from the saved run. Small numerical changes in a gradient-ECC candidate can affect a discrete choice or refinement gate. The report identifies endpoint discrepancies greater than the specified tolerance and every gate change. `--strict-fit` makes such differences an error. With `--all`, the report also recomputes all three paired same-frame contrasts and their cluster intervals alongside the submitted estimates. `--csv-out` saves all newly measured rows, and `--json-out` saves diagnostics. Use a fresh output path. Exact matching of serialized packets uses the pinned Pillow and OpenCV stack and libwebp 1.6.0. The comparisons in the paper use the frozen ledger.

## Evidence and selection

Each subdirectory of `evidence/` corresponds to one cohort.

| File | Contents |
|---|---|
| `windows.json` | Selected catalog events or sites, old/new product IDs and asset URLs, grid transform and CRS, dates, angles, cloud metadata, half-open pixel window at (x, y) of size 512, validity fractions, pixel and PNG hashes, number of reference ties and geometry eligibility. |
| `screening.csv` | Status of all 55 Maxar registry entries (54 natural-disaster catalog entries and one out-of-scope industrial event) or all 16 prespecified Sentinel-2A centers. Maxar reports the original and expanded metadata screens, followed by strict per-tile checks. Sentinel-2A reports date-pair counts and rejection reasons. |
| `cases.csv` | One row per window, field (0, 3 or 4) and receiver. Includes both geometric endpoints, tie count, packet bytes and hash, anchor count, refinement-call indicator for the anchor method, translation and affine coefficients. Empty tie residuals retain the scene's response measurement. |
| `event_means.csv` | Group-level method means and number of eligible windows for each endpoint. |
| `expected.json` | Published pooled estimates, paired intervals, coverage, byte summaries and the case-ledger digest with LF line endings. |

`protocols/` contains the original local selection locks. The original and expanded Maxar searches were fixed separately. The 19° threshold in the expanded search applies to a representative acquisition tile. Both actual selected tiles must meet 15° off-nadir and 5% cloud limits. The two cohorts use the same frozen bank, budget and affine fields. The historical lock's field labels 0, 3 and 4 map to `CONDITIONS` in the repository's `benchmark_geometry.py`.
