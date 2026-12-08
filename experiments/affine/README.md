# Randomized affine fields and native strata

`python experiments/affine/verify.py` recomputes the controlled estimates in Supplementary Tables S7–S8 and Figure S1, and the paired subgroup effects in Table S10. It reads 2,304 scene–field records (48 images per benchmark × 24 fields) and 1,255 eligible native image pairs. The 24 fields span three displacement bands. Controlled intervals cross resampling of scene units and fields within each band. Native intervals hold the subgroup indicators fixed and resample the parent geographic units or pairs. Results use 10,000 draws and native pixel units. An interval is reported for native strata with at least five independent units.

`data/protocol.json` is the original frozen protocol, identified by its SHA-256 in `data/expected.json`. It provides every affine coefficient, the image lists in Table S9, source PNG checksums, the amount of information reserved for the records, and resampling settings. Its relative source paths identify the files hashed when the study was locked. The two compressed CSVs hold the serialized packet hashes, byte counts and errors for the randomized fields, and the scene-level eligibility, strata, and paired residuals for native pairs. The reference ties used to define the native strata were measured on the original images.

To rerun the encoder and the four registrations on source pixels, use the upstream current-image PNG identified in the manifest. For example, after obtaining the FOTBCD test image described in the main README:

```sh
python experiments/affine/replay.py --cohort FOTBCD --scene 310 --image inputs/fotbcd/after/310.png --map near_zero_1
```

Omitting `--map` replays all 24 fields for the selected scene. The runner verifies the source PNG digest and both serialized packet hashes, then compares all four receiver errors with the archived row to 0.001 px. Use the root image-replay dependencies for this command. The numerical verifier requires NumPy only.
