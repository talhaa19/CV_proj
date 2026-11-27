# Gate 0 — acquisition and provenance
Status: NOT VERIFIED. Confirm assigned papers and course AI-use policy before model implementation.
1. Record dataset release, terms, citation, access method, estimated bytes, checksum if published, label mapping and modality order.
2. Record candidate checkpoint source, exact revision, license, architecture, preprocessing, training patient membership and overlap evidence.
3. Establish patient-grouped train/validation/test split and freeze manifest before training; uncertain overlap blocks independent benchmark claims.
4. Acquire a small real paired image/mask pilot from authorized source; verify NIfTI dimensions, affine, spacing, finite intensities and labels. Keep raw data immutable.
5. Record hardware and storage; benchmark one volume before full acquisition/training. Do not use synthetic fixtures as research evidence.
6. Return acquisition report, manifest, hashes, actual test logs, blockers and next recommended gate. No frontend.
