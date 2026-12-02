# Literature and tools

Reading list to start from. For each entry, write 3 lines: what it does, what we take from it, its limits.
Verify each reference (authors, year, venue) before citing it in the README.

## Nowcasting
- [ ] **pysteps** (Pulkkinen et al., 2019, GMD): open-source radar nowcasting library: optical flow, extrapolation, STEPS ensembles.
- [ ] **U-Net for precipitation nowcasting** (Agrawal et al., 2019, Google, "Machine Learning for Precipitation Nowcasting from Radar Images").
- [ ] **ConvLSTM** (Shi et al., 2015, NeurIPS): the original deep-learning nowcasting architecture.
- [ ] **DGMR** (Ravuri et al., 2021, Nature): generative nowcasting; why MSE losses give blurry forecasts.
- [ ] **MetNet / MetNet-2** (Sønderby et al., 2020; Espeholt et al., 2022): satellite + radar inputs, probabilistic outputs.
- [ ] Satellite IR nowcasting / convective initiation from SEVIRI: e.g. NWC SAF RDT-CW product documentation.

## Cloud detection
- [ ] EUMETSAT MSG Cloud Mask (CLM) ATBD / product guide: what our labels actually are.
- [ ] NWC SAF Cloud Mask (CMA) ATBD: physical tests (IR10.8-IR12.0, IR3.9-IR10.8 for fog at night).

## Verification
- [ ] **Fractions Skill Score** (Roberts & Lean, 2008, MWR): spatial verification that does not over-penalise displacement.
- [ ] CSI/POD/FAR and the "double penalty" problem.
