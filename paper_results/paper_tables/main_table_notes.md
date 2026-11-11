# Table notes exported from the current English main document

Note: Both stages use eight terrain fields, latitude and longitude, and six periodic time encodings.

Note: OOF denotes out-of-fold Stage1 backgrounds; full denotes the final Stage1 background. All neural configurations except NoBGReg and InSampleBG use seeds 2026, 2027 and 2028; these two controls use seed 2026. Stage1 is shared across analysis-network seeds. FiveScale is the scale ablation; NoTerrain, NoBGReg and InSampleBG are controls within FiveScale. OI parameters are fixed across coverages.

Note: At 100% input coverage, station scores use 136,290 observations from 111 permanent GHCNh holdout stations. Grid scores use 346,174 land cells at each of the 1,460 test times. GFS and Stage1 use no current observations. Values are mean ± sample SD across three analysis-network seeds; GFS, Stage1 and Stage1+OI are deterministic, and NoBGReg and InSampleBG use seed 2026. Matched FiveScale seed-2026 RMSEs are 1.773 K (holdout) and 1.352 K (RTMA).

Note: High minus low barrier; 3,137 shared pairs from 23 sources (990 source-times, 91 dates). CI, confidence interval. Time and source resampling are separate; contrasts are paired (Section III-C).
