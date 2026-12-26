# Every number of the report and its source

Made by `python scripts/check_report.py --markdown docs/PAPER_NUMBERS.md`.

| place | what | report | stored result | source |
|---|---|---|---|---|
| Table II | VLM, real wafers only, score | 0.524 | 0.52379 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | VLM, real wafers only, interval low | 0.517 | 0.51677 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | VLM, real wafers only, interval high | 0.531 | 0.53074 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | VLM, SFT, score | 0.641 | 0.64113 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | VLM, SFT, interval low | 0.635 | 0.63449 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | VLM, SFT, interval high | 0.648 | 0.64772 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | VLM, SFT + GRPO, score | 0.649 | 0.64907 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | VLM, SFT + GRPO, interval low | 0.642 | 0.64201 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | VLM, SFT + GRPO, interval high | 0.656 | 0.65588 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | ViT-Tiny, score | 0.800 | 0.79963 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | ViT-Tiny, interval low | 0.792 | 0.79240 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | ViT-Tiny, interval high | 0.807 | 0.80672 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | ResNet-18, score | 0.843 | 0.84324 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | ResNet-18, interval low | 0.837 | 0.83706 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | ResNet-18, interval high | 0.849 | 0.84937 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | SetProgramNet, score | 0.850 | 0.84989 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | SetProgramNet, interval low | 0.844 | 0.84359 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | SetProgramNet, interval high | 0.856 | 0.85639 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | SetProgramNet + FT, score | 0.867 | 0.86661 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | SetProgramNet + FT, interval low | 0.861 | 0.86087 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table II | SetProgramNet + FT, interval high | 0.873 | 0.87268 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | final system on set A | 0.959 | 0.95880 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | final system, interval low | 0.956 | 0.95559 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | final system, interval high | 0.962 | 0.96187 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-B | SetProgramNet - ResNet-18, difference | 0.007 | 0.00665 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-B | SetProgramNet - ResNet-18, paired interval low | 0.002 | 0.00174 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-B | SetProgramNet - ResNet-18, paired interval high | 0.012 | 0.01175 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-B | answer fine-tuning, difference | 0.017 | 0.01672 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-B | answer fine-tuning, paired interval low | 0.013 | 0.01292 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-B | answer fine-tuning, paired interval high | 0.020 | 0.02041 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | N1 + N2 - N1, difference | 0.002 | 0.00192 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | N1 + N2 - N1, paired interval low | 0.000 | 0.00007 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | N1 + N2 - N1, paired interval high | 0.004 | 0.00381 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | standard deviation with 500 wafers | 0.005 | 0.00482 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | VLM, SFT + GRPO, Q1 | 0.707 | 0.70703 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | VLM, SFT + GRPO, Q2 | 0.701 | 0.70104 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | VLM, SFT + GRPO, Q3 | 0.525 | 0.52515 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | VLM, SFT + GRPO, Q4 | 0.555 | 0.55487 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | VLM, SFT + GRPO, Q5 | 0.920 | 0.91953 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ViT-Tiny, Q1 | 0.828 | 0.82783 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ViT-Tiny, Q2 | 0.854 | 0.85406 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ViT-Tiny, Q3 | 0.778 | 0.77785 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ViT-Tiny, Q4 | 0.726 | 0.72607 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ViT-Tiny, Q5 | 0.831 | 0.83142 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ResNet-18, Q1 | 0.869 | 0.86914 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ResNet-18, Q2 | 0.881 | 0.88097 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ResNet-18, Q3 | 0.821 | 0.82101 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ResNet-18, Q4 | 0.795 | 0.79522 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | ResNet-18, Q5 | 0.860 | 0.85978 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet, Q1 | 0.872 | 0.87209 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet, Q2 | 0.887 | 0.88685 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet, Q3 | 0.830 | 0.82973 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet, Q4 | 0.805 | 0.80536 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet, Q5 | 0.864 | 0.86374 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet + FT, Q1 | 0.892 | 0.89219 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet + FT, Q2 | 0.904 | 0.90441 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet + FT, Q3 | 0.841 | 0.84118 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet + FT, Q4 | 0.819 | 0.81863 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table III | SetProgramNet + FT, Q5 | 0.892 | 0.89166 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | final system, Q1 | 0.980 | 0.98024 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | final system, Q2 | 0.985 | 0.98498 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | final system, Q3 | 0.941 | 0.94076 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | final system, Q4 | 0.924 | 0.92351 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Sec. V-C | final system, Q5 | 0.973 | 0.97307 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Figure 3 | VLM, SFT + GRPO, 2 types | 0.594 | 0.59394 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Figure 3 | VLM, SFT + GRPO, 3 types | 0.652 | 0.65227 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Figure 3 | SetProgramNet + FT, 0 types | 0.999 | 0.99854 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Figure 3 | SetProgramNet + FT, 1 types | 0.917 | 0.91683 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Figure 3 | SetProgramNet + FT, 2 types | 0.808 | 0.80836 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Figure 3 | SetProgramNet + FT, 3 types | 0.828 | 0.82822 | runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py) |
| Table IV | N1, one view, set A | 0.9565 | 0.956489 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N1, one view, set B | 0.9584 | 0.958395 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N1, eight views, set A | 0.9569 | 0.956875 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N1, eight views, set B | 0.9582 | 0.958226 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N2, one view, set A | 0.9534 | 0.953440 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N2, one view, set B | 0.9540 | 0.953965 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N2, eight views, set A | 0.9538 | 0.953825 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N2, eight views, set B | 0.9536 | 0.953644 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N1 + N2, one view, set A | 0.9587 | 0.958676 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N1 + N2, one view, set B | 0.9615 | 0.961455 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N1 + N2, eight views, set A | 0.9589 | 0.958869 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table IV | N1 + N2, eight views, set B | 0.9622 | 0.962180 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | stage B (N1, A), without | 0.9480 | 0.947989 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | stage B (N1, A), with | 0.9594 | 0.959436 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | stage B (N1, A), change | 0.011 | 0.01145 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | exact vs varied style (N1, report), without | 0.9469 | 0.946882 | runs/comp2/compare8 (scripts/compare_ensembles.py) |
| Table V | exact vs varied style (N1, report), with | 0.9559 | 0.955938 | runs/comp2/compare8 (scripts/compare_ensembles.py) |
| Table V | exact vs varied style (N1, report), change | 0.009 | 0.00906 | runs/comp2/compare8 (scripts/compare_ensembles.py) |
| Table V | stage C (held-out net, A), without | 0.8499 | 0.849890 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | stage C (held-out net, A), with | 0.8666 | 0.866606 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | stage C (held-out net, A), change | 0.017 | 0.01672 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | stage C (N1, A), without | 0.9594 | 0.959436 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | stage C (N1, A), with | 0.9565 | 0.956489 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | stage C (N1, A), change | -0.003 | -0.00295 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | averaging N1 and N2 (B), without | 0.9582 | 0.958226 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | averaging N1 and N2 (B), with | 0.9622 | 0.962180 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | averaging N1 and N2 (B), change | 0.004 | 0.00395 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | eight views (final, A), without | 0.9587 | 0.958676 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | eight views (final, A), with | 0.9589 | 0.958869 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | eight views (final, A), change | 0.000 | 0.00019 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | decision rule (final, B), without | 0.9558 | 0.955825 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | decision rule (final, B), with | 0.9622 | 0.962180 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | decision rule (final, B), change | 0.006 | 0.00635 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | decision rule (held-out net, A), without | 0.8560 | 0.856018 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | decision rule (held-out net, A), with | 0.8666 | 0.866606 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | decision rule (held-out net, A), change | 0.011 | 0.01059 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | Q2 from sets (final, A), without | 0.9587 | 0.958744 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | Q2 from sets (final, A), with | 0.9589 | 0.958869 | runs/ablation/ablation.json (scripts/ablate.py) |
| Table V | Q2 from sets (final, A), change | 0.000 | 0.00013 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-C | complete defect set correct (%) | 95.3 | 95.264 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | Edge-Loc, missed | 49 | 49 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | Edge-Loc, false | 41 | 41 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | Scratch, missed | 36 | 36 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | Scratch, false | 17 | 17 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | Edge-Ring, missed | 30 | 30 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | Edge-Ring, false | 21 | 21 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | Loc, missed | 33 | 33 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | Loc, false | 17 | 17 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | errors, missed | 163 | 163 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | errors, false | 117 | 117 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | errors, total | 280 | 280 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-G | errors on Donut, Near-full, Random | 4 | 4 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-F | final system on set B, Q1 | 0.979 | 0.97923 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-F | final system on set B, Q2 | 0.985 | 0.98481 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-F | gap N1 - held-out network | 0.090 | 0.09027 | runs/ablation/ablation.json (scripts/ablate.py) |
| Sec. V-D | cross-validation, no fine-tuning | 0.862 | 0.86214 | runs/comp2/sp_s0/ft_cv.json |
| Sec. V-D | cross-validation, 4,000 steps | 0.866 | 0.86580 | runs/comp2/sp_s0/ft_cv.json |
| Sec. VI | gain of N1 + N2 on the report set | 0.003 | 0.00271 | runs/comp2/compare10 |
| Sec. V-D | contradicting answers (%), final | 0.07 | 0.0732 | runs/ablation/consistency.json (scripts/consistency.py) |
| Sec. V-D | contradicting answers (%), ViT-Tiny | 2.3 | 2.295 | runs/ablation/consistency.json (scripts/consistency.py) |
| Sec. V-D | contradicting answers (%), held-out, before fine-tuning | 1.3 | 1.270 | runs/ablation/consistency.json (scripts/consistency.py) |
| Sec. V-D | contradicting answers (%), held-out, after | 0.9 | 0.903 | runs/ablation/consistency.json (scripts/consistency.py) |
| Sec. V-E | N1, one view: fewest answers changed | 24 | 24 | runs/ablation/rotation.json (scripts/rotation_test.py) |
| Sec. V-E | N1, one view: most answers changed | 31 | 31 | runs/ablation/rotation.json (scripts/rotation_test.py) |
| Sec. VI | N1, one view: mean answers changed | 28 | 28 | runs/ablation/rotation.json (scripts/rotation_test.py) |
| Sec. VI | drift of the normalization scale (%), lowest of the first five layers | 9 | 9 | runs/ablation/rotation.json (scripts/rotation_test.py) |
| Sec. VI | drift of the normalization scale (%), highest of the first five layers | 16 | 16 | runs/ablation/rotation.json (scripts/rotation_test.py) |
| Sec. V-E | final system: most answers changed | 0 | 0 | runs/ablation/rotation.json (scripts/rotation_test.py) |
| Sec. V-E | final system: different output files | 1 | 1 | runs/ablation/rotation.json (scripts/rotation_test.py) |
| Table VI | N1, Q1 | 0.652 | 0.65188 | runs/ext/mixed_fe_s141_ft.json (pipelines/external_test.sh) |
| Table VI | N1, Q2 | 0.645 | 0.64495 | runs/ext/mixed_fe_s141_ft.json (pipelines/external_test.sh) |
| Table VI | N1, set | 0.351 | 0.35087 | runs/ext/mixed_fe_s141_ft.json (pipelines/external_test.sh) |
| Table VI | N1, largest | 0.622 | 0.62215 | runs/ext/mixed_fe_s141_ft.json (pipelines/external_test.sh) |
| Table VI | N1, wafers | 34015 | 34015 | runs/ext/mixed_fe_s141_ft.json |
| Table VI | N2, Q1 | 0.679 | 0.67922 | runs/ext/mixed_fw_s161_ft.json (pipelines/external_test.sh) |
| Table VI | N2, Q2 | 0.659 | 0.65873 | runs/ext/mixed_fw_s161_ft.json (pipelines/external_test.sh) |
| Table VI | N2, set | 0.373 | 0.37262 | runs/ext/mixed_fw_s161_ft.json (pipelines/external_test.sh) |
| Table VI | N2, largest | 0.661 | 0.66070 | runs/ext/mixed_fw_s161_ft.json (pipelines/external_test.sh) |
| Table VI | N2, wafers | 34015 | 34015 | runs/ext/mixed_fw_s161_ft.json |
| Table VI | Final, Q1 | 0.673 | 0.67312 | runs/ext/mixed_fe_s141_ft+fw_s161_ft.json (pipelines/external_test.sh) |
| Table VI | Final, Q2 | 0.657 | 0.65735 | runs/ext/mixed_fe_s141_ft+fw_s161_ft.json (pipelines/external_test.sh) |
| Table VI | Final, set | 0.374 | 0.37382 | runs/ext/mixed_fe_s141_ft+fw_s161_ft.json (pipelines/external_test.sh) |
| Table VI | Final, largest | 0.655 | 0.65540 | runs/ext/mixed_fe_s141_ft+fw_s161_ft.json (pipelines/external_test.sh) |
| Table VI | Final, wafers | 34015 | 34015 | runs/ext/mixed_fe_s141_ft+fw_s161_ft.json |
| Table VI | Held-out network, Q1 | 0.753 | 0.75318 | runs/ext/mixed_nt_s51_ft.json (pipelines/external_test.sh) |
| Table VI | Held-out network, Q2 | 0.663 | 0.66278 | runs/ext/mixed_nt_s51_ft.json (pipelines/external_test.sh) |
| Table VI | Held-out network, set | 0.416 | 0.41649 | runs/ext/mixed_nt_s51_ft.json (pipelines/external_test.sh) |
| Table VI | Held-out network, largest | 0.694 | 0.69406 | runs/ext/mixed_nt_s51_ft.json (pipelines/external_test.sh) |
| Table VI | Held-out network, wafers | 34015 | 34015 | runs/ext/mixed_nt_s51_ft.json |
| Table VII | N1, parameters (M) | 23.25 | 23.2499 | runs/comp2/<tag>/train_info.json, val_log.csv |
| Table VII | N1, training wafers (M) | 44.8 | 44.800 | runs/comp2/<tag>/train_info.json, val_log.csv |
| Table VII | N1, training time (h), stage C as noted in docs/REPRODUCE.md | 16.5 | 16.458 | runs/comp2/<tag>/train_info.json, val_log.csv |
| Table VII | N1, peak memory in training (GB) | 22.3 | 22.344 | runs/comp2/<tag>/train_info.json, val_log.csv |
| Table VII | N2, parameters (M) | 32.10 | 32.1032 | runs/comp2/<tag>/train_info.json, val_log.csv |
| Table VII | N2, training wafers (M) | 32.0 | 32.000 | runs/comp2/<tag>/train_info.json, val_log.csv |
| Table VII | N2, training time (h), stage C as noted in docs/REPRODUCE.md | 19.6 | 19.594 | runs/comp2/<tag>/train_info.json, val_log.csv |
| Table VII | N2, peak memory in training (GB) | 27.8 | 27.840 | runs/comp2/<tag>/train_info.json, val_log.csv |
| Table VII | seconds for 1,000 test wafers | 277 | 277 | runs/ablation/kit_report.json (official script) |
| Table VII | memory of the whole process (MiB) | 1310 | 1310 | runs/ablation/kit_report.json (official script) |
| Sec. V-H | agreement with the submitted file | 1 | 1 | runs/ablation/kit_report.json (official script) |
| Sec. III-C | exact decompositions | 424 | 424 | runs/comp2/split.log (scripts/comp2_make_split.py) |
| Sec. III-C | Q3 rule agrees (%) | 100 | 100 | runs/comp2/split.log (scripts/comp2_make_split.py) |
| Sec. III-C | Q4 rule agrees (%) | 100 | 100 | runs/comp2/split.log (scripts/comp2_make_split.py) |
| Sec. III-C | defect sets | 44 | 44 | prism/comp2/gen.py |
| Sec. V-A | held-out wafers | 6849 | 6849 | runs/comp2/split.npz |
| Sec. III-B | labelled WM-811K wafers | 172950 | 172950 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-B | normal WM-811K wafers | 147431 | 147431 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-B | WM-811K wafers with a defect | 25519 | 25519 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-B | MixedWM38 wafers | 38015 | 38015 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-B | MixedWM38 labels | 38 | 38 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-A | same letter everywhere, score | 0.27 | 0.2689 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-A | answered wafers with 0 types | 50 | 50 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-A | answered wafers with 1 types | 215 | 215 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-A | answered wafers with 2 types | 215 | 215 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-A | answered wafers with 3 types | 40 | 40 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-B | MixedWM38 labels with 0 types | 1 | 1 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-B | MixedWM38 labels with 1 types | 8 | 8 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-B | MixedWM38 labels with 2 types | 13 | 13 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-B | MixedWM38 labels with 3 types | 12 | 12 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. III-B | MixedWM38 labels with 4 types | 4 | 4 | runs/ablation/data_facts.json (scripts/data_facts.py) |
| Sec. V-H | submitted file = output of the final system | 1 | 1 | reference/, runs/ablation/rotation.json |
