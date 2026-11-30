# RQ1: do model rankings change?


- IID ranking: resnet18 (0.981) > convnext_tiny (0.966) > simple_cnn (0.950) > mobilenetv3_small (0.943)
- OOD ranking: convnext_tiny (0.962) > resnet18 (0.960) > simple_cnn (0.947) > mobilenetv3_small (0.945)
- CONTROL ranking: mobilenetv3_small (0.962) > convnext_tiny (0.957) > resnet18 (0.935) > simple_cnn (0.920)
- Kendall's tau IID vs OOD: 0.67 (p = 0.33, 4 models); pairs that swap: resnet18 / convnext_tiny
- Kendall's tau CONTROL vs OOD: 0.00 (p = 1.00, 4 models); pairs that swap: simple_cnn / mobilenetv3_small, mobilenetv3_small / resnet18, mobilenetv3_small / convnext_tiny

With four models tau takes only a few values, so read the swapped pairs together with the per-seed spread: a swap between models whose intervals overlap is not evidence of a ranking change.
