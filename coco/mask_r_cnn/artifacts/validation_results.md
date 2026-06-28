# Validation Results for Detector Raw Outputs

Validated on: 10 samples from `cocologic_test_final.json`
Device used: cuda

## Comparison Table

| Threshold | Direct Counts Shape | Reconstructed Counts Shape | Match? |
| --------- | ------------------- | -------------------------- | ------ |
| 0.2       | [10, 91] | [10, 91] | True |
| 0.6       | [10, 91] | [10, 91] | True |

## Sample Reconstruction Check

Below are the sum of category counts for the sample images across all categories:
- Direct Counts @ 0.2 sum: 340.0
- Reconstructed Counts @ 0.2 sum: 340.0
- Direct Counts @ 0.6 sum: 160.0
- Reconstructed Counts @ 0.6 sum: 160.0

> [!IMPORTANT]
> **SUCCESS**: The counts reconstructed from continuous raw outputs are exactly identical to the counts obtained via the direct counting script.
