# Evaluation Report — Question Difficulty Classification Model

Metrics across the stratified 70/15/15 splits.

| Split | RMSE | MAE | R² | Within-5 | Within-10 | Band acc |
|---|---|---|---|---|---|---|
| **Train** | 5.865 | 4.5 | 0.9627 | 68.41% | 92.63% | 88.59% |
| **Validation** | 13.868 | 10.389 | 0.7911 | 35.81% | 61.87% | 65.78% |
| **Test** | 13.783 | 10.422 | 0.794 | 35.3% | 60.42% | 64.74% |

**Overfitting check** — train↔test RMSE gap: `7.92`.

## Domain-wise RMSE (test)

| Domain | RMSE |
|---|---|
| DevOps | 10.477 |
| Data Analyst | 11.405 |
| AIML | 11.985 |
| Full Stack | 13.366 |
| Aptitude | 20.217 |

## Diagnostic plots

### Actual vs Predicted

![Actual vs Predicted](test_actual_vs_pred.png)

### Error Distribution

![Error Distribution](test_error_hist.png)

### Band Confusion Matrix

![Band Confusion Matrix](test_band_confusion.png)

### Feature Importance

![Feature Importance](test_feature_importance.png)

### Domain-wise RMSE

![Domain-wise RMSE](test_domain_rmse.png)
