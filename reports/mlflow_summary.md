# MLflow export - experiment `selfheal-fraud`

Tracking URI: `sqlite:///mlflow.db`  |  runs: 7

| run                                                     | stage          |   val PR-AUC |   test PR-AUC |   val recall |   test recall |   n_estimators |   learning_rate |   num_leaves | train data md5                   |
|:--------------------------------------------------------|:---------------|-------------:|--------------:|-------------:|--------------:|---------------:|----------------:|-------------:|:---------------------------------|
| baseline-rule_based                                     | baseline       |       0.2732 |        0.2492 |       0.6194 |        0.5735 |            nan |          nan    |          nan | b4acd8ec36992e877dba22d36fbaa694 |
| baseline-logistic_regression                            | baseline       |       0.2799 |        0.188  |       0.417  |        0.3228 |            nan |          nan    |          nan | b4acd8ec36992e877dba22d36fbaa694 |
| lightgbm-n_estimators200-learning_rate0.05-num_leaves31 | primary-search |       0.9037 |      nan      |       0.83   |      nan      |            200 |            0.05 |           31 | b4acd8ec36992e877dba22d36fbaa694 |
| lightgbm-n_estimators400-learning_rate0.03-num_leaves31 | primary-best   |       0.9101 |        0.8626 |       0.8462 |        0.752  |            400 |            0.03 |           31 | b4acd8ec36992e877dba22d36fbaa694 |
| lightgbm-n_estimators300-learning_rate0.05-num_leaves63 | primary-search |       0.9062 |      nan      |       0.7895 |      nan      |            300 |            0.05 |           63 | b4acd8ec36992e877dba22d36fbaa694 |
| lightgbm-n_estimators200-learning_rate0.1-num_leaves15  | primary-search |       0.8807 |      nan      |       0.8178 |      nan      |            200 |            0.1  |           15 | b4acd8ec36992e877dba22d36fbaa694 |

## Registered model `fraud-scorer`

Aliases: {'champion': 1}

- v1 (run `cf58fcfadbbe4fc7b5bc29d3b2ca6a5a`): status=champion, val_pr_auc=0.9101, test_pr_auc=0.8626
