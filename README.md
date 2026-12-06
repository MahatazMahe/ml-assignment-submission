# Machine learning assignment

Solutions to the two problem sets, one folder each. Every folder has its own README with the approach, methodology and findings, plus the notebooks, the charts and a `requirements.txt`.

| Folder | Problem | Method | Main result |
|---|---|---|---|
| [problem-set-01-xray-cnn](problem-set-01-xray-cnn) | Tell pneumonia from normal in children's chest X-rays | CNN in TensorFlow and Keras, three versions compared | Best model has a test AUC of 0.961. With a cutoff chosen on validation data it reaches 84.8% accuracy and finds 383 of 390 pneumonia cases |
| [problem-set-02-bank-term-deposit](problem-set-02-bank-term-deposit) | Predict whether a bank customer will subscribe to a term deposit | Logistic Regression in scikit-learn | Test AUC of 0.772. With class balancing it finds 62% of the customers who subscribe, at 27% precision |

The datasets are not included, since they come from the assignment links. Each README says where to put the data.

Each project also lives in its own repository:

- https://github.com/MahatazMahe/chest-xray-pneumonia-cnn
- https://github.com/MahatazMahe/bank-term-deposit-prediction
