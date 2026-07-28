# Weather Condition Classification using SVM and Open-Meteo API

## Objective

The objective of this project is to classify weather conditions as **Warm** or **Cool** using the Support Vector Machine (SVM) algorithm. Weather data is collected from the Open-Meteo API, preprocessed, and used to train an SVM classifier with an RBF kernel.

---

## API Documentation

Open-Meteo API:
https://open-meteo.com/

Forecast Endpoint:
https://api.open-meteo.com/v1/forecast

---

## Libraries Used

- requests
- pandas
- scikit-learn

---

## Methodology

1. Fetch hourly weather data from the Open-Meteo API.
2. Convert the JSON response into a Pandas DataFrame.
3. Select the following features:
   - Temperature
   - Relative Humidity
   - Surface Pressure
   - Wind Speed
4. Create a target variable:
   - Warm → Temperature ≥ 25°C
   - Cool → Temperature < 25°C
5. Combine weather data from Delhi and Shimla to ensure both weather classes are present.
6. Check for missing values.
7. Encode the target variable using LabelEncoder.
8. Split the dataset into 80% training and 20% testing.
9. Standardize the features using StandardScaler.
10. Train an SVM classifier with the RBF kernel.
11. Evaluate the model using:
    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - Confusion Matrix

---

## Results

Model Performance:

- Accuracy: **100%**
- Precision: **100%**
- Recall: **100%**
- F1 Score: **100%**

Confusion Matrix:

```
[[34  0]
 [ 0 34]]
```

---

## Observations

1. The SVM classifier correctly classified all weather records.
2. Feature scaling using StandardScaler improved the effectiveness of the SVM model.
3. The confusion matrix indicates zero misclassifications for the test dataset.

---

## Conclusion

This project demonstrates the use of Support Vector Machine (SVM) for weather condition classification using meteorological data obtained from the Open-Meteo API. The collected weather data was preprocessed by checking missing values, encoding the target variable, splitting the dataset, and standardizing the features before training the model. The SVM classifier using the RBF kernel achieved excellent performance with an accuracy of 100%, along with perfect precision, recall, and F1-score. Feature scaling played a significant role in improving the model's performance by ensuring all features contributed equally during training. An advantage of SVM is its ability to perform well on high-dimensional datasets with clear class separation, while one limitation is that it may require careful parameter tuning and can become computationally expensive for very large datasets.

---

## Repository Structure

```
Assignment-6/
│── Assignment-6.py
│── README.md
│── requirements.txt
│── .gitignore
```