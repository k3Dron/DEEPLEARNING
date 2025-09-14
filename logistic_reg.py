# -*- coding: utf-8 -*-
"""
Created on Fri Dec  6 22:14:01 2024

@author: kedron
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import joblib
dataset = pd.read_csv('breast_cancer.csv')
dataset['Bare Nuclei'].replace('?', -1, inplace=True) 
dataset['Bare Nuclei'] = dataset['Bare Nuclei'].astype(int)  
x = dataset.iloc[:, 1:-1].values  
y = dataset.iloc[:, -1].values 
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

# Initializing the classifier
classifier = LogisticRegression(random_state=0)
classifier.fit(x_train, y_train)
accuracies = cross_val_score(estimator=classifier, X=x_train, y=y_train, cv=10)
print("Accuracy : {:.2f} %".format(accuracies.mean() * 100))
print("Standard Deviation: {:.2f} %".format(accuracies.std() * 100))

#joblib.dump(classifier, 'logistic_regression_model.pkl')

def predict_breast_cancer(clump_thickness, uniformity_cell_size,
                          uniformity_cell_shape, marginal_adhesion,
                          single_epithelial_cell_size, bare_nuclei,
                          bland_chromatin, normal_nucleoli, mitoses):
    input_data = pd.DataFrame({
        'Clump Thickness': [clump_thickness],
        'Uniformity of Cell Size': [uniformity_cell_size],
        'Uniformity of Cell Shape': [uniformity_cell_shape],
        'Marginal Adhesion': [marginal_adhesion],
        'Single Epithelial Cell Size': [single_epithelial_cell_size],
        'Bare Nuclei': [bare_nuclei],
        'Bland Chromatin': [bland_chromatin],
        'Normal Nucleoli': [normal_nucleoli],
        'Mitoses': [mitoses]
    })
    prediction = classifier.predict(input_data)
    return "Benign" if prediction[0] == 2 else "Malignant"

# Example usage of the prediction function
if __name__ == "__main__":
    clump_thickness_input = 3
    uniformity_cell_size_input = 1
    uniformity_cell_shape_input = 1
    marginal_adhesion_input = 1
    single_epithelial_cell_size_input = 2
    bare_nuclei_input = 1
    bland_chromatin_input = 1
    normal_nucleoli_input = 1
    mitoses_input = 1

    result = predict_breast_cancer(clump_thickness_input,
                                    uniformity_cell_size_input,
                                    uniformity_cell_shape_input,
                                    marginal_adhesion_input,
                                    single_epithelial_cell_size_input,
                                    bare_nuclei_input,
                                    bland_chromatin_input,
                                    normal_nucleoli_input,
                                    mitoses_input)

    print(f"The predicted outcome is: {result}")
