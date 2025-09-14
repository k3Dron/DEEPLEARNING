import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt

#getting the data
dataset = pd.read_csv('Credit_Card_Applications.csv')
x = dataset.iloc[:, :-1]
y = dataset.iloc[:, -1]

#scalling
from sklearn.preprocessing import MinMaxScaler
sc = MinMaxScaler(feature_range= (0, 1))
x = sc.fit_transform(x)

#creating som object
from minisom import MiniSom
som = MiniSom(x=10, y=10, input_len= 15, sigma= 1.0, learning_rate = 0.5)
som.random_weights_init(x)
som.train_random(data = x, num_iteration = 100)

#ploting
from pylab import bone, pcolor, colorbar, plot, show
bone()
pcolor(som.distance_map().T)
colorbar()
markers = ['o', 's']
colors = ['r', 'g']
for i, X in enumerate(x) :
    w = som.winner(X)
    plot(
        w[0]+0.5,
        w[1]+0.5,
        markers[y[i]],
        markeredgecolor = colors[y[i]],
        markerfacecolor = 'None',
        markersize = 10,
        markeredgewidth = 2)
show()    

#getting the fraud list
mappings = som.win_map(x)
fraud = np.concatenate((mappings[(2, 1)], mappings[(8, 6)]), axis = 0)
fraud = sc.inverse_transform(fraud)

customers = dataset.iloc[:, 1:]

is_fraud = np.zeros(len(dataset))
for i in range(len(dataset)):
    if dataset.iloc[i, 0] in fraud:
        is_fraud[i] = 1
        
customers = sc.fit_transform(customers)

from keras.models import Sequential    
from keras.layers import Dense

ann = Sequential()

ann.add(Dense(units = 2, kernel_initializer = 'uniform' , activation = 'relu', input_dim = 15))

ann.add(Dense(units = 1, kernel_initializer = 'uniform' , activation = 'sigmoid'))

ann.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])

ann.fit(customers, is_fraud, batch_size = 1, epochs = 2)
        
prob_fraud = ann.predict(customers)

prob_fraud = np.concatenate((dataset.iloc[:, 0:1], prob_fraud), axis = 1)

prob_fraud = prob_fraud[prob_fraud[:, 1].argsort()] 

#ann.save('self_org_map_credit_card_fraud.h5')
