
# Descargar dataset (Google Colab)
# !wget https://raw.githubusercontent.com/susanli2016/PyCon-Canada-2019-NLP-Tutorial/master/bbc-text.csv

import nltk
nltk.download("stopwords")

# Librerías
import csv
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))
print(tf.__version__)

# Visualización del dataset
df = pd.read_csv("bbc-text.csv")

print(df.head())
print(df.info())
print(df.category.value_counts())

# Modificar dataset para el modelo
articulos = []
etiquetas = []

with open("bbc-text.csv", "r") as csvfile:
    reader = csv.reader(csvfile, delimiter = ",")
    next(reader)
    for fila in reader:
        etiquetas.append(fila[0])
        articulo = fila[1]
        for palabra in STOPWORDS:
            token = " " + palabra + " "
            articulo = articulo.replace(token, " ")
            articulo = articulo.replace("  ", " ")
        articulos.append(articulo)
print(len(etiquetas))
print(len(articulos))

# Parámetros de la red
vocab_size = 5000
embedding_dim = 64
max_length = 200
trunc_type = "post"
padding_type = "post"
oov_tok = ""
training_portion = .8

# División del dataset
train_size = int(len(articulos) * training_portion)

train_articles = articulos[0: train_size]
train_labels = etiquetas[0: train_size]

validation_articles = articulos[train_size:]
validation_labels = etiquetas[train_size:]

print(train_size)
print(len(train_articles))
print(len(train_labels))
print(len(validation_articles))
print(len(validation_labels))

# Creación el Tokenizador
tokenizer = Tokenizer(num_words = vocab_size, oov_token = oov_tok)
tokenizer.fit_on_texts(train_articles)
word_index = tokenizer.word_index
dict(list(word_index.items())[0:10])
     
train_sequences = tokenizer.texts_to_sequences(train_articles)
print(train_sequences[10])

train_padded = pad_sequences(train_sequences, maxlen = max_length, 
	padding = padding_type, truncating = trunc_type)

print(len(train_sequences[0]))
print(len(train_padded[0]))

print(len(train_sequences[1]))
print(len(train_padded[1]))

print(len(train_sequences[10]))
print(len(train_padded[10]))

print(train_padded[10])

validation_sequences = tokenizer.texts_to_sequences(validation_articles)
validation_padded = pad_sequences(validation_sequences, maxlen = max_length, 
	padding = padding_type, truncating = trunc_type)

print(len(validation_sequences))
print(validation_padded.shape)

# Codificación de las etiquetas usando el Tokenizador
label_tokenizer = Tokenizer()
label_tokenizer.fit_on_texts(etiquetas)

training_label_seq = np.array(label_tokenizer.texts_to_sequences(train_labels))
validation_label_seq = np.array(label_tokenizer.texts_to_sequences(validation_labels))
print(training_label_seq[0])
print(training_label_seq[1])
print(training_label_seq[2])
print(training_label_seq.shape)

print(validation_label_seq[0])
print(validation_label_seq[1])
print(validation_label_seq[2])
print(validation_label_seq.shape)

reverse_word_index = dict([(value, key) for (key, value) in word_index.items()])

def decode_article(text):
    return " ".join([reverse_word_index.get(i, "?") for i in text])
print(decode_article(train_padded[10]))
print("---")
print(train_articles[10])
     
# Crear red neuronal
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, embedding_dim),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(embedding_dim)),
    tf.keras.layers.Dense(embedding_dim, activation = "relu"),
    tf.keras.layers.Dense(6, activation = "softmax")
])

model.summary()
model.compile(loss = "sparse_categorical_crossentropy", optimizer = "adam", 
	metrics = ["accuracy"])

# Entrenamiento del modelo
num_epochs = 3
history = model.fit(train_padded, training_label_seq, epochs = num_epochs, 
	validation_data = (validation_padded, validation_label_seq), verbose = 2)

# Visualización de los resultados
def plot_graphs(history, string):
  plt.plot(history.history[string])
  plt.plot(history.history["val_" + string])
  plt.xlabel("Epochs")
  plt.ylabel(string)
  plt.legend([string, "val_" + string])
  plt.show()

plot_graphs(history, "accuracy")
plot_graphs(history, "loss")

# Probar el modelo
import pprint

txt = ["Stock market news live updates: S&P 500 rises to record close, Dow up 272 points ahead of July jobs report."]
seq = tokenizer.texts_to_sequences(txt)
padded = pad_sequences(seq, maxlen = max_length)
pred = model.predict(padded)
print("Predicción\n")
pprint.pprint(pred)
print()
labels = ["sport", "bussiness", "politics", "tech", "entertainment"]
print(txt[0] + " ==> " + labels[np.argmax(pred)])