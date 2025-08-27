
import gensim.downloader as api

# Cargar el modelo
modelo = api.load("word2vec-google-news-300")

# Obtener la similitud de palabras
def similitud_palabras(p1: str, p2: str):
	return modelo.similarity(p1, p2)

print(similitud_palabras("king", "queen"))
print(similitud_palabras("king", "man"))
print(similitud_palabras("king", "potato"))
print(similitud_palabras("king", "king"))

# Obtener la mayor similitud de palabras
def mayor_similitud_palabras(p1: str, p2: str):
	return modelo.most_similar([p1, p2], topn = 5)

print(mayor_similitud_palabras("king", "queen"))
print(mayor_similitud_palabras("tomato", "carrot"))

# Analogías con Word2Vec
def crear_analogias(p1: str, p2: str, p3: str):
	return modelo.most_similar(positive = [p1, p2], negative = [p3], topn = 1)

print(crear_analogias("king", "man", "woman"))