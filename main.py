import random                 #for selecting random number from list
import json                   # for reading and writing a json file
import pickle                 # for serializing and de-serializing a Python object structure   , save and load again
import numpy as np            # for numerical operations
import tensorflow as tf       # for ml and dl model building 
import nltk                   # national language toolkit for natural language processing
from nltk.stem import WordNetLemmatizer     

lemmatizer = WordNetLemmatizer()  # for lemmatization of words

intents = json.loads(open(r'D:\my work\NLP Bot\Data\intents.json').read())  # for loading intents from json file

words = []  # for storing all words from patterns
classes = []  # for storing all classes from intents
documents = []  # for storing all documents (patterns and their corresponding classes)
ignoreLetters = ["?", "!", ".", ","]  # for ignoring certain characters

for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        wordList = nltk.word_tokenize(pattern)  # tokenize the pattern into words
        words.extend(wordList)  # add the words to the words list
        documents.append((wordList,intent["tag"])) # add the pattern and its corresponding class to the documents list
        if intent["tag"] not in classes:
            classes.append(intent["tag"])

words = [lemmatizer.lemmatize(word) for word in words if word not in ignoreLetters] # lemmatize the words and remove ignored characters
words = sorted(set(words))  # remove duplicates and sort the words
classes = sorted(set(classes))  # remove duplicates and sort the classes

pickle.dump(words , open("words.pkl","wb")) # save the words list to a pickle file
pickle.dump(classes , open("classes.pkl","wb")) # save the classes list to a pickle file


training = []  # for storing the training data
outputEmpty = [0] * len(classes)  # create an empty output array with the same length as the number of classes

for document in documents:
    bag = [] 
    wordPatterns = document[0]  # get the words from the document
    wordPatterns = [lemmatizer.lemmatize(word.lower()) for word in wordPatterns]

    for word in words:
        bag.append(1) if word in wordPatterns else bag.append(0) # create a bag of words representation

    outputRow = list(outputEmpty)  # create a copy of the empty output array
    outputRow[classes.index(document[1])] = 1  # set the index of the corresponding class to 1
    training.append(bag + outputRow)  # add the bag of words and the output row to the training data

random.shuffle(training)  # shuffle the training data
training = np.array(training)

trainX = training[:,: len(words)]  # get the input data (bag of words)
trainY = training[: , len(words):]  # get the output data (classes)

model = tf.keras.Sequential()  # create a sequential model
model.add(tf.keras.layers.Dense(128,input_shape = (len(trainX[0]),), activation = "relu")) # add a dense layer with 128 neurons and relu activation
model.add(tf.keras.layers.Dropout(0.5)) # add a dropout layer with 50% dropout rate
model.add(tf.keras.layers.Dense(64, activation = "relu")) # add a dense layer with 64 neurons and relu activation
model.add(tf.keras.layers.Dropout(0.5)) # add a dropout layer with 50% dropout rate
model.add(tf.keras.layers.Dense(len(trainY[0]), activation = "softmax"))

sgd = tf.keras.optimizers.SGD(learning_rate = 0.01, momentum = 0.9, nesterov = True) # create an SGD optimizer with learning rate, momentum and nesterov

model.compile(loss = "categorical_crossentropy",optimizer = sgd, metrics = ["accuracy"]) # compile the model with categorical crossentropy loss and accuracy metric

hist = model.fit(
    np.array(trainX),np.array(trainY), epochs = 250 , batch_size = 5, verbose = 1
)

model.save("chatbot_model.h5", hist) # save the trained model to a file
print("Model created")

